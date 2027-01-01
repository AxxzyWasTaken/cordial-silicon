//! Dynamic topology-aware P-core thread affinity for Roblox engine threads.
//!
//! On heterogeneous big.LITTLE / Apple Silicon Linux systems (such as 10P+4E
//! M4 Max or hybrid x86 CPUs), migrating Roblox's hot `Main` render/engine
//! thread or primary `RBX Worker` threads onto efficiency cores causes frame
//! time spikes and lower sustained frame rates.
//!
//! This module discovers performance-core (P-core) logical CPU IDs dynamically
//! from Linux sysfs (`cpu_capacity`, falling back to `cpufreq/cpuinfo_max_freq`
//! and `cpufreq/policy*/cpuinfo_max_freq`), intersects them with the process's
//! initial allowed affinity mask (`sched_getaffinity` captured eagerly at
//! startup), and pins matching hot engine threads in-thread via
//! `sched_setaffinity` when `libroblox.so` names them through
//! `pthread_setname_np` / `prctl(PR_SET_NAME)` or submits/presents Vulkan
//! frames (`vkQueueSubmit` / `vkQueueSubmit2` / `vkQueuePresentKHR` /
//! `vkCreateSwapchainKHR`).
//!
//! Safety and portability invariants:
//! - Complete no-op on homogeneous CPUs, when sysfs topology is absent, or when
//!   the effective performance tier has fewer than 3 physical cores (preventing
//!   oversubscription on 1-prime or 2P+8E layouts; on 3-tier `1+3+4` big.LITTLE
//!   CPUs, widens past a single prime core to include the big cluster).
//! - Complete no-op when the process's cpuset/Flatpak affinity mask has no
//!   overlap with P-cores or already contains only P-cores.
//! - Reserves 2 physical P-cores for `Main` + the Vulkan render/present thread
//!   and caps pinned `RBX Worker *` threads to `effective_physical_pcores - 2`
//!   (enforced uniformly across thread naming AND Vulkan submit hooks) so hot
//!   threads do not oversubscribe the P-core cluster while excess workers spill
//!   cleanly across all allowed cores including E-cores.
//! - Never starves audio, helper, or unnamed threads: `pthread_create`,
//!   `AAudioStreamBuilder_openStream`, `AAudioStream_requestStart`,
//!   `vkCreateInstance`, and `vkCreateDevice` run inside
//!   [`with_unpinned_affinity`] so newly cloned guest/PipeWire/Mesa threads
//!   always inherit the process's full allowed CPU mask at `clone()` time.
//! - Tracks worker and render slots with live TIDs and a `pthread_key_create`
//!   thread-exit destructor so long sessions across experience rejoins never
//!   leak affinity slots or hit stale `pthread_t` handles.
//! - Always preserves caller `errno` and gracefully ignores `EPERM`/`EINVAL`
//!   under restrictive seccomp / Flatpak sandboxes.
//! - Controlled by `CORDIAL_PCORE_AFFINITY` (default `on`; `0`/`off`/`false`/
//!   `no` disables).

use std::cell::Cell;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::ffi::{c_char, c_int, c_void};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

/// Minimum percentage of peak `cpu_capacity` / `cpuinfo_max_freq` for a core
/// to belong to the top performance tier.
const PERFORMANCE_TIER_MIN_PERCENT: u64 = 85;

/// Threshold above the lowest efficiency tier used to widen past a tiny
/// prime-core cluster (e.g. ARM `1+3+4` prime+big+little) without absorbing
/// efficiency cores.
const EFFICIENCY_TIER_MAX_PERCENT: u64 = 115;

/// Minimum distinct physical performance cores required before enabling hard
/// P-core pinning. Below 3 physical cores (e.g. `2P+8E` laptops), hard-pinning
/// `Main`, the Vulkan render thread, and workers would oversubscribe the P tier
/// while stranding E-cores idle.
const MIN_PCORE_PHYSICAL_CORES: usize = 3;

/// Physical P-cores reserved for `Main` and the Vulkan render/present thread
/// before allocating `RBX Worker *` affinity slots.
const RESERVED_HOT_THREADS: usize = 2;

/// Linux `TASK_COMM_LEN`: maximum bytes `prctl(PR_SET_NAME)` reads (15 chars + NUL).
const TASK_COMM_LEN: usize = 16;

/// Classification of a thread name set by the engine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ThreadClass {
    /// Hot engine main / render thread: always pinned to the P-core mask.
    HotMain,
    /// Hot TaskScheduler worker (`RBX Worker*`): pinned up to P-core budget.
    HotWorker,
    /// Audio or real-time media thread: explicitly excluded from P-core pinning.
    ExcludedAudio,
    /// Background / network / telemetry / other thread: left to the OS scheduler.
    Other,
}

/// Detected heterogeneous P-core topology from sysfs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PcoreTopology {
    /// Sorted logical CPU IDs belonging to the selected performance tier.
    pub(crate) pcore_cpus: Vec<usize>,
    /// Per-CPU physical core identity for every logical CPU in `pcore_cpus`,
    /// enabling accurate physical core counts after cpuset intersection.
    pcore_core_keys: Vec<(usize, CoreKey)>,
    /// Total online logical CPUs observed in sysfs.
    pub(crate) total_online_cpus: usize,
    /// Distinct physical performance cores represented by `pcore_cpus`.
    pub(crate) pcore_physical_count: usize,
}

/// Effective P-core pinning plan after intersecting sysfs topology with the
/// process's allowed CPU mask (`sched_getaffinity`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct EffectivePcorePlan {
    /// Sorted logical CPU IDs to pin hot threads onto.
    pub(crate) cpus: Vec<usize>,
    /// Distinct physical P-cores represented inside `cpus`.
    pub(crate) physical_cores: usize,
    /// Maximum concurrent `RBX Worker *` threads allowed to pin (`physical_cores - 2`).
    pub(crate) worker_budget: usize,
}

/// Audio / media thread-name markers (matched ASCII case-insensitively).
/// Checked *before* hot-thread patterns so an audio thread is never pinned or
/// starved even if it shares a prefix.
const AUDIO_EXCLUDED_MARKERS: &[&str] = &[
    "aaudio",
    "fmod",
    "pipewire",
    "pw-",
    "pulse",
    "opensl",
    "audio",
    "sound",
    "mixer",
    "alsa",
    "jack",
    "cubeb",
    "oboe",
];

/// Classify a thread name into its P-core affinity policy.
///
/// Leading and trailing ASCII/Unicode whitespace is trimmed before matching
/// because Roblox names TaskScheduler worker threads with a leading space
/// (e.g. `" RBX Worker A"`..`" RBX Worker N"` in `/proc/<pid>/task/*/comm`).
pub(crate) fn classify_thread_name(name: &str) -> ThreadClass {
    let trimmed = name.trim();
    let lower = trimmed.to_ascii_lowercase();
    if AUDIO_EXCLUDED_MARKERS.iter().any(|m| lower.contains(m)) {
        return ThreadClass::ExcludedAudio;
    }
    if trimmed == "Main" {
        return ThreadClass::HotMain;
    }
    if trimmed.starts_with("RBX Worker") {
        return ThreadClass::HotWorker;
    }
    ThreadClass::Other
}

/// Parse `CORDIAL_PCORE_AFFINITY`: enabled by default, disabled by falsy tokens.
pub(crate) fn affinity_env_enabled(raw: Option<&str>) -> bool {
    match raw.map(str::trim).map(str::to_ascii_lowercase).as_deref() {
        Some("0" | "off" | "false" | "no" | "disable" | "disabled") => false,
        Some("1" | "on" | "true" | "yes" | "enable" | "enabled") | None | Some("") => true,
        Some(other) => {
            eprintln!(
                "[bionic] affinity: unrecognized CORDIAL_PCORE_AFFINITY={other:?}; \
                 defaulting to on"
            );
            true
        }
    }
}

fn read_positive_u64(path: &Path) -> Option<u64> {
    std::fs::read_to_string(path)
        .ok()?
        .trim()
        .parse::<u64>()
        .ok()
        .filter(|&v| v > 0)
}

/// Parse a Linux sysfs CPU list such as `"0-3,8,10-13"` into logical CPU IDs.
pub(crate) fn parse_cpu_list(text: &str) -> Vec<usize> {
    const MAX_SPAN: usize = 4096;
    let mut out = Vec::new();
    for part in text.trim().split(',') {
        let part = part.trim();
        if part.is_empty() {
            continue;
        }
        if let Some((start, end)) = part.split_once('-') {
            let (Ok(a), Ok(b)) = (start.trim().parse::<usize>(), end.trim().parse::<usize>()) else {
                continue;
            };
            if a <= b && b - a < MAX_SPAN {
                out.extend(a..=b);
            }
        } else if let Ok(cpu) = part.parse::<usize>() {
            out.push(cpu);
        }
    }
    out.sort_unstable();
    out.dedup();
    out
}

/// Read `cpufreq/policy*/cpuinfo_max_freq` mapped to each policy's logical CPUs.
/// Used as a fallback when per-CPU `cpuN/cpufreq/cpuinfo_max_freq` symlinks are
/// absent in a sysfs view.
fn read_policy_max_freqs(cpu_root: &Path) -> HashMap<usize, u64> {
    let mut map = HashMap::new();
    let Ok(entries) = std::fs::read_dir(cpu_root.join("cpufreq")) else {
        return map;
    };
    for entry in entries.flatten() {
        let fname = entry.file_name();
        let Some(name) = fname.to_str() else { continue };
        if !name.starts_with("policy") {
            continue;
        }
        let policy_dir = entry.path();
        let Some(freq) = read_positive_u64(&policy_dir.join("cpuinfo_max_freq")) else {
            continue;
        };
        let cpus_text = std::fs::read_to_string(policy_dir.join("related_cpus"))
            .or_else(|_| std::fs::read_to_string(policy_dir.join("affected_cpus")));
        let Ok(text) = cpus_text else { continue };
        for cpu in parse_cpu_list(&text) {
            map.entry(cpu)
                .and_modify(|prev: &mut u64| *prev = (*prev).max(freq))
                .or_insert(freq);
        }
    }
    map
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum CoreKey {
    CpusList(String),
    Tuple(String, String, String),
    Logical(usize),
}

struct OnlineCpuInfo {
    cpu_id: usize,
    core_key: CoreKey,
    capacity: Option<u64>,
    max_freq: Option<u64>,
}

fn distinct_physical_cores(cpus: &[&OnlineCpuInfo]) -> usize {
    let keys: HashSet<&CoreKey> = cpus.iter().map(|c| &c.core_key).collect();
    keys.len()
}

/// Select the performance tier from `cpus` using `metric` (`cpu_capacity` or
/// `cpuinfo_max_freq`).
///
/// 1. Starts with cores at `>= 85%` of peak (`PERFORMANCE_TIER_MIN_PERCENT`).
/// 2. Rejects homogeneous layouts (all CPUs in the top tier).
/// 3. If the top tier has fewer than `MIN_PCORE_PHYSICAL_CORES` physical cores
///    (e.g. ARM `1+3+4` prime+big+little where only 1 prime core is >= 85% of
///    peak), widens to all non-efficiency cores strictly above
///    `min_val * 115%` (`EFFICIENCY_TIER_MAX_PERCENT`).
/// 4. Returns `None` if even the widened non-efficiency tier has fewer than
///    `MIN_PCORE_PHYSICAL_CORES` physical cores (e.g. `2P+8E` laptops) so we
///    never hard-pin 3+ hot threads onto 1–2 cores.
fn select_performance_tier_cpus<'a>(
    cpus: &'a [OnlineCpuInfo],
    metric: impl Fn(&OnlineCpuInfo) -> Option<u64>,
) -> Option<Vec<&'a OnlineCpuInfo>> {
    let mut values = Vec::with_capacity(cpus.len());
    for info in cpus {
        values.push(metric(info)?);
    }
    let &max_val = values.iter().max()?;
    let &min_val = values.iter().min()?;
    let top_threshold = u128::from(max_val) * u128::from(PERFORMANCE_TIER_MIN_PERCENT);
    let top: Vec<&OnlineCpuInfo> = cpus
        .iter()
        .zip(values.iter())
        .filter(|(_, v)| u128::from(**v) * 100 >= top_threshold)
        .map(|(info, _)| info)
        .collect();
    if top.is_empty() || top.len() == cpus.len() {
        // Homogeneous (all CPUs in top tier) or degenerate -> no-op.
        return None;
    }
    if distinct_physical_cores(&top) >= MIN_PCORE_PHYSICAL_CORES {
        return Some(top);
    }

    // Widen past a tiny prime cluster (such as ARM 1+3+4) to include big cores
    // while keeping the efficiency tier out of the pinned set.
    let e_threshold = u128::from(min_val) * u128::from(EFFICIENCY_TIER_MAX_PERCENT);
    let widened: Vec<&OnlineCpuInfo> = cpus
        .iter()
        .zip(values.iter())
        .filter(|(_, v)| u128::from(**v) * 100 > e_threshold)
        .map(|(info, _)| info)
        .collect();
    if !widened.is_empty()
        && widened.len() < cpus.len()
        && distinct_physical_cores(&widened) >= MIN_PCORE_PHYSICAL_CORES
    {
        Some(widened)
    } else {
        None
    }
}

/// Detect P-core logical CPU IDs and physical core count from a Linux sysfs
/// CPU root (typically `/sys/devices/system/cpu`).
///
/// Returns `None` on homogeneous CPUs, small P-core tiers (`< 3` physical
/// P-cores such as `2P+8E`), single-CPU systems, or when sysfs does not provide
/// enough capacity/frequency information to separate tiers.
pub(crate) fn detect_pcore_topology_in(cpu_root: &Path) -> Option<PcoreTopology> {
    let entries = std::fs::read_dir(cpu_root).ok()?;
    let policy_freqs = read_policy_max_freqs(cpu_root);
    let mut by_id: BTreeMap<usize, OnlineCpuInfo> = BTreeMap::new();

    for entry in entries.flatten() {
        let fname = entry.file_name();
        let Some(name) = fname.to_str() else { continue };
        let Some(rest) = name.strip_prefix("cpu") else { continue };
        if rest.is_empty() || !rest.bytes().all(|b| b.is_ascii_digit()) {
            continue;
        }
        let Ok(cpu_id) = rest.parse::<usize>() else { continue };
        let cpu_path = entry.path();
        if !cpu_path.is_dir() {
            continue;
        }
        // Skip offline CPUs (`cpu0` typically has no `online` file and is online).
        if let Ok(online) = std::fs::read_to_string(cpu_path.join("online")) {
            if online.trim() == "0" {
                continue;
            }
        }

        let topo = cpu_path.join("topology");
        let read_trimmed = |file: &str| {
            std::fs::read_to_string(topo.join(file))
                .ok()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
        };
        let core_key = if let Some(list) =
            read_trimmed("core_cpus_list").or_else(|| read_trimmed("thread_siblings_list"))
        {
            CoreKey::CpusList(list)
        } else if let (Some(pkg), Some(core)) =
            (read_trimmed("physical_package_id"), read_trimmed("core_id"))
        {
            let cluster = read_trimmed("cluster_id").unwrap_or_default();
            CoreKey::Tuple(pkg, cluster, core)
        } else {
            CoreKey::Logical(cpu_id)
        };

        let capacity = read_positive_u64(&cpu_path.join("cpu_capacity"));
        let max_freq = read_positive_u64(&cpu_path.join("cpufreq/cpuinfo_max_freq"))
            .or_else(|| policy_freqs.get(&cpu_id).copied());

        by_id.insert(
            cpu_id,
            OnlineCpuInfo { cpu_id, core_key, capacity, max_freq },
        );
    }

    let online: Vec<OnlineCpuInfo> = by_id.into_values().collect();
    if online.len() < MIN_PCORE_PHYSICAL_CORES + 1 {
        return None;
    }

    let tier = select_performance_tier_cpus(&online, |c| c.capacity)
        .or_else(|| select_performance_tier_cpus(&online, |c| c.max_freq))?;

    let mut pcore_cpus: Vec<usize> = tier.iter().map(|c| c.cpu_id).collect();
    pcore_cpus.sort_unstable();
    pcore_cpus.dedup();

    let pcore_core_keys: Vec<(usize, CoreKey)> =
        tier.iter().map(|c| (c.cpu_id, c.core_key.clone())).collect();
    let pcore_physical_count = distinct_physical_cores(&tier);

    Some(PcoreTopology {
        pcore_cpus,
        pcore_core_keys,
        total_online_cpus: online.len(),
        pcore_physical_count,
    })
}

/// Intersect detected P-core CPUs with the process's allowed CPU mask and
/// compute the effective physical P-core count and `RBX Worker *` budget.
///
/// Returns `None` if:
/// - The intersection is empty (e.g. a cgroup restricted the process to E-cores).
/// - Every allowed CPU is already a P-core (nothing to narrow).
/// - Fewer than `MIN_PCORE_PHYSICAL_CORES` distinct physical P-cores remain
///   inside the allowed cpuset (preventing oversubscription under SMT or
///   narrowed cpusets).
pub(crate) fn effective_pcore_plan(
    topo: &PcoreTopology,
    allowed_cpus: &[usize],
    max_cpu_set_size: usize,
) -> Option<EffectivePcorePlan> {
    let allowed: HashSet<usize> = allowed_cpus
        .iter()
        .copied()
        .filter(|&c| c < max_cpu_set_size)
        .collect();
    if allowed.is_empty() {
        return None;
    }
    let mut effective: Vec<usize> = topo
        .pcore_cpus
        .iter()
        .copied()
        .filter(|c| allowed.contains(c))
        .collect();
    effective.sort_unstable();
    effective.dedup();
    if effective.is_empty() || effective.len() == allowed.len() {
        return None;
    }

    let effective_set: HashSet<usize> = effective.iter().copied().collect();
    let distinct_cores: HashSet<&CoreKey> = topo
        .pcore_core_keys
        .iter()
        .filter(|(cpu, _)| effective_set.contains(cpu))
        .map(|(_, key)| key)
        .collect();
    let physical_cores = distinct_cores.len();
    if physical_cores < MIN_PCORE_PHYSICAL_CORES {
        return None;
    }
    let worker_budget = physical_cores.saturating_sub(RESERVED_HOT_THREADS);
    Some(EffectivePcorePlan {
        cpus: effective,
        physical_cores,
        worker_budget,
    })
}

/// Identity key for tracking pinned `RBX Worker *` and render threads without
/// double-counting repeated renames of the same thread.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct WorkerKey {
    pub(crate) pthread: usize,
    pub(crate) tid: Option<i32>,
}

impl WorkerKey {
    pub(crate) const fn local(pthread: usize, tid: i32) -> Self {
        Self { pthread, tid: Some(tid) }
    }

    fn matches(&self, other: &Self) -> bool {
        self.pthread == other.pthread || (self.tid.is_some() && self.tid == other.tid)
    }
}

/// Bounded set of pinned `RBX Worker *` threads up to `budget`.
pub(crate) struct WorkerSlots {
    budget: usize,
    pinned: Vec<WorkerKey>,
}

impl WorkerSlots {
    pub(crate) fn new(budget: usize) -> Self {
        Self { budget, pinned: Vec::new() }
    }

    /// Reserve or reuse a worker slot for `key`.
    ///
    /// If `key` matches an existing slot (by `pthread_t` or `tid`), refreshes
    /// both `tid` (when provided) and `pthread` so recycled `pthread_t` handles
    /// never retain a stale dead TID. If the table is full, prunes exited TIDs
    /// using `is_tid_alive` before refusing new slots.
    pub(crate) fn try_claim(
        &mut self,
        key: WorkerKey,
        mut is_tid_alive: impl FnMut(i32) -> bool,
    ) -> bool {
        if self.budget == 0 {
            return false;
        }
        if let Some(existing) = self.pinned.iter_mut().find(|slot| slot.matches(&key)) {
            if key.tid.is_some() {
                existing.tid = key.tid;
            }
            existing.pthread = key.pthread;
            return true;
        }
        if self.pinned.len() >= self.budget {
            self.pinned.retain(|slot| match slot.tid {
                Some(tid) => is_tid_alive(tid),
                None => false,
            });
        }
        if self.pinned.len() < self.budget {
            self.pinned.push(key);
            true
        } else {
            false
        }
    }

    /// Release a slot if a thread exits or is renamed away from `RBX Worker *`.
    pub(crate) fn release(&mut self, key: WorkerKey) -> bool {
        if let Some(pos) = self.pinned.iter().position(|slot| slot.matches(&key)) {
            self.pinned.swap_remove(pos);
            true
        } else {
            false
        }
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.pinned.len()
    }
}

/// Shared registry of active dedicated Vulkan render/present threads (keyed by
/// `pthread_t` + TID) so subsequent renames never unpin an active render thread
/// and exited threads are cleaned up automatically.
#[derive(Default)]
struct RenderThreads {
    entries: Vec<WorkerKey>,
}

impl RenderThreads {
    fn register(&mut self, key: WorkerKey, mut is_tid_alive: impl FnMut(i32) -> bool) {
        if let Some(existing) = self.entries.iter_mut().find(|slot| slot.matches(&key)) {
            if key.tid.is_some() {
                existing.tid = key.tid;
            }
            existing.pthread = key.pthread;
            return;
        }
        if self.entries.len() >= 8 {
            self.entries.retain(|slot| slot.tid.is_some_and(&mut is_tid_alive));
        }
        self.entries.push(key);
    }

    fn contains(&self, key: WorkerKey) -> bool {
        self.entries.iter().any(|slot| slot.matches(&key))
    }

    fn release(&mut self, key: WorkerKey) -> bool {
        if let Some(pos) = self.entries.iter().position(|slot| slot.matches(&key)) {
            self.entries.swap_remove(pos);
            true
        } else {
            false
        }
    }
}

struct AffinityPolicy {
    pcore_mask: libc::cpu_set_t,
    allowed_mask: libc::cpu_set_t,
    workers: Mutex<WorkerSlots>,
    render_threads: Mutex<RenderThreads>,
    logged_error: AtomicBool,
}

fn cpu_set_capacity() -> usize {
    std::mem::size_of::<libc::cpu_set_t>() * 8
}

fn cpus_to_mask(cpus: &[usize]) -> libc::cpu_set_t {
    // SAFETY: `cpu_set_t` is a C POD bitmask zero-initialized by `CPU_ZERO`.
    let mut set: libc::cpu_set_t = unsafe { std::mem::zeroed() };
    unsafe { libc::CPU_ZERO(&mut set) };
    let cap = cpu_set_capacity();
    for &cpu in cpus {
        if cpu < cap {
            // SAFETY: `cpu < cap` guarantees `CPU_SET` stays within `set`.
            unsafe { libc::CPU_SET(cpu, &mut set) };
        }
    }
    set
}

fn masks_equal(a: &libc::cpu_set_t, b: &libc::cpu_set_t) -> bool {
    let cap = cpu_set_capacity();
    for cpu in 0..cap {
        // SAFETY: `cpu < cap` guarantees `CPU_ISSET` stays within `a` and `b`.
        let eq = unsafe { libc::CPU_ISSET(cpu, a) == libc::CPU_ISSET(cpu, b) };
        if !eq {
            return false;
        }
    }
    true
}

/// RAII guard restoring the calling thread's C `errno` on drop.
///
/// Rust's `std::fs::read_dir` resets `errno` to `0` before `readdir`, and
/// sysfs/affinity syscalls can overwrite `errno`; holding this guard across
/// every affinity entry point ensures the guest engine never observes an
/// altered `errno`.
struct ErrnoGuard {
    ptr: *mut c_int,
    saved: c_int,
}

impl ErrnoGuard {
    fn new() -> Self {
        // SAFETY: `__errno_location` always returns a valid thread-local
        // pointer for the calling thread.
        unsafe {
            let ptr = libc::__errno_location();
            Self { ptr, saved: *ptr }
        }
    }
}

impl Drop for ErrnoGuard {
    fn drop(&mut self) {
        // SAFETY: `self.ptr` was obtained from `__errno_location` on this same
        // thread (`ErrnoGuard` is `!Send` because of `*mut c_int`).
        unsafe {
            *self.ptr = self.saved;
        }
    }
}

fn read_process_allowed_cpus() -> Option<(Vec<usize>, libc::cpu_set_t)> {
    let _errno = ErrnoGuard::new();
    // SAFETY: `cpu_set_t` is POD; `sched_getaffinity(0, ...)` writes this
    // thread's current affinity mask.
    unsafe {
        let mut mask: libc::cpu_set_t = std::mem::zeroed();
        let rc = libc::sched_getaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &mut mask);
        if rc != 0 {
            return None;
        }
        let cap = cpu_set_capacity();
        let mut cpus = Vec::new();
        for cpu in 0..cap {
            if libc::CPU_ISSET(cpu, &mask) {
                cpus.push(cpu);
            }
        }
        Some((cpus, mask))
    }
}

fn init_policy() -> Option<AffinityPolicy> {
    let _errno = ErrnoGuard::new();
    if !affinity_env_enabled(std::env::var("CORDIAL_PCORE_AFFINITY").ok().as_deref()) {
        println!("[bionic] affinity: P-core thread affinity disabled via CORDIAL_PCORE_AFFINITY");
        return None;
    }
    let topo = detect_pcore_topology_in(Path::new("/sys/devices/system/cpu"))?;
    let (allowed_cpus, allowed_mask) = read_process_allowed_cpus()?;
    let plan = effective_pcore_plan(&topo, &allowed_cpus, cpu_set_capacity())?;
    let pcore_mask = cpus_to_mask(&plan.cpus);
    println!(
        "[bionic] affinity: hybrid CPU detected ({} P-core logical CPUs {:?} / {} online, \
         {} effective physical P-cores); pinning Main, Vulkan render, and up to {} RBX Worker threads",
        plan.cpus.len(),
        plan.cpus,
        topo.total_online_cpus,
        plan.physical_cores,
        plan.worker_budget,
    );
    Some(AffinityPolicy {
        pcore_mask,
        allowed_mask,
        workers: Mutex::new(WorkerSlots::new(plan.worker_budget)),
        render_threads: Mutex::new(RenderThreads::default()),
        logged_error: AtomicBool::new(false),
    })
}

static POLICY: OnceLock<Option<AffinityPolicy>> = OnceLock::new();

fn policy() -> Option<&'static AffinityPolicy> {
    POLICY.get_or_init(init_policy).as_ref()
}

fn existing_policy() -> Option<&'static AffinityPolicy> {
    POLICY.get().and_then(Option::as_ref)
}

/// Eagerly initialize P-core topology detection and capture the process's
/// baseline allowed CPU mask before any engine thread is spawned.
pub(crate) fn init() {
    let _ = policy();
}

thread_local! {
    /// True once this thread has been evaluated on the Vulkan submit/present
    /// hot path, keeping frames 2..N to a single TLS byte read.
    static RENDER_CHECKED: Cell<bool> = const { Cell::new(false) };
    /// True while this thread's policy state is pinned to `pcore_mask`.
    static THREAD_PINNED: Cell<bool> = const { Cell::new(false) };
    /// Nesting depth of active [`with_unpinned_affinity`] guards on this thread.
    static UNPIN_DEPTH: Cell<u32> = const { Cell::new(0) };
    /// True once this thread has registered its `pthread_key` exit destructor.
    static EXIT_CLEANUP_ARMED: Cell<bool> = const { Cell::new(false) };
}

fn current_tid() -> i32 {
    // SAFETY: `SYS_gettid` takes no arguments and cannot fail on Linux.
    unsafe { libc::syscall(libc::SYS_gettid) as i32 }
}

fn current_pthread() -> usize {
    // SAFETY: `pthread_self` takes no arguments and always returns the current
    // thread's `pthread_t` handle.
    unsafe { libc::pthread_self() as usize }
}

fn current_key() -> WorkerKey {
    WorkerKey::local(current_pthread(), current_tid())
}

fn current_thread_name() -> Option<String> {
    let _errno = ErrnoGuard::new();
    let mut buf = [0u8; TASK_COMM_LEN];
    // SAFETY: `PR_GET_NAME` writes at most `TASK_COMM_LEN` (16) bytes including
    // trailing NUL into `buf`.
    let rc = unsafe { libc::prctl(libc::PR_GET_NAME, buf.as_mut_ptr(), 0, 0, 0) };
    if rc != 0 {
        return None;
    }
    let len = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    Some(String::from_utf8_lossy(&buf[..len]).into_owned())
}

fn is_tid_alive(tid: i32) -> bool {
    if tid <= 0 {
        return false;
    }
    let _errno = ErrnoGuard::new();
    // SAFETY: `tgkill(getpid(), tid, 0)` checks whether `tid` still exists in
    // this thread group without delivering a signal.
    unsafe {
        let pid = libc::getpid();
        let rc = libc::syscall(libc::SYS_tgkill, pid, tid, 0);
        rc == 0 || *libc::__errno_location() != libc::ESRCH
    }
}

unsafe extern "C" fn on_thread_exit(_val: *mut c_void) {
    let _errno = ErrnoGuard::new();
    let Some(pol) = existing_policy() else {
        return;
    };
    let key = current_key();
    pol.workers.lock().unwrap_or_else(|e| e.into_inner()).release(key);
    pol.render_threads
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .release(key);
}

fn thread_exit_key() -> Option<libc::pthread_key_t> {
    static KEY: OnceLock<Option<libc::pthread_key_t>> = OnceLock::new();
    *KEY.get_or_init(|| {
        let _errno = ErrnoGuard::new();
        let mut key: libc::pthread_key_t = 0;
        // SAFETY: `on_thread_exit` has the exact POSIX destructor signature and
        // `key` is a valid out-pointer.
        let rc = unsafe { libc::pthread_key_create(&mut key, Some(on_thread_exit)) };
        (rc == 0).then_some(key)
    })
}

fn register_thread_exit_cleanup() {
    if EXIT_CLEANUP_ARMED.with(|c| c.get()) {
        return;
    }
    if let Some(key) = thread_exit_key() {
        let _errno = ErrnoGuard::new();
        // SAFETY: `key` was created by `pthread_key_create`; storing a non-null
        // sentinel ensures POSIX invokes `on_thread_exit` when this thread exits.
        let rc = unsafe { libc::pthread_setspecific(key, 1usize as *mut c_void) };
        if rc == 0 {
            EXIT_CLEANUP_ARMED.with(|c| c.set(true));
        }
    }
}

unsafe extern "C" {
    #[link_name = "pthread_setname_np"]
    fn host_pthread_setname_np(thread: libc::pthread_t, name: *const c_char) -> c_int;
}

fn apply_current_mask(policy: &AffinityPolicy, mask: &libc::cpu_set_t, name: &str) {
    let _errno = ErrnoGuard::new();
    // SAFETY: `sched_setaffinity(0, ...)` operates on the calling thread only
    // with a valid `cpu_set_t` pointer and size. `ErrnoGuard` prevents affinity
    // errors (e.g. `EPERM`/`EINVAL` in Flatpak/seccomp) from leaking to caller.
    let err = unsafe {
        let rc = libc::sched_setaffinity(
            0,
            std::mem::size_of::<libc::cpu_set_t>(),
            mask as *const libc::cpu_set_t,
        );
        if rc == 0 { 0 } else { *libc::__errno_location() }
    };
    if err != 0 && !policy.logged_error.swap(true, Ordering::Relaxed) {
        eprintln!(
            "[bionic] affinity: could not set P-core affinity for thread {name:?} (errno {err}); \
             continuing without pinning"
        );
    }
}

fn pin_current_thread(policy: &AffinityPolicy, name: &str) {
    THREAD_PINNED.with(|c| c.set(true));
    // If called while nested inside `with_unpinned_affinity`, defer the actual
    // `sched_setaffinity` until the outermost unpin guard drops so spawned
    // children stay unpinned.
    if UNPIN_DEPTH.with(|d| d.get()) == 0 {
        apply_current_mask(policy, &policy.pcore_mask, name);
    }
}

/// Restore `policy.allowed_mask` on the calling thread if this module pinned it
/// or if it inherited `policy.pcore_mask` from a pinned parent, leaving any
/// unrelated custom engine affinity untouched.
fn unpin_current_thread(policy: &AffinityPolicy, name: &str) {
    let was_pinned = THREAD_PINNED.with(|c| c.replace(false));
    if was_pinned {
        apply_current_mask(policy, &policy.allowed_mask, name);
        return;
    }
    if let Some((_, cur_mask)) = read_process_allowed_cpus() {
        if masks_equal(&cur_mask, &policy.pcore_mask) {
            apply_current_mask(policy, &policy.allowed_mask, name);
        }
    }
}

struct UnpinGuard<'a> {
    policy: Option<&'a AffinityPolicy>,
    restore_pinned: bool,
}

impl<'a> UnpinGuard<'a> {
    fn enter(policy: Option<&'a AffinityPolicy>) -> Self {
        let prev_depth = UNPIN_DEPTH.with(|d| {
            let prev = d.get();
            d.set(prev.saturating_add(1));
            prev
        });
        if prev_depth > 0 || !THREAD_PINNED.with(|p| p.get()) {
            return Self { policy: None, restore_pinned: false };
        }
        let Some(pol) = policy else {
            return Self { policy: None, restore_pinned: false };
        };
        apply_current_mask(pol, &pol.allowed_mask, "unpin_spawn");
        Self { policy: Some(pol), restore_pinned: true }
    }
}

impl Drop for UnpinGuard<'_> {
    fn drop(&mut self) {
        let next_depth = UNPIN_DEPTH.with(|d| {
            let next = d.get().saturating_sub(1);
            d.set(next);
            next
        });
        if next_depth == 0 && self.restore_pinned && THREAD_PINNED.with(|p| p.get()) {
            if let Some(pol) = self.policy {
                apply_current_mask(pol, &pol.pcore_mask, "repin_after_spawn");
            }
        }
    }
}

fn with_unpinned_affinity_using<R>(policy: Option<&AffinityPolicy>, f: impl FnOnce() -> R) -> R {
    let _guard = UnpinGuard::enter(policy);
    f()
}

/// Temporarily restore the process's full allowed CPU mask around a host call
/// that may spawn threads (such as `pthread_create`, AAudio stream open/start,
/// `vkCreateInstance`, or `vkCreateDevice`) so newly cloned child threads
/// inherit the full allowed mask instead of a P-core-only mask.
///
/// Zero-syscall fast path when the calling thread is not pinned.
pub(crate) fn with_unpinned_affinity<R>(f: impl FnOnce() -> R) -> R {
    with_unpinned_affinity_using(existing_policy(), f)
}

fn handle_current_named_thread_with_policy(pol: &AffinityPolicy, name: &str) {
    let _errno = ErrnoGuard::new();
    let key = current_key();
    match classify_thread_name(name) {
        ThreadClass::HotMain => {
            pol.workers.lock().unwrap_or_else(|e| e.into_inner()).release(key);
            pin_current_thread(pol, name);
        }
        ThreadClass::HotWorker => {
            // `RBX Worker *` threads are strictly governed by the worker budget
            // even if they also touch Vulkan submission, so drop any dedicated
            // render registration before claiming a worker slot.
            pol.render_threads
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .release(key);
            let claimed = pol
                .workers
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .try_claim(key, is_tid_alive);
            if claimed {
                register_thread_exit_cleanup();
                pin_current_thread(pol, name);
            } else {
                unpin_current_thread(pol, name);
            }
        }
        ThreadClass::ExcludedAudio => {
            pol.workers.lock().unwrap_or_else(|e| e.into_inner()).release(key);
            pol.render_threads
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .release(key);
            RENDER_CHECKED.with(|c| c.set(false));
            unpin_current_thread(pol, name);
        }
        ThreadClass::Other => {
            pol.workers.lock().unwrap_or_else(|e| e.into_inner()).release(key);
            let is_render = pol
                .render_threads
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .contains(key);
            if !is_render {
                unpin_current_thread(pol, name);
            }
        }
    }
}

fn handle_current_named_thread(name: &str) {
    let _errno = ErrnoGuard::new();
    let Some(pol) = policy() else {
        return;
    };
    handle_current_named_thread_with_policy(pol, name);
}

fn pin_current_render_thread_with_policy(pol: &AffinityPolicy, role: &'static str) {
    let _errno = ErrnoGuard::new();
    let key = current_key();
    let class = current_thread_name()
        .map(|comm| classify_thread_name(&comm))
        .unwrap_or(ThreadClass::Other);

    match class {
        ThreadClass::ExcludedAudio => {
            unpin_current_thread(pol, role);
        }
        ThreadClass::HotWorker => {
            // Enforce `WorkerSlots` on `RBX Worker *` threads even when they
            // submit Vulkan work so rotating workers across queues cannot
            // bypass the P-core worker budget.
            RENDER_CHECKED.with(|c| c.set(true));
            let claimed = pol
                .workers
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .try_claim(key, is_tid_alive);
            if claimed {
                register_thread_exit_cleanup();
                pin_current_thread(pol, role);
            } else {
                unpin_current_thread(pol, role);
            }
        }
        ThreadClass::HotMain | ThreadClass::Other => {
            RENDER_CHECKED.with(|c| c.set(true));
            pol.render_threads
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .register(key, is_tid_alive);
            register_thread_exit_cleanup();
            pin_current_thread(pol, role);
        }
    }
}

/// Pin the calling Vulkan render/submission thread to the detected P-core mask
/// once per thread.
///
/// Uses a thread-local flag so subsequent `vkQueueSubmit` / `vkQueueSubmit2` /
/// `vkQueuePresentKHR` calls on the same thread cost only a single TLS byte
/// read with zero syscalls or locks. Safe no-op on homogeneous CPUs, when
/// `CORDIAL_PCORE_AFFINITY=off`, or if the calling thread is classified as an
/// excluded audio thread; `RBX Worker *` threads are routed through the bounded
/// worker slot budget.
pub(crate) fn pin_current_render_thread_once(role: &'static str) {
    if RENDER_CHECKED.with(|c| c.get()) {
        return;
    }
    let _errno = ErrnoGuard::new();
    let Some(pol) = policy() else {
        RENDER_CHECKED.with(|c| c.set(true));
        return;
    };
    pin_current_render_thread_with_policy(pol, role);
}

/// Read up to `max_len` bytes stopping at the first NUL byte.
///
/// # Safety
/// `ptr` must be valid to read up to the first NUL byte or `max_len` bytes,
/// whichever comes first.
unsafe fn read_bounded_name(ptr: *const u8, max_len: usize) -> String {
    let mut buf = [0u8; 64];
    let limit = max_len.min(buf.len());
    let mut len = 0usize;
    while len < limit {
        // SAFETY: caller guarantees readability up to NUL or `max_len`.
        let b = unsafe { *ptr.add(len) };
        if b == 0 {
            break;
        }
        buf[len] = b;
        len += 1;
    }
    String::from_utf8_lossy(&buf[..len]).into_owned()
}

/// Hook called after `prctl(PR_SET_NAME, name_ptr, ...)` succeeds.
pub(crate) fn on_prctl_set_name(name_ptr: usize) {
    if name_ptr == 0 {
        return;
    }
    // SAFETY: Linux `prctl(PR_SET_NAME)` just returned 0 after reading up to
    // `TASK_COMM_LEN` (16) bytes from `name_ptr`.
    let name = unsafe { read_bounded_name(name_ptr as *const u8, TASK_COMM_LEN) };
    handle_current_named_thread(&name);
}

/// `pthread_setname_np` shim that forwards to glibc and applies dynamic P-core
/// affinity in-thread when the calling thread names itself.
///
/// Remote `pthread_setname_np(other_thread, ...)` calls are forwarded unchanged
/// without issuing a remote `pthread_setaffinity_np`, eliminating TOCTOU races
/// against detached/exiting `pthread_t` handles and keeping all slot ownership
/// in-thread with live TIDs and thread-exit cleanup.
pub(crate) extern "C" fn bionic_pthread_setname_np(
    thread: libc::pthread_t,
    name: *const c_char,
) -> c_int {
    // SAFETY: forwards caller arguments unchanged to glibc's `pthread_setname_np`.
    let rc = unsafe { host_pthread_setname_np(thread, name) };
    if rc == 0 && !name.is_null() {
        // SAFETY: `pthread_equal` compares two `pthread_t` handles safely.
        let is_self = unsafe { libc::pthread_equal(thread, libc::pthread_self()) != 0 };
        if is_self {
            // SAFETY: glibc's `pthread_setname_np` returned 0, which only
            // succeeds for a valid NUL-terminated name of <= 15 bytes.
            let parsed = unsafe { read_bounded_name(name as *const u8, TASK_COMM_LEN) };
            handle_current_named_thread(&parsed);
        }
    }
    rc
}

// ------------------------------------------------ unpinned thread-spawn shims

static HOST_PTHREAD_CREATE: AtomicUsize = AtomicUsize::new(0);
static HOST_AAUDIO_OPEN_STREAM: AtomicUsize = AtomicUsize::new(0);
static HOST_AAUDIO_REQUEST_START: AtomicUsize = AtomicUsize::new(0);

type PthreadCreateFn = unsafe extern "C" fn(
    *mut libc::pthread_t,
    *const c_void,
    Option<unsafe extern "C" fn(*mut c_void) -> *mut c_void>,
    *mut c_void,
) -> c_int;

extern "C" fn bionic_pthread_create(
    thread: *mut libc::pthread_t,
    attr: *const c_void,
    start_routine: Option<unsafe extern "C" fn(*mut c_void) -> *mut c_void>,
    arg: *mut c_void,
) -> c_int {
    let f = HOST_PTHREAD_CREATE.load(Ordering::Acquire);
    if f == 0 {
        return libc::ENOSYS;
    }
    // SAFETY: `HOST_PTHREAD_CREATE` stores `cordial_pthread_create` registered
    // by `wrap_pthread_create`, which has the exact POSIX `pthread_create` ABI.
    let inner: PthreadCreateFn = unsafe { std::mem::transmute(f) };
    with_unpinned_affinity(|| unsafe { inner(thread, attr, start_routine, arg) })
}

/// Wrap `native/thread_trace.cpp`'s `pthread_create` entry point so child
/// threads created by a pinned thread always inherit the full allowed CPU mask.
pub(crate) fn wrap_pthread_create(inner: *mut c_void) -> *mut c_void {
    if inner.is_null() {
        return inner;
    }
    HOST_PTHREAD_CREATE.store(inner as usize, Ordering::Release);
    bionic_pthread_create as *const () as *mut c_void
}

extern "C" fn bionic_aaudio_open_stream(
    builder: *mut c_void,
    stream_out: *mut *mut c_void,
) -> i32 {
    let f = HOST_AAUDIO_OPEN_STREAM.load(Ordering::Acquire);
    if f == 0 {
        return -899; // AAUDIO_ERROR_UNAVAILABLE
    }
    type Fn_ = unsafe extern "C" fn(*mut c_void, *mut *mut c_void) -> i32;
    // SAFETY: `HOST_AAUDIO_OPEN_STREAM` stores `aaudio.cpp`'s
    // `AAudioStreamBuilder_openStream` entry point.
    let inner: Fn_ = unsafe { std::mem::transmute(f) };
    with_unpinned_affinity(|| unsafe { inner(builder, stream_out) })
}

/// Wrap `AAudioStreamBuilder_openStream` so PipeWire playback threads created
/// while opening an audio stream never inherit a P-core-only mask.
pub(crate) fn wrap_aaudio_open_stream(inner: *mut c_void) -> *mut c_void {
    if inner.is_null() {
        return inner;
    }
    HOST_AAUDIO_OPEN_STREAM.store(inner as usize, Ordering::Release);
    bionic_aaudio_open_stream as *const () as *mut c_void
}

extern "C" fn bionic_aaudio_request_start(stream: *mut c_void) -> i32 {
    let f = HOST_AAUDIO_REQUEST_START.load(Ordering::Acquire);
    if f == 0 {
        return -899; // AAUDIO_ERROR_UNAVAILABLE
    }
    type Fn_ = unsafe extern "C" fn(*mut c_void) -> i32;
    // SAFETY: `HOST_AAUDIO_REQUEST_START` stores `aaudio.cpp`'s
    // `AAudioStream_requestStart` entry point.
    let inner: Fn_ = unsafe { std::mem::transmute(f) };
    with_unpinned_affinity(|| unsafe { inner(stream) })
}

/// Wrap `AAudioStream_requestStart` so PipeWire capture and audio consumer
/// threads spawned on stream start never inherit a P-core-only mask.
pub(crate) fn wrap_aaudio_request_start(inner: *mut c_void) -> *mut c_void {
    if inner.is_null() {
        return inner;
    }
    HOST_AAUDIO_REQUEST_START.store(inner as usize, Ordering::Release);
    bionic_aaudio_request_start as *const () as *mut c_void
}

/// Thread-affinity symbol overrides registered into the bionic symbol table.
pub fn overrides() -> Vec<(&'static str, *mut c_void)> {
    vec![(
        "pthread_setname_np",
        bionic_pthread_setname_np as *const () as *mut c_void,
    )]
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU64;

    static NEXT_DIR_ID: AtomicU64 = AtomicU64::new(0);

    fn temp_cpu_root(tag: &str) -> std::path::PathBuf {
        let id = NEXT_DIR_ID.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "cordial-affinity-test-{}-{tag}-{id}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn write_cpu(
        root: &Path,
        cpu_id: usize,
        online: Option<&str>,
        core_cpus_list: &str,
        capacity: Option<u64>,
        max_freq: Option<u64>,
    ) {
        let cpu = root.join(format!("cpu{cpu_id}"));
        std::fs::create_dir_all(cpu.join("topology")).unwrap();
        if let Some(o) = online {
            std::fs::write(cpu.join("online"), format!("{o}\n")).unwrap();
        }
        std::fs::write(cpu.join("topology/core_cpus_list"), format!("{core_cpus_list}\n")).unwrap();
        if let Some(cap) = capacity {
            std::fs::write(cpu.join("cpu_capacity"), format!("{cap}\n")).unwrap();
        }
        if let Some(freq) = max_freq {
            std::fs::create_dir_all(cpu.join("cpufreq")).unwrap();
            std::fs::write(cpu.join("cpufreq/cpuinfo_max_freq"), format!("{freq}\n")).unwrap();
        }
    }

    #[test]
    fn t6041_10p_4e_topology_detects_all_ten_pcores_and_reserves_two_hot_cores() {
        let root = temp_cpu_root("t6041");
        // 4 E-cores (cpu0..3) at capacity 384, 2.592 GHz
        for id in 0..4 {
            let online = if id == 0 { None } else { Some("1") };
            write_cpu(&root, id, online, &id.to_string(), Some(384), Some(2_592_000));
        }
        // 10 P-cores (cpu4..13) at capacity 1024, 4.512 GHz
        for id in 4..14 {
            write_cpu(&root, id, Some("1"), &id.to_string(), Some(1024), Some(4_512_000));
        }

        let topo = detect_pcore_topology_in(&root).expect("10P+4E must be detected as hybrid");
        assert_eq!(topo.pcore_cpus, (4..14).collect::<Vec<_>>());
        assert_eq!(topo.total_online_cpus, 14);
        assert_eq!(topo.pcore_physical_count, 10);

        let all = (0..14).collect::<Vec<_>>();
        let plan = effective_pcore_plan(&topo, &all, 1024).expect("effective plan");
        assert_eq!(plan.cpus, (4..14).collect::<Vec<_>>());
        assert_eq!(plan.physical_cores, 10);
        // 10 physical P-cores minus 2 reserved for Main + Vulkan render = 8 workers.
        assert_eq!(plan.worker_budget, 8);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn arm_1_3_4_big_little_widens_past_single_prime_core() {
        let root = temp_cpu_root("arm-1-3-4");
        // 4 LITTLE cores (cpu0..3) at capacity 384
        for id in 0..4 {
            let online = if id == 0 { None } else { Some("1") };
            write_cpu(&root, id, online, &id.to_string(), Some(384), Some(1_800_000));
        }
        // 3 big cores (cpu4..6) at capacity 768 (< 85% of 1024)
        for id in 4..7 {
            write_cpu(&root, id, Some("1"), &id.to_string(), Some(768), Some(2_800_000));
        }
        // 1 prime core (cpu7) at capacity 1024
        write_cpu(&root, 7, Some("1"), "7", Some(1024), Some(3_300_000));

        let topo = detect_pcore_topology_in(&root)
            .expect("1+3+4 must widen to prime+big instead of pinning to 1 prime core");
        assert_eq!(topo.pcore_cpus, vec![4, 5, 6, 7]);
        assert_eq!(topo.pcore_physical_count, 4);
        assert_eq!(topo.total_online_cpus, 8);

        let plan = effective_pcore_plan(&topo, &(0..8).collect::<Vec<_>>(), 1024).unwrap();
        assert_eq!(plan.cpus, vec![4, 5, 6, 7]);
        assert_eq!(plan.physical_cores, 4);
        assert_eq!(plan.worker_budget, 2);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn small_2p_8e_topology_disables_pinning_to_avoid_oversubscription() {
        let root = temp_cpu_root("2p-8e");
        // 2 SMT P-cores (4 logical CPUs) + 8 E-cores.
        for (a, b) in [(0, 1), (2, 3)] {
            let sibs = format!("{a},{b}");
            write_cpu(&root, a, if a == 0 { None } else { Some("1") }, &sibs, None, Some(5_000_000));
            write_cpu(&root, b, Some("1"), &sibs, None, Some(5_000_000));
        }
        for id in 4..12 {
            write_cpu(&root, id, Some("1"), &id.to_string(), None, Some(3_800_000));
        }

        // Only 2 physical P-cores -> disabled cleanly so Main + render + workers
        // are never jammed onto 2 physical cores while 8 E-cores sit idle.
        assert_eq!(detect_pcore_topology_in(&root), None);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn hybrid_x86_policy_fallback_handles_smt_pcores_and_cpuset_physical_counts() {
        let root = temp_cpu_root("hybrid-x86-policy");
        // 4 SMT P-cores (0,1; 2,3; 4,5; 6,7) + 4 E-cores (8..11), no cpu_capacity
        // and no per-CPU cpufreq symlink — only cpufreq/policy*.
        for (a, b) in [(0, 1), (2, 3), (4, 5), (6, 7)] {
            let sibs = format!("{a},{b}");
            write_cpu(&root, a, if a == 0 { None } else { Some("1") }, &sibs, None, None);
            write_cpu(&root, b, Some("1"), &sibs, None, None);
        }
        for id in 8..12 {
            write_cpu(&root, id, Some("1"), &id.to_string(), None, None);
        }
        let p0 = root.join("cpufreq/policy0");
        let p8 = root.join("cpufreq/policy8");
        std::fs::create_dir_all(&p0).unwrap();
        std::fs::create_dir_all(&p8).unwrap();
        std::fs::write(p0.join("cpuinfo_max_freq"), "5400000\n").unwrap();
        std::fs::write(p0.join("related_cpus"), "0-7\n").unwrap();
        std::fs::write(p8.join("cpuinfo_max_freq"), "4000000\n").unwrap();
        std::fs::write(p8.join("affected_cpus"), "8-11\n").unwrap();

        let topo = detect_pcore_topology_in(&root).expect("hybrid x86 policy* must detect P-cores");
        assert_eq!(topo.pcore_cpus, vec![0, 1, 2, 3, 4, 5, 6, 7]);
        assert_eq!(topo.total_online_cpus, 12);
        assert_eq!(topo.pcore_physical_count, 4);

        // Full mask: 4 physical P-cores -> worker budget = 2 (4 - 2).
        let full = effective_pcore_plan(&topo, &(0..12).collect::<Vec<_>>(), 1024).unwrap();
        assert_eq!(full.physical_cores, 4);
        assert_eq!(full.worker_budget, 2);

        // Cpuset with 2 physical SMT P-cores (4 logical CPUs 0..3) + E-cores 8..11:
        // must count 2 effective physical cores (< 3), NOT 4 logical CPUs -> disabled.
        assert_eq!(effective_pcore_plan(&topo, &[0, 1, 2, 3, 8, 9, 10, 11], 1024), None);

        // Cpuset with 3 physical SMT P-cores (6 logical CPUs 0..5) + E-cores 8..11:
        // counts 3 effective physical cores -> worker budget = 1 (3 - 2).
        let three_p = effective_pcore_plan(&topo, &[0, 1, 2, 3, 4, 5, 8, 9, 10, 11], 1024).unwrap();
        assert_eq!(three_p.cpus, vec![0, 1, 2, 3, 4, 5]);
        assert_eq!(three_p.physical_cores, 3);
        assert_eq!(three_p.worker_budget, 1);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn homogeneous_cpu_is_a_noop() {
        let root = temp_cpu_root("homogeneous");
        for id in 0..8 {
            write_cpu(
                &root,
                id,
                if id == 0 { None } else { Some("1") },
                &id.to_string(),
                Some(1024),
                Some(5_000_000),
            );
        }
        assert_eq!(detect_pcore_topology_in(&root), None);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn offline_cpus_are_excluded_from_topology_and_mask() {
        let root = temp_cpu_root("offline");
        for id in 0..4 {
            write_cpu(
                &root,
                id,
                if id == 0 { None } else { Some("1") },
                &id.to_string(),
                Some(400),
                Some(2_400_000),
            );
        }
        // 6 P-cores (cpu4..9), mark cpu8 and cpu9 offline -> 4 online P-cores remain.
        for id in 4..10 {
            let online = if id >= 8 { Some("0") } else { Some("1") };
            write_cpu(&root, id, online, &id.to_string(), Some(1024), Some(4_500_000));
        }

        let topo = detect_pcore_topology_in(&root).expect("4 online P-cores remain");
        assert_eq!(topo.pcore_cpus, vec![4, 5, 6, 7]);
        assert_eq!(topo.total_online_cpus, 8);
        assert_eq!(topo.pcore_physical_count, 4);

        // Offlining 2 more P-cores leaves only 2 physical P-cores (< 3) -> disabled.
        for id in 6..8 {
            std::fs::write(root.join(format!("cpu{id}/online")), "0\n").unwrap();
        }
        assert_eq!(detect_pcore_topology_in(&root), None);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn missing_or_empty_sysfs_returns_none_cleanly() {
        let missing = temp_cpu_root("missing");
        let _ = std::fs::remove_dir_all(&missing);
        assert_eq!(detect_pcore_topology_in(&missing), None);

        let empty = temp_cpu_root("empty");
        assert_eq!(detect_pcore_topology_in(&empty), None);
        let _ = std::fs::remove_dir_all(&empty);
    }

    #[test]
    fn effective_plan_intersects_cpuset_and_avoids_empty_or_redundant_pin() {
        let topo = PcoreTopology {
            pcore_cpus: (4..14).collect(),
            pcore_core_keys: (4..14).map(|c| (c, CoreKey::Logical(c))).collect(),
            total_online_cpus: 14,
            pcore_physical_count: 10,
        };
        let all = (0..14).collect::<Vec<_>>();
        let full = effective_pcore_plan(&topo, &all, 1024).unwrap();
        assert_eq!(full.cpus, (4..14).collect::<Vec<_>>());
        assert_eq!(full.worker_budget, 8);

        // Cgroup restricted to E-cores 0..3 -> intersection is empty -> no-op.
        assert_eq!(effective_pcore_plan(&topo, &[0, 1, 2, 3], 1024), None);

        // Cgroup already restricted strictly to P-cores 4..7 -> already optimal -> no-op.
        assert_eq!(effective_pcore_plan(&topo, &[4, 5, 6, 7], 1024), None);

        // Cgroup allows mixed 2..7 -> narrows cleanly to 4 P-cores (budget 2).
        let mixed = effective_pcore_plan(&topo, &[2, 3, 4, 5, 6, 7], 1024).unwrap();
        assert_eq!(mixed.cpus, vec![4, 5, 6, 7]);
        assert_eq!(mixed.physical_cores, 4);
        assert_eq!(mixed.worker_budget, 2);

        // CPUs >= CPU_SETSIZE are safely filtered out.
        let wide_topo = PcoreTopology {
            pcore_cpus: vec![4, 5, 6, 1024],
            pcore_core_keys: vec![
                (4, CoreKey::Logical(4)),
                (5, CoreKey::Logical(5)),
                (6, CoreKey::Logical(6)),
                (1024, CoreKey::Logical(1024)),
            ],
            total_online_cpus: 6,
            pcore_physical_count: 4,
        };
        let filtered = effective_pcore_plan(&wide_topo, &[0, 4, 5, 6, 1024], 1024).unwrap();
        assert_eq!(filtered.cpus, vec![4, 5, 6]);
        assert_eq!(filtered.physical_cores, 3);
        assert_eq!(filtered.worker_budget, 1);
    }

    #[test]
    fn thread_name_classification_pins_main_and_workers_and_excludes_audio() {
        assert_eq!(classify_thread_name("Main"), ThreadClass::HotMain);
        assert_eq!(classify_thread_name(" Main"), ThreadClass::HotMain);
        assert_eq!(classify_thread_name(" Main "), ThreadClass::HotMain);
        assert_eq!(classify_thread_name("\tMain\n"), ThreadClass::HotMain);
        assert_eq!(classify_thread_name("RBX Worker A"), ThreadClass::HotWorker);
        assert_eq!(classify_thread_name("RBX Worker D"), ThreadClass::HotWorker);
        assert_eq!(classify_thread_name("RBX Worker 0"), ThreadClass::HotWorker);
        assert_eq!(classify_thread_name("RBX Worker"), ThreadClass::HotWorker);

        // Live Roblox builds name TaskScheduler workers with a leading ASCII
        // space (`" RBX Worker A"` .. `" RBX Worker N"`).
        for suffix in 'A'..='N' {
            let name = format!(" RBX Worker {suffix}");
            assert_eq!(
                classify_thread_name(&name),
                ThreadClass::HotWorker,
                "{name:?} must classify as HotWorker"
            );
        }
        for spaced_worker in [
            "  RBX Worker 0",
            " RBX Worker 1 ",
            "\tRBX Worker Z\n",
            "  RBX Worker  ",
        ] {
            assert_eq!(
                classify_thread_name(spaced_worker),
                ThreadClass::HotWorker,
                "{spaced_worker:?} must classify as HotWorker"
            );
        }

        // Audio / media threads must NEVER be pinned/starved, even with
        // leading/trailing whitespace or an `RBX Worker` prefix.
        for audio in [
            "AAudio",
            " AAudio",
            "AAudioPlayer",
            "FMOD mixer",
            " FMOD mixer",
            "FMOD stream",
            "PipeWire",
            " PipeWire",
            "pw-data-loop",
            " pw-data-loop",
            "AudioThread",
            "RBX Audio",
            "RBX Worker Audio",
            " RBX Worker Audio",
            "OpenSL ES",
            "SoundMixer",
            "PulseAudio",
        ] {
            assert_eq!(
                classify_thread_name(audio),
                ThreadClass::ExcludedAudio,
                "{audio:?} must be excluded"
            );
        }

        // Background / Mesa / driver / network / unrelated threads stay untouched.
        for other in [
            "HttpClient",
            "HttpThreadPool",
            "Telemetry",
            "GC Thread",
            "MainLoop",
            " MainLoop",
            "main",
            " main",
            "Worker 0",
            " Worker 0",
            "hk_submit",
            "shader$0",
            "disk_cache:0",
            "util_queue",
            "gallium_drv:0",
            "",
            "   ",
            "\t\n",
        ] {
            assert_eq!(
                classify_thread_name(other),
                ThreadClass::Other,
                "{other:?} must stay Other"
            );
        }
    }

    #[test]
    fn leading_space_rbx_worker_name_pins_under_worker_budget() {
        let Some((allowed_cpus, allowed_mask)) = read_process_allowed_cpus() else {
            return;
        };
        if allowed_cpus.len() < 2 {
            return;
        }
        let pcore_cpus = vec![allowed_cpus[0]];
        let pcore_mask = cpus_to_mask(&pcore_cpus);
        let pol = AffinityPolicy {
            pcore_mask,
            allowed_mask,
            workers: Mutex::new(WorkerSlots::new(2)),
            render_threads: Mutex::new(RenderThreads::default()),
            logged_error: AtomicBool::new(false),
        };

        std::thread::spawn(move || {
            handle_current_named_thread_with_policy(&pol, " RBX Worker A");
            let (cpus_after, _) = read_process_allowed_cpus().unwrap();
            assert_eq!(
                cpus_after, pcore_cpus,
                "leading-space RBX Worker thread must pin to P-cores"
            );
            assert_eq!(pol.workers.lock().unwrap().len(), 1);

            // Renaming to an audio or Mesa helper thread releases the slot and unpins.
            handle_current_named_thread_with_policy(&pol, " pw-data-loop");
            let (cpus_unpinned, _) = read_process_allowed_cpus().unwrap();
            assert_eq!(cpus_unpinned, allowed_cpus);
            assert_eq!(pol.workers.lock().unwrap().len(), 0);
        })
        .join()
        .unwrap();
    }

    #[test]
    fn worker_slot_budget_refreshes_reused_pthread_tid_and_prunes_exited_tids() {
        let mut slots = WorkerSlots::new(2);
        let mut alive: HashSet<i32> = [101, 102, 103, 201].into_iter().collect();

        assert!(slots.try_claim(WorkerKey::local(0x1001, 101), |t| alive.contains(&t)));
        assert!(slots.try_claim(WorkerKey::local(0x1002, 102), |t| alive.contains(&t)));
        assert_eq!(slots.len(), 2);

        // Budget exhausted while both 101 and 102 are alive -> 103 refused.
        assert!(!slots.try_claim(WorkerKey::local(0x1003, 103), |t| alive.contains(&t)));

        // Simulate glibc recycling `pthread_t` 0x1001 onto new live TID 201
        // after old TID 101 exited: slot MUST update its stored TID to 201 so
        // a later prune does not evict live worker 201!
        alive.remove(&101);
        assert!(slots.try_claim(WorkerKey::local(0x1001, 201), |t| alive.contains(&t)));
        assert_eq!(slots.len(), 2);
        // Because 0x1001 now holds live TID 201 (and 102 is alive), 103 is still refused.
        assert!(!slots.try_claim(WorkerKey::local(0x1003, 103), |t| alive.contains(&t)));

        // Once TID 201 exits, pruning frees its slot for 103.
        alive.remove(&201);
        assert!(slots.try_claim(WorkerKey::local(0x1003, 103), |t| alive.contains(&t)));
        assert_eq!(slots.len(), 2);

        // Releasing a slot works cleanly.
        assert!(slots.release(WorkerKey::local(0x1002, 102)));
        assert_eq!(slots.len(), 1);
    }

    #[test]
    fn env_flag_defaults_on_and_honors_disable_values() {
        assert!(affinity_env_enabled(None));
        assert!(affinity_env_enabled(Some("")));
        assert!(affinity_env_enabled(Some("1")));
        assert!(affinity_env_enabled(Some("on")));
        assert!(affinity_env_enabled(Some("true")));
        assert!(!affinity_env_enabled(Some("0")));
        assert!(!affinity_env_enabled(Some("off")));
        assert!(!affinity_env_enabled(Some("OFF")));
        assert!(!affinity_env_enabled(Some("false")));
        assert!(!affinity_env_enabled(Some("no")));
    }

    #[test]
    fn parse_cpu_list_handles_ranges_singles_and_whitespace() {
        assert_eq!(parse_cpu_list("0-3, 8, 10-12\n"), vec![0, 1, 2, 3, 8, 10, 11, 12]);
        assert_eq!(parse_cpu_list(""), Vec::<usize>::new());
        assert_eq!(parse_cpu_list("4-2,bad,7"), vec![7]);
    }

    #[test]
    fn live_bionic_pthread_setname_np_preserves_errno_and_forwards_name() {
        // Run on a dedicated thread so we never rename the test harness thread.
        let handle = std::thread::spawn(|| unsafe {
            let errno_ptr = libc::__errno_location();
            *errno_ptr = libc::ENOENT;
            let rc = bionic_pthread_setname_np(libc::pthread_self(), c" RBX Worker T".as_ptr());
            assert_eq!(rc, 0);
            assert_eq!(*errno_ptr, libc::ENOENT, "errno must be preserved across affinity hook");

            let mut comm = [0u8; 16];
            assert_eq!(
                libc::prctl(libc::PR_GET_NAME, comm.as_mut_ptr(), 0, 0, 0),
                0
            );
            let len = comm.iter().position(|&b| b == 0).unwrap_or(comm.len());
            assert_eq!(&comm[..len], b" RBX Worker T");

            // Overlong (>15 byte) name returns ERANGE cleanly without touching affinity.
            *errno_ptr = libc::EAGAIN;
            let rc_long = bionic_pthread_setname_np(
                libc::pthread_self(),
                c"ThisNameIsWayTooLongForLinux".as_ptr(),
            );
            assert_eq!(rc_long, libc::ERANGE);
            assert_eq!(*errno_ptr, libc::EAGAIN);

            // Render-thread pinning helper is idempotent and preserves errno.
            *errno_ptr = libc::EPIPE;
            pin_current_render_thread_once("vkQueueSubmit");
            pin_current_render_thread_once("vkQueuePresentKHR");
            assert_eq!(*errno_ptr, libc::EPIPE);
            assert_eq!(current_thread_name().as_deref(), Some(" RBX Worker T"));
            assert_eq!(
                classify_thread_name(current_thread_name().as_deref().unwrap()),
                ThreadClass::HotWorker
            );
            assert_eq!(*errno_ptr, libc::EPIPE);
        });
        handle.join().unwrap();
    }

    #[test]
    fn render_hook_enforces_worker_budget_for_submitting_rbx_workers() {
        let Some((allowed_cpus, allowed_mask)) = read_process_allowed_cpus() else {
            return;
        };
        if allowed_cpus.len() < 2 {
            return;
        }
        let pcore_cpus = vec![allowed_cpus[0]];
        let pcore_mask = cpus_to_mask(&pcore_cpus);
        let pol = std::sync::Arc::new(AffinityPolicy {
            pcore_mask,
            allowed_mask,
            workers: Mutex::new(WorkerSlots::new(1)),
            render_threads: Mutex::new(RenderThreads::default()),
            logged_error: AtomicBool::new(false),
        });

        let barrier = std::sync::Arc::new(std::sync::Barrier::new(3));
        let mut handles = Vec::new();
        for idx in 0..3 {
            let pol = pol.clone();
            let barrier = barrier.clone();
            let expected_pcore = pcore_cpus.clone();
            let expected_allowed = allowed_cpus.clone();
            handles.push(std::thread::spawn(move || {
                let name = std::ffi::CString::new(format!("RBX Worker {idx}")).unwrap();
                // SAFETY: `name` is NUL-terminated and <= 15 bytes.
                assert_eq!(
                    unsafe { host_pthread_setname_np(libc::pthread_self(), name.as_ptr()) },
                    0
                );
                pin_current_render_thread_with_policy(&pol, "vkQueueSubmit");
                let (cpus_after, _) = read_process_allowed_cpus().unwrap();
                // Wait so all 3 worker threads are simultaneously alive while
                // we verify only 1 claimed the single worker budget slot.
                barrier.wait();
                let pinned = cpus_after == expected_pcore;
                let full = cpus_after == expected_allowed;
                assert!(pinned || full, "unexpected mask {cpus_after:?}");
                // Clean up this thread's affinity before exit.
                unpin_current_thread(&pol, "cleanup");
                pinned
            }));
        }

        let pinned_count = handles
            .into_iter()
            .map(|h| h.join().unwrap())
            .filter(|&pinned| pinned)
            .count();
        assert_eq!(
            pinned_count, 1,
            "at most worker_budget (1) submitting RBX Worker may be pinned"
        );
    }

    #[test]
    fn unpinned_spawn_guard_gives_unnamed_and_host_named_children_full_mask_and_repins_parent() {
        let Some((allowed_cpus, allowed_mask)) = read_process_allowed_cpus() else {
            return;
        };
        if allowed_cpus.len() < 2 {
            return;
        }
        let pcore_cpus = vec![allowed_cpus[0]];
        let pcore_mask = cpus_to_mask(&pcore_cpus);
        let pol = AffinityPolicy {
            pcore_mask,
            allowed_mask,
            workers: Mutex::new(WorkerSlots::new(1)),
            render_threads: Mutex::new(RenderThreads::default()),
            logged_error: AtomicBool::new(false),
        };

        let expected_full = allowed_cpus.clone();
        let expected_pcore = pcore_cpus.clone();

        // Run on a dedicated thread so the test runner thread's affinity is
        // never modified.
        std::thread::spawn(move || {
            // Pin this parent thread to the strict P-core subset first.
            pin_current_thread(&pol, "Main");
            let (before, _) = read_process_allowed_cpus().unwrap();
            assert_eq!(before, expected_pcore, "parent should be pinned before spawn");

            // SAFETY: thread-local errno slot.
            unsafe { *libc::__errno_location() = libc::EEXIST };

            let (unnamed_cpus, host_named_cpus) = with_unpinned_affinity_using(Some(&pol), || {
                // 1. Unnamed guest-style thread spawned directly via pthread_create.
                extern "C" fn unnamed_entry(arg: *mut c_void) -> *mut c_void {
                    // SAFETY: `arg` points to a boxed `Mutex<Vec<usize>>` joined before return.
                    let slot = unsafe { &*(arg as *const Mutex<Vec<usize>>) };
                    let (cpus, _) = read_process_allowed_cpus().unwrap();
                    *slot.lock().unwrap() = cpus;
                    std::ptr::null_mut()
                }
                let unnamed_result = Mutex::new(Vec::<usize>::new());
                let mut tid: libc::pthread_t = 0;
                // SAFETY: `tid`, `unnamed_entry`, and `&unnamed_result` are valid
                // and `pthread_join` completes before `unnamed_result` drops.
                unsafe {
                    assert_eq!(
                        libc::pthread_create(
                            &mut tid,
                            std::ptr::null(),
                            unnamed_entry,
                            &unnamed_result as *const _ as *mut c_void,
                        ),
                        0
                    );
                    assert_eq!(libc::pthread_join(tid, std::ptr::null_mut()), 0);
                }
                let unnamed = unnamed_result.into_inner().unwrap();

                // 2. Host-named thread (like PipeWire `pw-data-loop` or Mesa `util_queue`).
                let host_named = std::thread::Builder::new()
                    .name("pw-data-loop".into())
                    .spawn(|| read_process_allowed_cpus().unwrap().0)
                    .unwrap()
                    .join()
                    .unwrap();

                (unnamed, host_named)
            });

            // SAFETY: thread-local errno slot.
            assert_eq!(
                unsafe { *libc::__errno_location() },
                libc::EEXIST,
                "unpin guard must preserve caller errno"
            );
            assert_eq!(
                unnamed_cpus, expected_full,
                "unnamed child thread must inherit full allowed CPU mask"
            );
            assert_eq!(
                host_named_cpus, expected_full,
                "host-named child thread must inherit full allowed CPU mask"
            );

            // Parent must be restored to its P-core mask once the guard drops.
            let (after, _) = read_process_allowed_cpus().unwrap();
            assert_eq!(after, expected_pcore, "parent must be re-pinned after spawn");

            // Restore before thread exit.
            unpin_current_thread(&pol, "cleanup");
        })
        .join()
        .unwrap();
    }
}
