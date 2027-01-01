//! Acquire-time `VK_SUBOPTIMAL_KHR` present relay for Wayland direct-scanout
//! dmabuf feedback (Wave 1.1).

use std::ffi::c_void;
use std::sync::OnceLock;

use super::{VK_ERROR_OUT_OF_DATE_KHR, VK_SUBOPTIMAL_KHR, VK_SUCCESS};

#[repr(C)]
struct VkPresentInfoKHR {
    s_type: i32,
    p_next: *const c_void,
    wait_semaphore_count: u32,
    p_wait_semaphores: *const u64,
    swapchain_count: u32,
    p_swapchains: *const u64,
    p_image_indices: *const u32,
    p_results: *mut i32,
}

/// Minimum duration `VK_SUBOPTIMAL_KHR` must persist on a swapchain (and
/// minimum age since creation) before being relayed on `vkQueuePresentKHR`.
/// Keeps this strictly outside animated resize storms (`RESIZE_SETTLE = 120 ms`)
/// where extent changes already drive swapchain recreation — even when a
/// long-lived swapchain enters fullscreen or starts resizing.
const SUBOPTIMAL_RELAY_MIN_AGE: std::time::Duration = std::time::Duration::from_millis(150);

/// When `CORDIAL_SUBOPTIMAL_REBUILD=escalate` is opted into, require at least
/// this many consecutive suboptimal acquires *and* [`SUBOPTIMAL_ESCALATE_MIN_WAIT`]
/// elapsed after relaying `VK_SUBOPTIMAL_KHR` before escalating once to
/// `VK_ERROR_OUT_OF_DATE_KHR` — safely beyond `IMMEDIATE` swapchain pipeline
/// depth (4 images) and decoupled render-thread latency.
const SUBOPTIMAL_ESCALATE_AFTER_ACQUIRES: u32 = 8;
const SUBOPTIMAL_ESCALATE_MIN_WAIT: std::time::Duration = std::time::Duration::from_millis(500);

/// Maximum consecutive suboptimal-triggered rebuilds permitted at the same
/// swapchain extent before capping to prevent infinite recreation loops if a
/// compositor/driver remains permanently suboptimal.
const SUBOPTIMAL_MAX_SAME_EXTENT_REBUILDS: u32 = 1;

/// Consecutive clean (`VK_SUCCESS`) acquires required on a newly recreated
/// swapchain before resetting the same-extent rebuild cap.
const SUBOPTIMAL_CLEAN_ACQUIRES_TO_RESET: u32 = 30;

/// Environment variable controlling whether acquire-time `VK_SUBOPTIMAL_KHR`
/// is safely relayed on `vkQueuePresentKHR` to let the engine recreate its
/// swapchain for Wayland direct-scanout dmabuf feedback tranches.
///
/// - default / `on` / `suboptimal`: relay spec-faithful `VK_SUBOPTIMAL_KHR`
///   (a success code, preserving present semaphore/image ownership semantics).
/// - `escalate` / `out-of-date`: opt-in diagnostic mode that relays
///   `VK_SUBOPTIMAL_KHR` first and escalates once to `VK_ERROR_OUT_OF_DATE_KHR`
///   if the swapchain stays suboptimal for `>= 8` consecutive acquires and
///   `>= 500 ms`.
/// - `0` / `off` / `false` / `no`: disable relay completely.
const SUBOPTIMAL_REBUILD_ENV: &str = "CORDIAL_SUBOPTIMAL_REBUILD";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SuboptimalRebuildPolicy {
    Off,
    SuboptimalOnly,
    EscalateToOutOfDate,
}

fn parse_suboptimal_rebuild_env(raw: Option<&str>) -> SuboptimalRebuildPolicy {
    match raw.map(str::trim).map(str::to_ascii_lowercase).as_deref() {
        Some("0" | "off" | "false" | "no" | "disable" | "disabled") => SuboptimalRebuildPolicy::Off,
        Some("1" | "on" | "true" | "yes" | "enable" | "enabled" | "suboptimal")
        | None
        | Some("") => SuboptimalRebuildPolicy::SuboptimalOnly,
        Some("escalate" | "out-of-date" | "out_of_date") => {
            SuboptimalRebuildPolicy::EscalateToOutOfDate
        }
        Some(other) => {
            eprintln!(
                "[android] vulkan: unrecognized {SUBOPTIMAL_REBUILD_ENV}={other:?}; \
                 defaulting to suboptimal"
            );
            SuboptimalRebuildPolicy::SuboptimalOnly
        }
    }
}

fn suboptimal_rebuild_policy() -> SuboptimalRebuildPolicy {
    static POLICY: OnceLock<SuboptimalRebuildPolicy> = OnceLock::new();
    *POLICY.get_or_init(|| {
        let policy = parse_suboptimal_rebuild_env(
            std::env::var(SUBOPTIMAL_REBUILD_ENV).ok().as_deref(),
        );
        match policy {
            SuboptimalRebuildPolicy::Off => {
                println!(
                    "[android] vulkan: acquire-to-present suboptimal swapchain relay disabled \
                     ({SUBOPTIMAL_REBUILD_ENV}=off)"
                );
            }
            SuboptimalRebuildPolicy::EscalateToOutOfDate => {
                println!(
                    "[android] vulkan: acquire-to-present suboptimal swapchain relay set to \
                     escalate ({SUBOPTIMAL_REBUILD_ENV}=escalate)"
                );
            }
            SuboptimalRebuildPolicy::SuboptimalOnly => {}
        }
        policy
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SuboptimalRelayStage {
    /// No suboptimal acquire pending for the active swapchain.
    Idle,
    /// Acquire returned `VK_SUBOPTIMAL_KHR` starting at `since`; relay
    /// `VK_SUBOPTIMAL_KHR` once on `vkQueuePresentKHR` once both swapchain age
    /// and `now - since` are at least [`SUBOPTIMAL_RELAY_MIN_AGE`].
    SuboptimalPending { since: std::time::Instant },
    /// Already relayed `VK_SUBOPTIMAL_KHR` once on this swapchain (only used in
    /// [`SuboptimalRebuildPolicy::EscalateToOutOfDate`] mode); tracks
    /// consecutive suboptimal acquires and elapsed time since `sent_at`.
    SentSuboptimal { sent_at: std::time::Instant, consecutive_suboptimal: u32 },
    /// Opt-in escalation: engine stayed suboptimal beyond pipeline depth and
    /// grace window, so relay `VK_ERROR_OUT_OF_DATE_KHR` once on present.
    OutOfDatePending,
    /// Blocked only by the same-extent rebuild cap (`same_extent_rebuilds >= 1`);
    /// clears back to `Idle` once `SUBOPTIMAL_CLEAN_ACQUIRES_TO_RESET` clean
    /// acquires prove the swapchain stabilized.
    Capped,
    /// This swapchain has already relayed its full budget; never relay again
    /// on this handle regardless of alternating `VK_SUCCESS`/`VK_SUBOPTIMAL_KHR`.
    Exhausted,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct RelayedPresent {
    result: i32,
    extent: (u32, u32),
    escalated: bool,
}

/// Pure, bounded state machine that relays Mesa Wayland WSI's acquire-time
/// `VK_SUBOPTIMAL_KHR` (raised when a compositor sends a scanout
/// `zwp_linux_dmabuf_feedback_v1` tranche on fullscreen entry, and never
/// returned by `wsi_wl_swapchain_queue_present`) to `vkQueuePresentKHR` after
/// the frame has rendered and presented cleanly.
///
/// Preserves issue #39's `vkAcquireNextImageKHR` `VK_SUBOPTIMAL_KHR -> VK_SUCCESS`
/// normalization so Roblox never hits its `VK_NULL_HANDLE` acquire-barrier bug,
/// while preventing infinite rebuild loops via per-swapchain exhaustion and a
/// same-extent rebuild cap. Live M4 Max verification of `directScanoutTo != 0`
/// with this relay is `INFERRED` from Mesa `wsi_common_wayland.c` and Hyprland
/// `Monitor.cpp` until tested on hardware.
#[derive(Debug, Clone, Copy)]
struct SuboptimalRelayState {
    swapchain: u64,
    extent: (u32, u32),
    created_at: Option<std::time::Instant>,
    stage: SuboptimalRelayStage,
    relayed_on_current: bool,
    same_extent_rebuilds: u32,
    clean_acquires: u32,
    logged_cap_for_current: bool,
}

impl SuboptimalRelayState {
    const fn new() -> Self {
        Self {
            swapchain: 0,
            extent: (0, 0),
            created_at: None,
            stage: SuboptimalRelayStage::Idle,
            relayed_on_current: false,
            same_extent_rebuilds: 0,
            clean_acquires: 0,
            logged_cap_for_current: false,
        }
    }

    /// True while acquire or present hooks need to consult the mutex.
    /// In steady state (optimal swapchain with zero pending rebuild cap),
    /// this returns `false` so hot frames take zero locks.
    fn tracking_active(&self) -> bool {
        self.same_extent_rebuilds > 0
            || !matches!(
                self.stage,
                SuboptimalRelayStage::Idle | SuboptimalRelayStage::Exhausted
            )
    }

    /// True while `vkQueuePresentKHR` might relay a result on this frame.
    fn present_relay_armed(&self) -> bool {
        matches!(
            self.stage,
            SuboptimalRelayStage::SuboptimalPending { .. }
                | SuboptimalRelayStage::OutOfDatePending
        )
    }

    fn on_swapchain_created(
        &mut self,
        swapchain: u64,
        extent: (u32, u32),
        now: std::time::Instant,
    ) {
        if swapchain == 0 {
            return;
        }
        if extent != self.extent {
            self.same_extent_rebuilds = 0;
        } else if self.relayed_on_current {
            self.same_extent_rebuilds = self.same_extent_rebuilds.saturating_add(1);
        }
        self.swapchain = swapchain;
        self.extent = extent;
        self.created_at = Some(now);
        self.stage = SuboptimalRelayStage::Idle;
        self.relayed_on_current = false;
        self.clean_acquires = 0;
        self.logged_cap_for_current = false;
    }

    /// Record an acquire result for `swapchain`. Returns `Some(extent)` on the
    /// one-time edge where a same-extent rebuild cap suppresses further relays.
    fn on_acquire(
        &mut self,
        swapchain: u64,
        rc: i32,
        now: std::time::Instant,
        policy: SuboptimalRebuildPolicy,
    ) -> Option<(u32, u32)> {
        if swapchain == 0 || swapchain != self.swapchain || policy == SuboptimalRebuildPolicy::Off {
            return None;
        }
        match rc {
            VK_SUCCESS => {
                // Only disarm `SuboptimalPending` before any relay has been sent
                // on this handle. Once `relayed_on_current` is true, alternating
                // `VK_SUCCESS`/`VK_SUBOPTIMAL_KHR` can never re-arm a second
                // `VK_SUBOPTIMAL_KHR` relay; in `EscalateToOutOfDate` mode it
                // only resets the consecutive suboptimal counter.
                match self.stage {
                    SuboptimalRelayStage::SuboptimalPending { .. } if !self.relayed_on_current => {
                        self.stage = SuboptimalRelayStage::Idle;
                    }
                    SuboptimalRelayStage::SentSuboptimal { sent_at, .. } => {
                        self.stage = SuboptimalRelayStage::SentSuboptimal {
                            sent_at,
                            consecutive_suboptimal: 0,
                        };
                    }
                    SuboptimalRelayStage::OutOfDatePending => {
                        self.stage = SuboptimalRelayStage::SentSuboptimal {
                            sent_at: now,
                            consecutive_suboptimal: 0,
                        };
                    }
                    SuboptimalRelayStage::Idle
                    | SuboptimalRelayStage::SuboptimalPending { .. }
                    | SuboptimalRelayStage::Capped
                    | SuboptimalRelayStage::Exhausted => {}
                }
                if self.same_extent_rebuilds > 0 {
                    self.clean_acquires = self.clean_acquires.saturating_add(1);
                    if self.clean_acquires >= SUBOPTIMAL_CLEAN_ACQUIRES_TO_RESET {
                        self.same_extent_rebuilds = 0;
                        self.clean_acquires = 0;
                        if self.stage == SuboptimalRelayStage::Capped {
                            self.stage = SuboptimalRelayStage::Idle;
                            self.logged_cap_for_current = false;
                        }
                    }
                }
                None
            }
            VK_SUBOPTIMAL_KHR => {
                self.clean_acquires = 0;
                if self.same_extent_rebuilds >= SUBOPTIMAL_MAX_SAME_EXTENT_REBUILDS {
                    self.stage = SuboptimalRelayStage::Capped;
                    if !self.logged_cap_for_current {
                        self.logged_cap_for_current = true;
                        return Some(self.extent);
                    }
                    return None;
                }
                match self.stage {
                    SuboptimalRelayStage::Idle => {
                        self.stage = SuboptimalRelayStage::SuboptimalPending { since: now };
                    }
                    SuboptimalRelayStage::SentSuboptimal {
                        sent_at,
                        consecutive_suboptimal,
                    } if policy == SuboptimalRebuildPolicy::EscalateToOutOfDate => {
                        let next = consecutive_suboptimal.saturating_add(1);
                        if next >= SUBOPTIMAL_ESCALATE_AFTER_ACQUIRES
                            && now.saturating_duration_since(sent_at) >= SUBOPTIMAL_ESCALATE_MIN_WAIT
                        {
                            self.stage = SuboptimalRelayStage::OutOfDatePending;
                        } else {
                            self.stage = SuboptimalRelayStage::SentSuboptimal {
                                sent_at,
                                consecutive_suboptimal: next,
                            };
                        }
                    }
                    SuboptimalRelayStage::SuboptimalPending { .. }
                    | SuboptimalRelayStage::SentSuboptimal { .. }
                    | SuboptimalRelayStage::OutOfDatePending
                    | SuboptimalRelayStage::Capped
                    | SuboptimalRelayStage::Exhausted => {}
                }
                None
            }
            _ => None,
        }
    }

    fn on_swapchain_destroyed(&mut self, swapchain: u64) {
        if swapchain != 0 && swapchain == self.swapchain {
            self.swapchain = 0;
            self.created_at = None;
            self.stage = SuboptimalRelayStage::Idle;
            self.relayed_on_current = false;
            self.logged_cap_for_current = false;
        }
    }

    /// Check whether `vkQueuePresentKHR` (whose host call returned `VK_SUCCESS`)
    /// should relay a swapchain-recreation code for `swapchain`.
    fn on_present(
        &mut self,
        swapchain: u64,
        now: std::time::Instant,
        policy: SuboptimalRebuildPolicy,
    ) -> Option<RelayedPresent> {
        if swapchain == 0 || swapchain != self.swapchain || policy == SuboptimalRebuildPolicy::Off {
            return None;
        }
        let created_at = self.created_at?;
        if now.saturating_duration_since(created_at) < SUBOPTIMAL_RELAY_MIN_AGE {
            return None;
        }
        match self.stage {
            SuboptimalRelayStage::SuboptimalPending { since } => {
                if now.saturating_duration_since(since) < SUBOPTIMAL_RELAY_MIN_AGE {
                    return None;
                }
                self.stage = match policy {
                    SuboptimalRebuildPolicy::EscalateToOutOfDate => {
                        SuboptimalRelayStage::SentSuboptimal {
                            sent_at: now,
                            consecutive_suboptimal: 0,
                        }
                    }
                    SuboptimalRebuildPolicy::SuboptimalOnly | SuboptimalRebuildPolicy::Off => {
                        SuboptimalRelayStage::Exhausted
                    }
                };
                self.relayed_on_current = true;
                Some(RelayedPresent {
                    result: VK_SUBOPTIMAL_KHR,
                    extent: self.extent,
                    escalated: false,
                })
            }
            SuboptimalRelayStage::OutOfDatePending
                if policy == SuboptimalRebuildPolicy::EscalateToOutOfDate =>
            {
                self.stage = SuboptimalRelayStage::Exhausted;
                self.relayed_on_current = true;
                Some(RelayedPresent {
                    result: VK_ERROR_OUT_OF_DATE_KHR,
                    extent: self.extent,
                    escalated: true,
                })
            }
            SuboptimalRelayStage::Idle
            | SuboptimalRelayStage::SentSuboptimal { .. }
            | SuboptimalRelayStage::OutOfDatePending
            | SuboptimalRelayStage::Capped
            | SuboptimalRelayStage::Exhausted => None,
        }
    }
}

static SUBOPTIMAL_RELAY: std::sync::Mutex<SuboptimalRelayState> =
    std::sync::Mutex::new(SuboptimalRelayState::new());
static SUBOPTIMAL_TRACKING_ACTIVE: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);
static SUBOPTIMAL_PRESENT_ARMED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

fn sync_suboptimal_relay_flags(state: &SuboptimalRelayState) {
    SUBOPTIMAL_TRACKING_ACTIVE.store(state.tracking_active(), std::sync::atomic::Ordering::Release);
    SUBOPTIMAL_PRESENT_ARMED.store(state.present_relay_armed(), std::sync::atomic::Ordering::Release);
}

fn note_swapchain_for_suboptimal_relay(swapchain: u64, extent: (u32, u32)) {
    #[cfg(feature = "vr")]
    if crate::android::xr_mirror::SESSION.load(std::sync::atomic::Ordering::Relaxed) {
        return;
    }
    if suboptimal_rebuild_policy() == SuboptimalRebuildPolicy::Off {
        return;
    }
    let mut state = SUBOPTIMAL_RELAY.lock().unwrap_or_else(|e| e.into_inner());
    state.on_swapchain_created(swapchain, extent, std::time::Instant::now());
    sync_suboptimal_relay_flags(&state);
}

pub(super) fn record_swapchain_created_for_suboptimal_relay(
    swapchain: u64,
    _old_swapchain: u64,
    width: u32,
    height: u32,
) {
    note_swapchain_for_suboptimal_relay(swapchain, (width, height));
}

pub(super) fn record_swapchain_destroyed_for_suboptimal_relay(swapchain: u64) {
    if swapchain == 0 {
        return;
    }
    let mut state = SUBOPTIMAL_RELAY.lock().unwrap_or_else(|e| e.into_inner());
    state.on_swapchain_destroyed(swapchain);
    sync_suboptimal_relay_flags(&state);
}

pub(super) fn relay_present(info: *const c_void, host_rc: i32) -> i32 {
    if host_rc != VK_SUCCESS
        || info.is_null()
        || !SUBOPTIMAL_PRESENT_ARMED.load(std::sync::atomic::Ordering::Acquire)
    {
        return host_rc;
    }
    let policy = suboptimal_rebuild_policy();
    if policy == SuboptimalRebuildPolicy::Off {
        return host_rc;
    }
    let (rc, relayed) = {
        let mut state = SUBOPTIMAL_RELAY.lock().unwrap_or_else(|e| e.into_inner());
        let out = apply_suboptimal_present_relay(&mut state, info, host_rc, std::time::Instant::now(), policy);
        sync_suboptimal_relay_flags(&state);
        out
    };
    if let Some(r) = relayed {
        let (w, h) = r.extent;
        if r.escalated {
            tracing::info!(
                target: "vulkan",
                "swapchain stayed VK_SUBOPTIMAL_KHR at {w}x{h} after suboptimal present relay; \
                 escalating vkQueuePresentKHR to VK_ERROR_OUT_OF_DATE_KHR so the engine rebuilds \
                 for direct scanout"
            );
        } else {
            tracing::info!(
                target: "vulkan",
                "relaying VK_SUBOPTIMAL_KHR on vkQueuePresentKHR at {w}x{h} so the engine \
                 rebuilds the swapchain for direct scanout"
            );
        }
    }
    rc
}

pub(super) fn record_acquire_for_suboptimal_relay(swapchain: u64, rc: i32) {
    if rc != VK_SUBOPTIMAL_KHR
        && !SUBOPTIMAL_TRACKING_ACTIVE.load(std::sync::atomic::Ordering::Acquire)
    {
        return;
    }
    let policy = suboptimal_rebuild_policy();
    if policy == SuboptimalRebuildPolicy::Off {
        return;
    }
    let capped = {
        let mut state = SUBOPTIMAL_RELAY.lock().unwrap_or_else(|e| e.into_inner());
        let capped = state.on_acquire(swapchain, rc, std::time::Instant::now(), policy);
        sync_suboptimal_relay_flags(&state);
        capped
    };
    if let Some((w, h)) = capped {
        println!(
            "[android] vulkan: swapchain still VK_SUBOPTIMAL_KHR after rebuild at {w}x{h}; \
             capping suboptimal-triggered rebuilds at this extent to avoid a loop"
        );
    }
}

/// Apply [`SuboptimalRelayState::on_present`] to a raw `VkPresentInfoKHR`
/// buffer (updating `pResults[i]` when non-null). Factored out so unit tests
/// can exercise multi-swapchain `VkPresentInfoKHR` + `pResults` handling
/// without touching global static state.
fn apply_suboptimal_present_relay(
    state: &mut SuboptimalRelayState,
    info: *const c_void,
    host_rc: i32,
    now: std::time::Instant,
    policy: SuboptimalRebuildPolicy,
) -> (i32, Option<RelayedPresent>) {
    if host_rc != VK_SUCCESS || info.is_null() || policy == SuboptimalRebuildPolicy::Off {
        return (host_rc, None);
    }
    // SAFETY: `info` is the caller's valid `VkPresentInfoKHR` (just passed to
    // the host `vkQueuePresentKHR`, which returned `VK_SUCCESS`). Unaligned
    // reads guard against any alignment mismatch on the caller's struct.
    let (count, chains, results) = unsafe {
        let present = std::ptr::read_unaligned(info as *const VkPresentInfoKHR);
        (present.swapchain_count as usize, present.p_swapchains, present.p_results)
    };
    if count == 0 || chains.is_null() {
        return (host_rc, None);
    }
    let mut relayed: Option<(usize, RelayedPresent)> = None;
    for i in 0..count {
        // SAFETY: `chains` has `count` elements per `VkPresentInfoKHR`.
        let sc = unsafe { std::ptr::read_unaligned(chains.add(i)) };
        if let Some(r) = state.on_present(sc, now, policy) {
            relayed = Some((i, r));
            break;
        }
    }
    let Some((idx, r)) = relayed else {
        return (host_rc, None);
    };
    if !results.is_null() {
        // SAFETY: per Vulkan spec, non-null `pResults` has `swapchainCount`
        // writable `VkResult` entries.
        unsafe {
            std::ptr::write_unaligned(results.add(idx), r.result);
        }
    }
    (r.result, Some(r))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vk_present_info_khr_layout_matches_vulkan_spec_offsets() {
        assert_eq!(std::mem::offset_of!(VkPresentInfoKHR, swapchain_count), 32);
        assert_eq!(std::mem::offset_of!(VkPresentInfoKHR, p_swapchains), 40);
        assert_eq!(std::mem::offset_of!(VkPresentInfoKHR, p_image_indices), 48);
        assert_eq!(std::mem::offset_of!(VkPresentInfoKHR, p_results), 56);
        assert_eq!(std::mem::size_of::<VkPresentInfoKHR>(), 64);
    }

    #[test]
    fn suboptimal_rebuild_env_defaults_to_suboptimal_only_and_parses_modes() {
        assert_eq!(parse_suboptimal_rebuild_env(None), SuboptimalRebuildPolicy::SuboptimalOnly);
        assert_eq!(parse_suboptimal_rebuild_env(Some("")), SuboptimalRebuildPolicy::SuboptimalOnly);
        assert_eq!(parse_suboptimal_rebuild_env(Some("1")), SuboptimalRebuildPolicy::SuboptimalOnly);
        assert_eq!(parse_suboptimal_rebuild_env(Some("on")), SuboptimalRebuildPolicy::SuboptimalOnly);
        assert_eq!(
            parse_suboptimal_rebuild_env(Some("suboptimal")),
            SuboptimalRebuildPolicy::SuboptimalOnly
        );
        assert_eq!(
            parse_suboptimal_rebuild_env(Some("escalate")),
            SuboptimalRebuildPolicy::EscalateToOutOfDate
        );
        assert_eq!(
            parse_suboptimal_rebuild_env(Some("out-of-date")),
            SuboptimalRebuildPolicy::EscalateToOutOfDate
        );
        assert_eq!(parse_suboptimal_rebuild_env(Some("0")), SuboptimalRebuildPolicy::Off);
        assert_eq!(parse_suboptimal_rebuild_env(Some("off")), SuboptimalRebuildPolicy::Off);
        assert_eq!(parse_suboptimal_rebuild_env(Some("OFF")), SuboptimalRebuildPolicy::Off);
        assert_eq!(parse_suboptimal_rebuild_env(Some("false")), SuboptimalRebuildPolicy::Off);
        assert_eq!(parse_suboptimal_rebuild_env(Some("no")), SuboptimalRebuildPolicy::Off);
        assert_eq!(
            parse_suboptimal_rebuild_env(Some("bogus")),
            SuboptimalRebuildPolicy::SuboptimalOnly
        );
    }

    #[test]
    fn suboptimal_relay_default_mode_waits_for_suboptimal_settle_and_relays_once() {
        let pol = SuboptimalRebuildPolicy::SuboptimalOnly;
        let t0 = std::time::Instant::now();
        let mut s = SuboptimalRelayState::new();
        // swapchain == 0 is a clean no-op.
        s.on_swapchain_created(0, (3456, 2234), t0);
        assert!(!s.tracking_active());

        s.on_swapchain_created(0x101, (3456, 2234), t0);
        assert!(!s.tracking_active());
        assert!(!s.present_relay_armed());

        // Even on an already-aged swapchain (e.g. > 150ms old entering a
        // resize/fullscreen transition), suboptimal must persist for
        // SUBOPTIMAL_RELAY_MIN_AGE from `suboptimal_since` before relaying.
        let t_sub = t0 + std::time::Duration::from_secs(5);
        assert_eq!(s.on_acquire(0x101, VK_SUBOPTIMAL_KHR, t_sub, pol), None);
        assert!(s.tracking_active());
        assert!(s.present_relay_armed());
        assert_eq!(
            s.on_present(0x101, t_sub + std::time::Duration::from_millis(50), pol),
            None
        );

        // Once persistent for >= SUBOPTIMAL_RELAY_MIN_AGE, relay VK_SUBOPTIMAL_KHR once.
        let t_settled = t_sub + SUBOPTIMAL_RELAY_MIN_AGE;
        assert_eq!(
            s.on_present(0x101, t_settled, pol),
            Some(RelayedPresent {
                result: VK_SUBOPTIMAL_KHR,
                extent: (3456, 2234),
                escalated: false,
            })
        );
        // Default mode exhausts after one VK_SUBOPTIMAL_KHR (never fabricates
        // VK_ERROR_OUT_OF_DATE_KHR and never loops even under alternating status).
        for step in 0..10u64 {
            let t = t_settled + std::time::Duration::from_millis(16 * (step + 1));
            let rc = if step % 2 == 0 { VK_SUCCESS } else { VK_SUBOPTIMAL_KHR };
            assert_eq!(s.on_acquire(0x101, rc, t, pol), None);
            assert_eq!(s.on_present(0x101, t, pol), None);
        }
        assert!(!s.present_relay_armed());
        assert!(!s.tracking_active());
    }

    #[test]
    fn suboptimal_relay_opt_in_escalation_requires_consecutive_acquires_and_grace_window() {
        let pol = SuboptimalRebuildPolicy::EscalateToOutOfDate;
        let t0 = std::time::Instant::now();
        let mut s = SuboptimalRelayState::new();
        s.on_swapchain_created(0x151, (3456, 2234), t0);

        assert_eq!(s.on_acquire(0x151, VK_SUBOPTIMAL_KHR, t0, pol), None);
        let t_sent = t0 + SUBOPTIMAL_RELAY_MIN_AGE;
        assert_eq!(
            s.on_present(0x151, t_sent, pol),
            Some(RelayedPresent {
                result: VK_SUBOPTIMAL_KHR,
                extent: (3456, 2234),
                escalated: false,
            })
        );

        // Alternating VK_SUBOPTIMAL_KHR / VK_SUCCESS never re-emits
        // VK_SUBOPTIMAL_KHR and never escalates.
        for step in 0..20u64 {
            let t = t_sent + std::time::Duration::from_millis(50 * (step + 1));
            let rc = if step % 2 == 0 { VK_SUBOPTIMAL_KHR } else { VK_SUCCESS };
            assert_eq!(s.on_acquire(0x151, rc, t, pol), None);
            assert_eq!(s.on_present(0x151, t, pol), None);
        }

        // Consecutive suboptimal acquires before grace window do not escalate yet.
        let t_burst = t_sent + std::time::Duration::from_millis(100);
        for _ in 0..SUBOPTIMAL_ESCALATE_AFTER_ACQUIRES {
            assert_eq!(s.on_acquire(0x151, VK_SUBOPTIMAL_KHR, t_burst, pol), None);
        }
        assert_eq!(s.on_present(0x151, t_burst, pol), None);

        // Once both consecutive count AND SUBOPTIMAL_ESCALATE_MIN_WAIT pass,
        // escalate once to VK_ERROR_OUT_OF_DATE_KHR and then exhaust.
        let t_esc = t_sent + SUBOPTIMAL_ESCALATE_MIN_WAIT;
        assert_eq!(s.on_acquire(0x151, VK_SUBOPTIMAL_KHR, t_esc, pol), None);
        assert_eq!(
            s.on_present(0x151, t_esc, pol),
            Some(RelayedPresent {
                result: VK_ERROR_OUT_OF_DATE_KHR,
                extent: (3456, 2234),
                escalated: true,
            })
        );
        assert_eq!(s.on_acquire(0x151, VK_SUBOPTIMAL_KHR, t_esc, pol), None);
        assert_eq!(s.on_present(0x151, t_esc, pol), None);
        assert!(!s.tracking_active());
    }

    #[test]
    fn suboptimal_relay_caps_same_extent_loops_and_rearms_after_clean_frames_or_resize() {
        let pol = SuboptimalRebuildPolicy::SuboptimalOnly;
        let t0 = std::time::Instant::now();
        let t1 = t0 + SUBOPTIMAL_RELAY_MIN_AGE;
        let mut s = SuboptimalRelayState::new();
        s.on_swapchain_created(0x201, (3456, 2234), t0);

        // Trigger first scanout-tranche rebuild at 3456x2234.
        assert_eq!(s.on_acquire(0x201, VK_SUBOPTIMAL_KHR, t0, pol), None);
        assert!(s.on_present(0x201, t1, pol).is_some());

        // Engine recreates swapchain at the SAME extent (0x202).
        s.on_swapchain_created(0x202, (3456, 2234), t1);
        assert!(s.tracking_active());

        // If 0x202 is STILL immediately suboptimal at the same extent, cap it
        // once so we can never infinite-loop rebuilds.
        assert_eq!(s.on_acquire(0x202, VK_SUBOPTIMAL_KHR, t1, pol), Some((3456, 2234)));
        assert_eq!(s.on_present(0x202, t1 + SUBOPTIMAL_RELAY_MIN_AGE, pol), None);
        // Cap notice fires only once per swapchain while capped.
        assert_eq!(s.on_acquire(0x202, VK_SUBOPTIMAL_KHR, t1, pol), None);

        // If 0x202 subsequently stabilizes with 30 clean acquires, the cap
        // clears AND `Capped` returns to `Idle` so a future suboptimal on 0x202
        // (e.g. overlay dismissed without resize) is honored again.
        let t_clean = t1 + std::time::Duration::from_secs(1);
        for _ in 0..SUBOPTIMAL_CLEAN_ACQUIRES_TO_RESET {
            assert_eq!(s.on_acquire(0x202, VK_SUCCESS, t_clean, pol), None);
        }
        assert!(!s.tracking_active());
        assert_eq!(s.on_acquire(0x202, VK_SUBOPTIMAL_KHR, t_clean, pol), None);
        assert!(s.on_present(0x202, t_clean + SUBOPTIMAL_RELAY_MIN_AGE, pol).is_some());

        // A real resize (extent change) clears the cap immediately.
        let t2 = t_clean + std::time::Duration::from_secs(1);
        s.on_swapchain_created(0x203, (1280, 720), t2);
        assert!(!s.tracking_active());
        assert_eq!(s.on_acquire(0x203, VK_SUBOPTIMAL_KHR, t2, pol), None);
        assert!(s.on_present(0x203, t2 + SUBOPTIMAL_RELAY_MIN_AGE, pol).is_some());
    }

    #[test]
    fn suboptimal_relay_disarms_on_transient_suboptimal_and_ignores_other_codes_and_handles() {
        let pol = SuboptimalRebuildPolicy::SuboptimalOnly;
        let t0 = std::time::Instant::now();
        let t1 = t0 + SUBOPTIMAL_RELAY_MIN_AGE;
        let mut s = SuboptimalRelayState::new();
        s.on_swapchain_created(0x301, (3456, 2234), t0);

        // Other swapchain handles are ignored.
        assert_eq!(s.on_acquire(0x999, VK_SUBOPTIMAL_KHR, t0, pol), None);
        assert!(!s.present_relay_armed());

        // Non-success / non-suboptimal codes (VK_TIMEOUT=2, VK_NOT_READY=1,
        // VK_ERROR_OUT_OF_DATE_KHR) leave stage untouched.
        assert_eq!(s.on_acquire(0x301, VK_SUBOPTIMAL_KHR, t0, pol), None);
        assert!(s.present_relay_armed());
        assert_eq!(s.on_acquire(0x301, 1, t0, pol), None); // VK_NOT_READY
        assert_eq!(s.on_acquire(0x301, 2, t0, pol), None); // VK_TIMEOUT
        assert_eq!(s.on_acquire(0x301, VK_ERROR_OUT_OF_DATE_KHR, t0, pol), None);
        assert!(s.present_relay_armed());

        // Transient suboptimal followed by clean acquire disarms cleanly.
        assert_eq!(s.on_acquire(0x301, VK_SUCCESS, t0, pol), None);
        assert!(!s.present_relay_armed());
        assert_eq!(s.on_present(0x301, t1, pol), None);
    }

    #[test]
    fn apply_suboptimal_present_relay_updates_only_matching_presult_and_preserves_host_errors() {
        let pol = SuboptimalRebuildPolicy::SuboptimalOnly;
        let t0 = std::time::Instant::now();
        let t1 = t0 + SUBOPTIMAL_RELAY_MIN_AGE;
        let mut s = SuboptimalRelayState::new();
        s.on_swapchain_created(0x402, (3456, 2234), t0);
        assert_eq!(s.on_acquire(0x402, VK_SUBOPTIMAL_KHR, t0, pol), None);

        let chains = [0x401u64, 0x402u64];
        let indices = [0u32, 1u32];
        let mut results = [VK_SUCCESS, VK_SUCCESS];
        let info = VkPresentInfoKHR {
            s_type: 1_000_001_001,
            p_next: std::ptr::null(),
            wait_semaphore_count: 0,
            p_wait_semaphores: std::ptr::null(),
            swapchain_count: 2,
            p_swapchains: chains.as_ptr(),
            p_image_indices: indices.as_ptr(),
            p_results: results.as_mut_ptr(),
        };

        // Host error is never overwritten and does not consume the pending relay.
        let (rc_err, relayed_err) = apply_suboptimal_present_relay(
            &mut s,
            &info as *const _ as *const c_void,
            VK_ERROR_OUT_OF_DATE_KHR,
            t1,
            pol,
        );
        assert_eq!(rc_err, VK_ERROR_OUT_OF_DATE_KHR);
        assert_eq!(relayed_err, None);
        assert_eq!(results, [VK_SUCCESS, VK_SUCCESS]);
        assert!(s.present_relay_armed());

        // On host VK_SUCCESS, only index 1 (matching 0x402) is updated.
        let (rc_ok, relayed_ok) = apply_suboptimal_present_relay(
            &mut s,
            &info as *const _ as *const c_void,
            VK_SUCCESS,
            t1,
            pol,
        );
        assert_eq!(rc_ok, VK_SUBOPTIMAL_KHR);
        assert_eq!(
            relayed_ok,
            Some(RelayedPresent {
                result: VK_SUBOPTIMAL_KHR,
                extent: (3456, 2234),
                escalated: false,
            })
        );
        assert_eq!(results, [VK_SUCCESS, VK_SUBOPTIMAL_KHR]);
    }

}
