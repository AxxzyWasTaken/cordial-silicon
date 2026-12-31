//! Memory-mapping, transparent-hugepage, and clock shims at the bionic boundary.
//!
//! Three targeted overrides live here:
//!
//! * `prctl`: suppresses `PR_SET_THP_DISABLE` with a non-zero disable flag so
//!   mimalloc's startup probe cannot disable Transparent Huge Pages for the
//!   entire process (including glibc and Vulkan allocations). Escape hatch:
//!   `CORDIAL_ALLOW_THP_DISABLE=1`.
//! * `mmap` / `mmap64`: advises `MADV_HUGEPAGE` on large (`>= 32 MiB`)
//!   anonymous private `PROT_READ | PROT_WRITE` (non-exec, non-fixed) arenas so
//!   mimalloc's over-allocated-and-trimmed arenas get hugepage backing even
//!   though mimalloc's aligned allocator passes `allow_large = 0`. Escape
//!   hatch: `CORDIAL_THP_ARENAS=0`.
//! * `clock_gettime`: resolves the Linux vDSO entry point once at startup and
//!   dispatches common clocks (`0..=7`) directly without glibc's wrapper
//!   indirection, falling back to `libc::clock_gettime` on any non-zero result
//!   or extended clock id so `errno` behaviour stays identical.

use std::ffi::{c_int, c_ulong, c_void, CStr};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::OnceLock;

/// Linux `PR_SET_THP_DISABLE` (identical on x86-64 and aarch64).
const PR_SET_THP_DISABLE: c_int = 41;

/// Anonymous RW arena size bounds that receive `MADV_HUGEPAGE`.
///
/// Chosen from `/proc/<pid>/smaps` of a live Roblox session: mimalloc's dense
/// arenas (32 MiB–1 GiB) and dense 61–63 MiB RW buffers carry ~90% of anonymous
/// RSS, while smaller sparse bitmaps (4 MiB), `PROT_NONE` guard cages, and
/// multi-GiB sparse VA reservations are excluded by size and `prot`.
///
/// Note that `MAP_NORESERVE` is intentionally permitted: mimalloc's Linux
/// `unix_mmap` always passes `MAP_NORESERVE` whenever kernel overcommit is
/// enabled, whereas sparse VA reservations use `PROT_NONE` (excluded below).
const THP_MIN_BYTES: usize = 32 * 1024 * 1024;
const THP_MAX_BYTES: usize = 1024 * 1024 * 1024;

/// Whether `clk_id` is handled directly in the Linux vDSO without a syscall.
///
/// Excludes `CLOCK_PROCESS_CPUTIME_ID` (2) and `CLOCK_THREAD_CPUTIME_ID` (3),
/// which fall back to syscalls inside the vDSO anyway.
#[inline(always)]
fn is_vdso_fast_clock(clk_id: c_int) -> bool {
    matches!(
        clk_id,
        libc::CLOCK_REALTIME
            | libc::CLOCK_MONOTONIC
            | libc::CLOCK_MONOTONIC_RAW
            | libc::CLOCK_REALTIME_COARSE
            | libc::CLOCK_MONOTONIC_COARSE
            | libc::CLOCK_BOOTTIME
    )
}

type ClockGettimeFn = unsafe extern "C" fn(c_int, *mut libc::timespec) -> c_int;

static VDSO_CLOCK_GETTIME_FN: AtomicUsize = AtomicUsize::new(0);

#[cfg(target_arch = "aarch64")]
const VDSO_CLOCK_GETTIME_SYMBOL: Option<&CStr> = Some(c"__kernel_clock_gettime");
#[cfg(target_arch = "x86_64")]
const VDSO_CLOCK_GETTIME_SYMBOL: Option<&CStr> = Some(c"__vdso_clock_gettime");
#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
const VDSO_CLOCK_GETTIME_SYMBOL: Option<&CStr> = None;

fn env_is_truthy(name: &str) -> bool {
    std::env::var(name).ok().is_some_and(|v| {
        matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "yes" | "on"
        )
    })
}

fn env_is_falsy(name: &str) -> bool {
    std::env::var(name).ok().is_some_and(|v| {
        matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "no" | "off"
        )
    })
}

fn allow_thp_disable() -> bool {
    static ALLOW: OnceLock<bool> = OnceLock::new();
    *ALLOW.get_or_init(|| env_is_truthy("CORDIAL_ALLOW_THP_DISABLE"))
}

fn thp_arenas_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| !env_is_falsy("CORDIAL_THP_ARENAS"))
}

/// Whether a `prctl` call should be suppressed as a process-wide THP disable.
///
/// Linux's `kernel/sys.c` rejects `PR_SET_THP_DISABLE` with `-EINVAL` if any
/// of `a3..=a5` is non-zero; forwarding those preserves kernel error reporting.
fn should_suppress_prctl(
    option: c_int,
    a2: c_ulong,
    a3: c_ulong,
    a4: c_ulong,
    a5: c_ulong,
    allow_disable: bool,
) -> bool {
    !allow_disable && option == PR_SET_THP_DISABLE && a2 != 0 && a3 == 0 && a4 == 0 && a5 == 0
}

/// Whether an `mmap` mapping qualifies for `madvise(MADV_HUGEPAGE)`.
fn should_advise_hugepage(length: usize, prot: c_int, flags: c_int, fd: c_int) -> bool {
    if !(THP_MIN_BYTES..=THP_MAX_BYTES).contains(&length) || fd != -1 {
        return false;
    }
    let required_flags = libc::MAP_PRIVATE | libc::MAP_ANONYMOUS;
    if (flags & required_flags) != required_flags {
        return false;
    }
    let forbidden_flags = libc::MAP_FIXED | libc::MAP_FIXED_NOREPLACE | libc::MAP_HUGETLB;
    if (flags & forbidden_flags) != 0 {
        return false;
    }
    let required_prot = libc::PROT_READ | libc::PROT_WRITE;
    if (prot & required_prot) != required_prot {
        return false;
    }
    (prot & libc::PROT_EXEC) == 0
}

/// `prctl` shim that blocks `PR_SET_THP_DISABLE` unless opted out, and hooks
/// `PR_SET_NAME` for dynamic P-core thread affinity on hybrid CPUs.
pub(crate) extern "C" fn bionic_prctl(
    option: c_int,
    a2: c_ulong,
    a3: c_ulong,
    a4: c_ulong,
    a5: c_ulong,
) -> c_int {
    if should_suppress_prctl(option, a2, a3, a4, a5, allow_thp_disable()) {
        return 0;
    }
    // SAFETY: Linux `prctl(2)` takes up to four `unsigned long` arguments after
    // `option` and forwards them straight to the kernel syscall; callers using
    // fewer arguments leave unused register values that the kernel ignores for
    // those opcodes.
    let rc = unsafe { libc::prctl(option, a2, a3, a4, a5) };
    if rc == 0 && option == libc::PR_SET_NAME {
        super::affinity::on_prctl_set_name(a2 as usize);
    }
    rc
}

/// `mmap` / `mmap64` shim that advises `MADV_HUGEPAGE` on large anonymous RW
/// arenas while preserving `errno`.
pub(crate) extern "C" fn bionic_mmap(
    addr: *mut c_void,
    length: usize,
    prot: c_int,
    flags: c_int,
    fd: c_int,
    offset: libc::off_t,
) -> *mut c_void {
    // SAFETY: forwards the caller's exact `mmap(2)` arguments to glibc.
    let ptr = unsafe { libc::mmap(addr, length, prot, flags, fd, offset) };
    if ptr != libc::MAP_FAILED
        && thp_arenas_enabled()
        && should_advise_hugepage(length, prot, flags, fd)
    {
        // SAFETY: `__errno_location` returns this thread's errno slot; `ptr`
        // and `length` describe a live mapping just returned by `mmap`.
        // Best-effort advice must not clobber `errno` on kernels without THP.
        unsafe {
            let errno_ptr = libc::__errno_location();
            let saved = *errno_ptr;
            let _ = libc::madvise(ptr, length, libc::MADV_HUGEPAGE);
            *errno_ptr = saved;
        }
    }
    ptr
}

fn resolve_vdso_clock_gettime() -> Option<usize> {
    let symbol = VDSO_CLOCK_GETTIME_SYMBOL?;
    let cached = VDSO_CLOCK_GETTIME_FN.load(Ordering::Acquire);
    if cached != 0 {
        return Some(cached);
    }
    // SAFETY: `RTLD_LAZY | RTLD_NOLOAD` queries an already-mapped vDSO without
    // loading anything from disk, and `dlsym` looks up a NUL-terminated symbol
    // on that handle. `linux-vdso.so.1` stays mapped for the process lifetime.
    let addr = unsafe {
        let handle = libc::dlopen(c"linux-vdso.so.1".as_ptr(), libc::RTLD_LAZY | libc::RTLD_NOLOAD);
        if handle.is_null() {
            return None;
        }
        let sym = libc::dlsym(handle, symbol.as_ptr());
        let _ = libc::dlclose(handle);
        sym as usize
    };
    if addr != 0 {
        VDSO_CLOCK_GETTIME_FN.store(addr, Ordering::Release);
        Some(addr)
    } else {
        None
    }
}

#[cold]
#[inline(never)]
fn clock_gettime_slow(clk_id: c_int, tp: *mut libc::timespec) -> c_int {
    // SAFETY: forwards to glibc's `clock_gettime`, which handles extended
    // clocks, kernel fallback, and `errno` on error.
    unsafe { libc::clock_gettime(clk_id, tp) }
}

/// Fast `clock_gettime` dispatching directly to the Linux vDSO for vDSO-backed
/// clocks, falling back to glibc on any error or syscall-only clock id.
pub(crate) extern "C" fn bionic_clock_gettime(clk_id: c_int, tp: *mut libc::timespec) -> c_int {
    let f = VDSO_CLOCK_GETTIME_FN.load(Ordering::Acquire);
    if f != 0 && is_vdso_fast_clock(clk_id) && !tp.is_null() {
        // SAFETY: `f` was resolved from `linux-vdso.so.1`'s clock_gettime
        // entry point with signature `int (clockid_t, struct timespec *)`.
        let vdso: ClockGettimeFn = unsafe { std::mem::transmute(f) };
        // SAFETY: `tp` is non-null; if it is invalid or the clock is not
        // supported in vDSO, a non-zero return falls through to glibc below.
        let rc = unsafe { vdso(clk_id, tp) };
        if rc == 0 {
            return 0;
        }
    }
    clock_gettime_slow(clk_id, tp)
}

/// Memory, THP, and vDSO clock overrides registered into the bionic symbol table.
pub fn overrides() -> Vec<(&'static str, *mut c_void)> {
    let mut v = vec![
        ("prctl", bionic_prctl as *const () as *mut c_void),
        ("mmap", bionic_mmap as *const () as *mut c_void),
        ("mmap64", bionic_mmap as *const () as *mut c_void),
    ];
    if resolve_vdso_clock_gettime().is_some() {
        v.push((
            "clock_gettime",
            bionic_clock_gettime as *const () as *mut c_void,
        ));
    }
    v
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prctl_suppression_matches_only_valid_thp_disable_calls() {
        assert!(should_suppress_prctl(PR_SET_THP_DISABLE, 1, 0, 0, 0, false));
        assert!(should_suppress_prctl(PR_SET_THP_DISABLE, 2, 0, 0, 0, false));
        // Opt-out allows the call through.
        assert!(!should_suppress_prctl(PR_SET_THP_DISABLE, 1, 0, 0, 0, true));
        // Re-enabling THP (`a2 == 0`) is never suppressed.
        assert!(!should_suppress_prctl(PR_SET_THP_DISABLE, 0, 0, 0, 0, false));
        // Non-zero trailing args must reach the kernel so it returns EINVAL.
        assert!(!should_suppress_prctl(PR_SET_THP_DISABLE, 1, 1, 0, 0, false));
        assert!(!should_suppress_prctl(PR_SET_THP_DISABLE, 1, 0, 1, 0, false));
        assert!(!should_suppress_prctl(PR_SET_THP_DISABLE, 1, 0, 0, 1, false));
        // Other prctl opcodes pass straight through.
        assert!(!should_suppress_prctl(libc::PR_GET_THP_DISABLE, 0, 0, 0, 0, false));
        assert!(!should_suppress_prctl(libc::PR_GET_NAME, 1, 0, 0, 0, false));
    }

    #[test]
    fn hugepage_advice_selects_only_large_anon_private_rw_arenas() {
        let rw = libc::PROT_READ | libc::PROT_WRITE;
        let anon = libc::MAP_PRIVATE | libc::MAP_ANONYMOUS;

        assert!(should_advise_hugepage(THP_MIN_BYTES, rw, anon, -1));
        assert!(should_advise_hugepage(THP_MAX_BYTES, rw, anon | libc::MAP_NORESERVE, -1));
        assert!(should_advise_hugepage(256 * 1024 * 1024, rw, anon, -1));

        // Below 32 MiB or above 1 GiB upper bound.
        assert!(!should_advise_hugepage(THP_MIN_BYTES - 4096, rw, anon, -1));
        assert!(!should_advise_hugepage(4 * 1024 * 1024, rw, anon, -1));
        assert!(!should_advise_hugepage(THP_MAX_BYTES + 4096, rw, anon, -1));
        // PROT_NONE guard cages and read-only / executable mappings are excluded.
        assert!(!should_advise_hugepage(THP_MIN_BYTES, libc::PROT_NONE, anon, -1));
        assert!(!should_advise_hugepage(THP_MIN_BYTES, libc::PROT_READ, anon, -1));
        assert!(!should_advise_hugepage(
            THP_MIN_BYTES,
            rw | libc::PROT_EXEC,
            anon,
            -1
        ));
        // File-backed, shared, fixed, or explicit hugetlb mappings are excluded.
        assert!(!should_advise_hugepage(THP_MIN_BYTES, rw, anon, 3));
        assert!(!should_advise_hugepage(
            THP_MIN_BYTES,
            rw,
            libc::MAP_SHARED | libc::MAP_ANONYMOUS,
            -1
        ));
        assert!(!should_advise_hugepage(
            THP_MIN_BYTES,
            rw,
            anon | libc::MAP_FIXED,
            -1
        ));
        assert!(!should_advise_hugepage(
            THP_MIN_BYTES,
            rw,
            anon | libc::MAP_FIXED_NOREPLACE,
            -1
        ));
        assert!(!should_advise_hugepage(
            THP_MIN_BYTES,
            rw,
            anon | libc::MAP_HUGETLB,
            -1
        ));
    }

    #[test]
    fn live_bionic_prctl_suppresses_thp_disable_and_forwards_other_ops() {
        // SAFETY: `PR_GET_THP_DISABLE` takes zero extra arguments; `PR_GET_NAME`
        // writes up to 16 bytes into `name`.
        unsafe {
            let before = libc::prctl(libc::PR_GET_THP_DISABLE, 0, 0, 0, 0);
            assert_eq!(bionic_prctl(PR_SET_THP_DISABLE, 1, 0, 0, 0), 0);
            let after = libc::prctl(libc::PR_GET_THP_DISABLE, 0, 0, 0, 0);
            assert_eq!(after, before, "PR_SET_THP_DISABLE must not flip kernel THP disable bit");

            // Invalid trailing argument still reaches the kernel and returns EINVAL.
            let rc = bionic_prctl(PR_SET_THP_DISABLE, 1, 1, 0, 0);
            assert_eq!(rc, -1);
            assert_eq!(*libc::__errno_location(), libc::EINVAL);

            // PR_GET_NAME passthrough succeeds.
            let mut name = [0u8; 16];
            assert_eq!(
                bionic_prctl(libc::PR_GET_NAME, name.as_mut_ptr() as c_ulong, 0, 0, 0),
                0
            );
            assert_ne!(name[0], 0);
        }
    }

    #[test]
    fn live_bionic_mmap_advises_hugepage_and_preserves_errno() {
        let len = THP_MIN_BYTES;
        let sentinel_errno = libc::EAGAIN;
        // SAFETY: `__errno_location` is valid for this thread; `bionic_mmap`
        // returns either `MAP_FAILED` or a live mapping of `len` bytes.
        let ptr = unsafe {
            *libc::__errno_location() = sentinel_errno;
            let p = bionic_mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            );
            assert_ne!(p, libc::MAP_FAILED);
            assert_eq!(
                *libc::__errno_location(),
                sentinel_errno,
                "best-effort MADV_HUGEPAGE must preserve caller errno"
            );
            p
        };

        // Check /proc/self/smaps for the VMA's `hg` flag when supported by the kernel.
        // Match by address range rather than exact start address, because the kernel
        // may merge adjacent anonymous VMAs that already carry `MADV_HUGEPAGE`.
        if let Ok(smaps) = std::fs::read_to_string("/proc/self/smaps") {
            let addr = ptr as usize;
            let mut in_vma = false;
            let mut saw_vma = false;
            let mut saw_hg = false;
            for line in smaps.lines() {
                if let Some((range, _)) = line.split_once(' ') {
                    if let Some((s, e)) = range.split_once('-') {
                        if let (Ok(start), Ok(end)) =
                            (usize::from_str_radix(s, 16), usize::from_str_radix(e, 16))
                        {
                            in_vma = addr >= start && addr < end;
                            if in_vma {
                                saw_vma = true;
                            }
                            continue;
                        }
                    }
                }
                if in_vma && line.starts_with("VmFlags:") {
                    saw_hg = line.split_whitespace().any(|tok| tok == "hg");
                    break;
                }
            }
            if saw_vma && std::path::Path::new("/sys/kernel/mm/transparent_hugepage/enabled").exists()
            {
                assert!(saw_hg, "expected VmFlags to include `hg` for {addr:#x}");
            }
        }

        // SAFETY: `ptr` was returned by `bionic_mmap` with length `len`.
        unsafe {
            assert_eq!(libc::munmap(ptr, len), 0);
        }
    }

    #[test]
    fn live_bionic_clock_gettime_matches_vdso_and_preserves_errno_on_invalid_clock() {
        let resolved = resolve_vdso_clock_gettime();
        if VDSO_CLOCK_GETTIME_SYMBOL.is_some() {
            assert!(resolved.is_some(), "expected linux-vdso.so.1 clock_gettime symbol");
        }

        for clk in [
            libc::CLOCK_REALTIME,
            libc::CLOCK_MONOTONIC,
            libc::CLOCK_MONOTONIC_RAW,
            libc::CLOCK_REALTIME_COARSE,
            libc::CLOCK_MONOTONIC_COARSE,
            libc::CLOCK_BOOTTIME,
        ] {
            let mut ts = libc::timespec { tv_sec: -1, tv_nsec: -1 };
            assert_eq!(bionic_clock_gettime(clk, &mut ts), 0, "clock {clk}");
            assert!(ts.tv_sec >= 0, "clock {clk}: tv_sec={}", ts.tv_sec);
            assert!((0..1_000_000_000).contains(&ts.tv_nsec), "clock {clk}: tv_nsec={}", ts.tv_nsec);
        }

        // Invalid clock id must return -1 and set errno = EINVAL via slow path.
        let mut ts = libc::timespec { tv_sec: 0, tv_nsec: 0 };
        // SAFETY: `__errno_location` is valid for this thread.
        unsafe {
            *libc::__errno_location() = 0;
            assert_eq!(bionic_clock_gettime(-1, &mut ts), -1);
            assert_eq!(*libc::__errno_location(), libc::EINVAL);
        }
    }
}
