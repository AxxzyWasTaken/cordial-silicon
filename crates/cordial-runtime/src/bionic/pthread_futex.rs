//! Inline futex-backed `pthread_mutex_t` (40 B) and `pthread_cond_t` (48 B).
//!
//! On aarch64, glibc's `pthread_mutex_t` is 48 bytes against bionic's 40, so
//! glibc's implementation cannot operate on caller-allocated bionic storage.
//! Heap-wrapping every mutex behind an indirection added atomic state checks
//! and pointer chasing on every lock/unlock; storing the lock state inline
//! directly inside bionic's 40-byte mutex and 48-byte condvar eliminates the
//! heap allocation and reduces uncontended normal lock/unlock to a single CAS.
//!
//! Compiled and unit-tested on all Linux architectures, and wired into
//! `bionic::pthread` on aarch64 where bionic's mutex size differs from glibc's.

use crate::ffi_util::overlay_ref;
use std::cell::Cell;
use std::ffi::{c_int, c_void};
use std::sync::atomic::{AtomicI32, AtomicU32, Ordering};

/// Bionic mutex type encoding in bits 15..14 of the state word, matching
/// `PTHREAD_MUTEX_INITIALIZER` (0), `PTHREAD_RECURSIVE_MUTEX_INITIALIZER_NP`
/// (`1 << 14`), and `PTHREAD_ERRORCHECK_MUTEX_INITIALIZER_NP` (`2 << 14`).
const TYPE_MASK: u32 = 0xC000;
const TYPE_NORMAL: u32 = 0x0000;
const TYPE_RECURSIVE: u32 = 0x4000;
const TYPE_ERRORCHECK: u32 = 0x8000;
const TYPE_INVALID: u32 = 0xC000;

/// Three-state Drepper futex lock bits in bits 1..0 of the state word.
const LOCK_MASK: u32 = 0x0003;
const UNLOCKED: u32 = 0;
const LOCKED_UNCONTENDED: u32 = 1;
const LOCKED_CONTENDED: u32 = 2;

const FUTEX_WAIT_PRIVATE: c_int = libc::FUTEX_WAIT | libc::FUTEX_PRIVATE_FLAG;
const FUTEX_WAKE_PRIVATE: c_int = libc::FUTEX_WAKE | libc::FUTEX_PRIVATE_FLAG;
const FUTEX_WAIT_BITSET_PRIVATE: c_int = libc::FUTEX_WAIT_BITSET | libc::FUTEX_PRIVATE_FLAG;
const FUTEX_BITSET_MATCH_ANY: u32 = 0xffff_ffff;

/// Inline 40-byte overlay for bionic's `pthread_mutex_t` (`int32_t __private[10]`,
/// 4-byte aligned on LP64).
#[repr(C)]
pub(crate) struct InlineMutex {
    pub(crate) state: AtomicU32,
    owner: AtomicU32,
    recursion: AtomicU32,
    _reserved: [u32; 7],
}

/// Inline 48-byte overlay for bionic's `pthread_cond_t` (`int32_t __private[12]`,
/// 4-byte aligned on LP64). All-zero storage (`PTHREAD_COND_INITIALIZER`) is
/// immediately ready with `clock_id == CLOCK_REALTIME` (0).
#[repr(C)]
pub(crate) struct InlineCond {
    seq: AtomicU32,
    clock_id: AtomicI32,
    waiters: AtomicU32,
    wakers: AtomicU32,
    _reserved: [u32; 8],
}

static NEXT_THREAD_TOKEN: AtomicU32 = AtomicU32::new(1);

thread_local! {
    /// Zero-destructor ELF TLS token uniquely identifying the calling thread
    /// for recursive and error-checking mutex ownership. Never touched by
    /// normal mutexes.
    static THREAD_TOKEN: Cell<u32> = const { Cell::new(0) };
}

#[inline]
fn current_thread_token() -> u32 {
    THREAD_TOKEN.with(|cell| {
        let tok = cell.get();
        if tok != 0 {
            return tok;
        }
        alloc_thread_token(cell)
    })
}

#[cold]
#[inline(never)]
fn alloc_thread_token(cell: &Cell<u32>) -> u32 {
    loop {
        let next = NEXT_THREAD_TOKEN.fetch_add(1, Ordering::Relaxed);
        if next != 0 {
            cell.set(next);
            return next;
        }
    }
}

#[inline(always)]
fn is_valid_state(raw: u32) -> bool {
    (raw & !(TYPE_MASK | LOCK_MASK)) == 0
        && (raw & TYPE_MASK) != TYPE_INVALID
        && (raw & LOCK_MASK) != 3
}

/// Run a Linux futex wait without clobbering the caller's thread-local `errno`.
/// Returns `0` on wake, or the positive Linux error number (e.g. `EAGAIN`,
/// `EINTR`, `ETIMEDOUT`) on failure.
fn futex_wait_private(word: &AtomicU32, expected: u32) -> c_int {
    // SAFETY: `__errno_location` is valid for this thread; `word.as_ptr()` is
    // a 4-byte-aligned live `u32` for the duration of the syscall.
    unsafe {
        let errno_ptr = libc::__errno_location();
        let saved = *errno_ptr;
        let rc = libc::syscall(
            libc::SYS_futex,
            word.as_ptr(),
            FUTEX_WAIT_PRIVATE,
            expected,
            std::ptr::null::<libc::timespec>(),
            std::ptr::null::<u32>(),
            0u32,
        );
        let err = if rc == 0 { 0 } else { *errno_ptr };
        *errno_ptr = saved;
        err
    }
}

/// Absolute-deadline futex wait on `CLOCK_REALTIME` or `CLOCK_MONOTONIC`,
/// preserving the caller's thread-local `errno`.
fn futex_wait_bitset_private(
    word: &AtomicU32,
    expected: u32,
    abstime: &libc::timespec,
    clock_id: c_int,
) -> c_int {
    let op = if clock_id == libc::CLOCK_REALTIME {
        FUTEX_WAIT_BITSET_PRIVATE | libc::FUTEX_CLOCK_REALTIME
    } else {
        FUTEX_WAIT_BITSET_PRIVATE
    };
    // SAFETY: `__errno_location` is valid for this thread; `word.as_ptr()` and
    // `abstime` point to live objects for the duration of the syscall.
    unsafe {
        let errno_ptr = libc::__errno_location();
        let saved = *errno_ptr;
        let rc = libc::syscall(
            libc::SYS_futex,
            word.as_ptr(),
            op,
            expected,
            abstime as *const libc::timespec,
            std::ptr::null::<u32>(),
            FUTEX_BITSET_MATCH_ANY,
        );
        let err = if rc == 0 { 0 } else { *errno_ptr };
        *errno_ptr = saved;
        err
    }
}

/// Wake up to `count` waiters on `word`, preserving caller `errno`.
fn futex_wake_private(word: &AtomicU32, count: c_int) {
    // SAFETY: `__errno_location` is valid for this thread; `word.as_ptr()` is
    // a 4-byte-aligned live `u32`.
    unsafe {
        let errno_ptr = libc::__errno_location();
        let saved = *errno_ptr;
        let _ = libc::syscall(
            libc::SYS_futex,
            word.as_ptr(),
            FUTEX_WAKE_PRIVATE,
            count,
            std::ptr::null::<libc::timespec>(),
            std::ptr::null::<u32>(),
            0u32,
        );
        *errno_ptr = saved;
    }
}

#[cold]
#[inline(never)]
fn report_mutex_failure(op: &str, ptr: *mut c_void, m: Option<&InlineMutex>, rc: c_int) {
    // SAFETY: `__errno_location` is valid for this thread; `pthread_*` calls
    // must never modify caller `errno` even if stderr writes fail.
    let saved_errno = unsafe { *libc::__errno_location() };
    let words = m.map_or_else(
        || String::from("null"),
        |m| {
            let mut w = [0u32; 10];
            w[0] = m.state.load(Ordering::Relaxed);
            w[1] = m.owner.load(Ordering::Relaxed);
            w[2] = m.recursion.load(Ordering::Relaxed);
            w[3..].copy_from_slice(&m._reserved);
            w.iter()
                .map(|x| format!("{x:#010x}"))
                .collect::<Vec<_>>()
                .join(" ")
        },
    );
    eprintln!("[pthread] {op}({ptr:p}) -> {rc}; bionic words: {words}");
    // SAFETY: as above.
    unsafe { *libc::__errno_location() = saved_errno };
}

// ------------------------------------------------------------------- mutexes

unsafe extern "C" {
    // POSIX / glibc exposes these attribute getters even where the `libc`
    // crate only wraps the corresponding setters.
    fn pthread_mutexattr_gettype(
        attr: *const libc::pthread_mutexattr_t,
        kind: *mut c_int,
    ) -> c_int;
    fn pthread_mutexattr_getpshared(
        attr: *const libc::pthread_mutexattr_t,
        pshared: *mut c_int,
    ) -> c_int;
    fn pthread_mutexattr_getrobust(
        attr: *const libc::pthread_mutexattr_t,
        robust: *mut c_int,
    ) -> c_int;
    fn pthread_mutexattr_getprotocol(
        attr: *const libc::pthread_mutexattr_t,
        protocol: *mut c_int,
    ) -> c_int;
    fn pthread_condattr_getpshared(
        attr: *const libc::pthread_condattr_t,
        pshared: *mut c_int,
    ) -> c_int;
}

pub(crate) extern "C" fn mutex_init(mutex: *mut c_void, attr: *const c_void) -> c_int {
    // SAFETY: bionic's contract is a pointer to a 40-byte, 4-byte-aligned `pthread_mutex_t`.
    let Some(m) = (unsafe { overlay_ref::<InlineMutex>(mutex) }) else {
        return libc::EINVAL;
    };
    let type_bits = if attr.is_null() {
        TYPE_NORMAL
    } else {
        let mut kind: c_int = 0;
        let mut pshared: c_int = libc::PTHREAD_PROCESS_PRIVATE;
        let mut robust: c_int = libc::PTHREAD_MUTEX_STALLED;
        let mut protocol: c_int = libc::PTHREAD_PRIO_NONE;
        let a = attr as *const libc::pthread_mutexattr_t;
        // SAFETY: `pthread_mutexattr_*` is left unintercepted (host glibc), so
        // `attr` is a valid glibc `pthread_mutexattr_t`.
        let rc = unsafe {
            let r = pthread_mutexattr_gettype(a, &mut kind);
            if r != 0 {
                r
            } else {
                let r = pthread_mutexattr_getpshared(a, &mut pshared);
                if r != 0 {
                    r
                } else {
                    let r = pthread_mutexattr_getrobust(a, &mut robust);
                    if r != 0 {
                        r
                    } else {
                        pthread_mutexattr_getprotocol(a, &mut protocol)
                    }
                }
            }
        };
        if rc != 0 {
            return rc;
        }
        if pshared != libc::PTHREAD_PROCESS_PRIVATE
            || robust != libc::PTHREAD_MUTEX_STALLED
            || protocol != libc::PTHREAD_PRIO_NONE
        {
            return libc::ENOTSUP;
        }
        match kind {
            libc::PTHREAD_MUTEX_NORMAL | libc::PTHREAD_MUTEX_ADAPTIVE_NP => TYPE_NORMAL,
            libc::PTHREAD_MUTEX_RECURSIVE => TYPE_RECURSIVE,
            libc::PTHREAD_MUTEX_ERRORCHECK => TYPE_ERRORCHECK,
            _ => return libc::EINVAL,
        }
    };
    m.owner.store(0, Ordering::Relaxed);
    m.recursion.store(0, Ordering::Relaxed);
    m.state.store(type_bits, Ordering::Release);
    0
}

pub(crate) extern "C" fn mutex_destroy(mutex: *mut c_void) -> c_int {
    // SAFETY: as `mutex_init`.
    let Some(m) = (unsafe { overlay_ref::<InlineMutex>(mutex) }) else {
        return libc::EINVAL;
    };
    let cur = m.state.load(Ordering::Acquire);
    if !is_valid_state(cur) {
        return libc::EINVAL;
    }
    if (cur & LOCK_MASK) != UNLOCKED {
        return libc::EBUSY;
    }
    m.owner.store(0, Ordering::Relaxed);
    m.recursion.store(0, Ordering::Relaxed);
    m.state.store(0, Ordering::Release);
    0
}

#[inline(always)]
pub(crate) fn lock_on(m: &InlineMutex) -> c_int {
    if m.state
        .compare_exchange(
            UNLOCKED,
            LOCKED_UNCONTENDED,
            Ordering::Acquire,
            Ordering::Relaxed,
        )
        .is_ok()
    {
        return 0;
    }
    lock_slow(m, None)
}

pub(crate) extern "C" fn mutex_lock(mutex: *mut c_void) -> c_int {
    // SAFETY: bionic's contract is a pointer to a 40-byte `pthread_mutex_t`.
    let Some(m) = (unsafe { overlay_ref::<InlineMutex>(mutex) }) else {
        report_mutex_failure("pthread_mutex_lock", mutex, None, libc::EINVAL);
        return libc::EINVAL;
    };
    let rc = lock_on(m);
    if rc == libc::EINVAL {
        report_mutex_failure("pthread_mutex_lock", mutex, Some(m), rc);
    }
    rc
}

#[inline(always)]
pub(crate) fn trylock_on(m: &InlineMutex) -> c_int {
    if m.state
        .compare_exchange(
            UNLOCKED,
            LOCKED_UNCONTENDED,
            Ordering::Acquire,
            Ordering::Relaxed,
        )
        .is_ok()
    {
        return 0;
    }
    trylock_slow(m)
}

pub(crate) extern "C" fn mutex_trylock(mutex: *mut c_void) -> c_int {
    // SAFETY: as `mutex_lock`.
    let Some(m) = (unsafe { overlay_ref::<InlineMutex>(mutex) }) else {
        report_mutex_failure("pthread_mutex_trylock", mutex, None, libc::EINVAL);
        return libc::EINVAL;
    };
    let rc = trylock_on(m);
    if rc == libc::EINVAL {
        report_mutex_failure("pthread_mutex_trylock", mutex, Some(m), rc);
    }
    rc
}

#[inline(always)]
pub(crate) fn unlock_on(m: &InlineMutex) -> c_int {
    if m.state
        .compare_exchange(
            LOCKED_UNCONTENDED,
            UNLOCKED,
            Ordering::Release,
            Ordering::Relaxed,
        )
        .is_ok()
    {
        return 0;
    }
    unlock_slow(m)
}

pub(crate) extern "C" fn mutex_unlock(mutex: *mut c_void) -> c_int {
    // SAFETY: as `mutex_lock`.
    let Some(m) = (unsafe { overlay_ref::<InlineMutex>(mutex) }) else {
        report_mutex_failure("pthread_mutex_unlock", mutex, None, libc::EINVAL);
        return libc::EINVAL;
    };
    let rc = unlock_on(m);
    if rc == libc::EINVAL {
        report_mutex_failure("pthread_mutex_unlock", mutex, Some(m), rc);
    }
    rc
}

pub(crate) extern "C" fn mutex_timedlock(mutex: *mut c_void, abstime: *const c_void) -> c_int {
    // SAFETY: as `mutex_lock`.
    let Some(m) = (unsafe { overlay_ref::<InlineMutex>(mutex) }) else {
        return libc::EINVAL;
    };
    if m.state
        .compare_exchange(
            UNLOCKED,
            LOCKED_UNCONTENDED,
            Ordering::Acquire,
            Ordering::Relaxed,
        )
        .is_ok()
    {
        return 0;
    }
    if abstime.is_null() {
        return libc::EINVAL;
    }
    // SAFETY: `struct timespec` is ABI-identical between bionic and glibc;
    // `abstime` was checked non-null immediately above.
    let ts = unsafe { *(abstime as *const libc::timespec) };
    lock_slow(m, Some(ts))
}

#[cold]
#[inline(never)]
fn trylock_slow(m: &InlineMutex) -> c_int {
    let cur = m.state.load(Ordering::Relaxed);
    if !is_valid_state(cur) {
        return libc::EINVAL;
    }
    let type_bits = cur & TYPE_MASK;
    if type_bits == TYPE_NORMAL {
        return libc::EBUSY;
    }
    let me = current_thread_token();
    if type_bits == TYPE_RECURSIVE
        && (cur & LOCK_MASK) != UNLOCKED
        && m.owner.load(Ordering::Relaxed) == me
    {
        let rec = m.recursion.load(Ordering::Relaxed);
        if rec == u32::MAX {
            return libc::EAGAIN;
        }
        m.recursion.store(rec + 1, Ordering::Relaxed);
        return 0;
    }
    if m.state
        .compare_exchange(
            type_bits | UNLOCKED,
            type_bits | LOCKED_UNCONTENDED,
            Ordering::Acquire,
            Ordering::Relaxed,
        )
        .is_ok()
    {
        m.owner.store(me, Ordering::Relaxed);
        m.recursion.store(0, Ordering::Relaxed);
        return 0;
    }
    libc::EBUSY
}

#[cold]
#[inline(never)]
fn lock_slow(m: &InlineMutex, abstime: Option<libc::timespec>) -> c_int {
    let cur = m.state.load(Ordering::Relaxed);
    if !is_valid_state(cur) {
        return libc::EINVAL;
    }
    let type_bits = cur & TYPE_MASK;
    let needs_owner = type_bits != TYPE_NORMAL;
    let me = if needs_owner {
        current_thread_token()
    } else {
        0
    };

    if needs_owner && (cur & LOCK_MASK) != UNLOCKED && m.owner.load(Ordering::Relaxed) == me {
        if type_bits == TYPE_RECURSIVE {
            let rec = m.recursion.load(Ordering::Relaxed);
            if rec == u32::MAX {
                return libc::EAGAIN;
            }
            m.recursion.store(rec + 1, Ordering::Relaxed);
            return 0;
        }
        return libc::EDEADLK;
    }

    let unlocked = type_bits | UNLOCKED;
    let locked_uncontended = type_bits | LOCKED_UNCONTENDED;
    let locked_contended = type_bits | LOCKED_CONTENDED;

    // One uncontended attempt for non-normal mutexes (or if normal just unlocked).
    if m.state
        .compare_exchange(
            unlocked,
            locked_uncontended,
            Ordering::Acquire,
            Ordering::Relaxed,
        )
        .is_ok()
    {
        if needs_owner {
            m.owner.store(me, Ordering::Relaxed);
            m.recursion.store(0, Ordering::Relaxed);
        }
        return 0;
    }

    // Validate deadline once before blocking (POSIX allows immediate acquire
    // above without failing on an expired or invalid abstime).
    if let Some(ts) = abstime {
        if ts.tv_nsec < 0 || ts.tv_nsec >= 1_000_000_000 {
            return libc::EINVAL;
        }
        if ts.tv_sec < 0 {
            return libc::ETIMEDOUT;
        }
    }

    // Contended Drepper loop: once any thread contends, every acquire here
    // installs `LOCKED_CONTENDED` so other sleeping waiters are never stranded.
    loop {
        let s = m.state.load(Ordering::Relaxed);
        if !is_valid_state(s) || (s & TYPE_MASK) != type_bits {
            return libc::EINVAL;
        }
        if s == unlocked {
            if m.state
                .compare_exchange(
                    unlocked,
                    locked_contended,
                    Ordering::Acquire,
                    Ordering::Relaxed,
                )
                .is_ok()
            {
                if needs_owner {
                    m.owner.store(me, Ordering::Relaxed);
                    m.recursion.store(0, Ordering::Relaxed);
                }
                return 0;
            }
            continue;
        }
        if s == locked_uncontended
            && m.state
                .compare_exchange(
                    locked_uncontended,
                    locked_contended,
                    Ordering::Relaxed,
                    Ordering::Relaxed,
                )
                .is_err()
        {
            continue;
        }

        let err = match abstime {
            None => futex_wait_private(&m.state, locked_contended),
            Some(ref ts) => {
                futex_wait_bitset_private(&m.state, locked_contended, ts, libc::CLOCK_REALTIME)
            }
        };
        if err == libc::ETIMEDOUT {
            return libc::ETIMEDOUT;
        }
        if err != 0 && err != libc::EAGAIN && err != libc::EINTR {
            return err;
        }
    }
}

#[cold]
#[inline(never)]
fn unlock_slow(m: &InlineMutex) -> c_int {
    let cur = m.state.load(Ordering::Relaxed);
    if !is_valid_state(cur) {
        return libc::EINVAL;
    }
    let type_bits = cur & TYPE_MASK;
    if (cur & LOCK_MASK) == UNLOCKED {
        return libc::EPERM;
    }
    if type_bits != TYPE_NORMAL {
        let me = current_thread_token();
        if m.owner.load(Ordering::Relaxed) != me {
            return libc::EPERM;
        }
        if type_bits == TYPE_RECURSIVE {
            let rec = m.recursion.load(Ordering::Relaxed);
            if rec > 0 {
                m.recursion.store(rec - 1, Ordering::Relaxed);
                return 0;
            }
        }
        m.owner.store(0, Ordering::Relaxed);
    }
    let prev = m.state.swap(type_bits | UNLOCKED, Ordering::Release);
    if (prev & LOCK_MASK) == LOCKED_CONTENDED {
        futex_wake_private(&m.state, 1);
    }
    0
}

/// Release `m` completely for `pthread_cond_wait`, returning the saved
/// recursion depth (0 for normal/errorcheck or non-nested recursive locks).
fn unlock_for_cond_wait(m: &InlineMutex) -> Result<u32, c_int> {
    let cur = m.state.load(Ordering::Relaxed);
    if !is_valid_state(cur) {
        return Err(libc::EINVAL);
    }
    let type_bits = cur & TYPE_MASK;
    if (cur & LOCK_MASK) == UNLOCKED {
        return Err(libc::EPERM);
    }
    let saved_recursion = if type_bits != TYPE_NORMAL {
        let me = current_thread_token();
        if m.owner.load(Ordering::Relaxed) != me {
            return Err(libc::EPERM);
        }
        let rec = m.recursion.load(Ordering::Relaxed);
        m.recursion.store(0, Ordering::Relaxed);
        m.owner.store(0, Ordering::Relaxed);
        rec
    } else {
        0
    };
    let prev = m.state.swap(type_bits | UNLOCKED, Ordering::Release);
    if (prev & LOCK_MASK) == LOCKED_CONTENDED {
        futex_wake_private(&m.state, 1);
    }
    Ok(saved_recursion)
}

fn relock_after_cond_wait(m: &InlineMutex, saved_recursion: u32) -> c_int {
    let rc = lock_on(m);
    if rc == 0 && saved_recursion != 0 {
        m.recursion.store(saved_recursion, Ordering::Relaxed);
    }
    rc
}

// ------------------------------------------------------------ condition vars

pub(crate) unsafe extern "C" fn cond_init(cond: *mut c_void, attr: *const c_void) -> c_int {
    // SAFETY: bionic's contract is a pointer to a 48-byte, 4-byte-aligned `pthread_cond_t`.
    let Some(c) = (unsafe { overlay_ref::<InlineCond>(cond) }) else {
        return libc::EINVAL;
    };
    let clock = if attr.is_null() {
        libc::CLOCK_REALTIME
    } else {
        let mut clk: c_int = libc::CLOCK_REALTIME;
        let mut pshared: c_int = libc::PTHREAD_PROCESS_PRIVATE;
        let a = attr as *const libc::pthread_condattr_t;
        // SAFETY: `pthread_condattr_*` is ABI-identical and resolved from host glibc.
        let rc = unsafe {
            let r = libc::pthread_condattr_getclock(a, &mut clk);
            if r != 0 { r } else { pthread_condattr_getpshared(a, &mut pshared) }
        };
        if rc != 0 {
            return rc;
        }
        if pshared != libc::PTHREAD_PROCESS_PRIVATE {
            return libc::ENOTSUP;
        }
        if clk != libc::CLOCK_REALTIME && clk != libc::CLOCK_MONOTONIC {
            return libc::EINVAL;
        }
        clk
    };
    c.seq.store(0, Ordering::Relaxed);
    c.waiters.store(0, Ordering::Relaxed);
    c.wakers.store(0, Ordering::Relaxed);
    c.clock_id.store(clock, Ordering::Release);
    0
}

pub(crate) extern "C" fn cond_destroy(cond: *mut c_void) -> c_int {
    // SAFETY: as `cond_init`.
    let Some(c) = (unsafe { overlay_ref::<InlineCond>(cond) }) else {
        return libc::EINVAL;
    };
    if c.waiters.load(Ordering::Acquire) != 0 {
        return libc::EBUSY;
    }
    // Drain any in-flight `cond_signal`/`cond_broadcast` waker that observed
    // `waiters != 0` before the last waiter decremented `waiters`, so its
    // `futex_wake_private` finishes before the caller can free `cond`.
    while c.wakers.load(Ordering::Acquire) != 0 {
        std::hint::spin_loop();
    }
    c.seq.store(0, Ordering::Relaxed);
    c.clock_id.store(0, Ordering::Relaxed);
    c.waiters.store(0, Ordering::Release);
    0
}

pub(crate) extern "C" fn cond_signal(cond: *mut c_void) -> c_int {
    // SAFETY: as `cond_init`.
    let Some(c) = (unsafe { overlay_ref::<InlineCond>(cond) }) else {
        return libc::EINVAL;
    };
    if c.waiters.load(Ordering::SeqCst) == 0 {
        return 0;
    }
    c.wakers.fetch_add(1, Ordering::Acquire);
    c.seq.fetch_add(1, Ordering::SeqCst);
    futex_wake_private(&c.seq, 1);
    c.wakers.fetch_sub(1, Ordering::Release);
    0
}

pub(crate) extern "C" fn cond_broadcast(cond: *mut c_void) -> c_int {
    // SAFETY: as `cond_init`.
    let Some(c) = (unsafe { overlay_ref::<InlineCond>(cond) }) else {
        return libc::EINVAL;
    };
    if c.waiters.load(Ordering::SeqCst) == 0 {
        return 0;
    }
    c.wakers.fetch_add(1, Ordering::Acquire);
    c.seq.fetch_add(1, Ordering::SeqCst);
    futex_wake_private(&c.seq, c_int::MAX);
    c.wakers.fetch_sub(1, Ordering::Release);
    0
}

fn cond_wait_impl(c: &InlineCond, m: &InlineMutex, abstime: Option<libc::timespec>) -> c_int {
    if let Some(ts) = abstime {
        if ts.tv_nsec < 0 || ts.tv_nsec >= 1_000_000_000 {
            return libc::EINVAL;
        }
    }
    let clock = c.clock_id.load(Ordering::Acquire);
    if clock != libc::CLOCK_REALTIME && clock != libc::CLOCK_MONOTONIC {
        return libc::EINVAL;
    }

    // Register as a waiter and snapshot `seq` BEFORE unlocking `m`. Any signal
    // issued after `unlock(m)` is guaranteed to observe `waiters >= 1`,
    // increment `seq`, and wake us (or cause `FUTEX_WAIT` to return `EAGAIN`).
    c.waiters.fetch_add(1, Ordering::SeqCst);
    let seq = c.seq.load(Ordering::SeqCst);

    let saved_recursion = match unlock_for_cond_wait(m) {
        Ok(rec) => rec,
        Err(rc) => {
            c.waiters.fetch_sub(1, Ordering::SeqCst);
            return rc;
        }
    };

    let wait_rc;
    if let Some(ts) = abstime {
        if ts.tv_sec < 0 {
            wait_rc = libc::ETIMEDOUT;
        } else {
            loop {
                let err = futex_wait_bitset_private(&c.seq, seq, &ts, clock);
                if err == 0 || err == libc::EAGAIN {
                    wait_rc = 0;
                    break;
                }
                if err == libc::ETIMEDOUT {
                    wait_rc = libc::ETIMEDOUT;
                    break;
                }
                if err == libc::EINTR {
                    if c.seq.load(Ordering::Acquire) != seq {
                        wait_rc = 0;
                        break;
                    }
                    continue;
                }
                wait_rc = err;
                break;
            }
        }
    } else {
        loop {
            let err = futex_wait_private(&c.seq, seq);
            if err == 0 || err == libc::EAGAIN {
                wait_rc = 0;
                break;
            }
            if err == libc::EINTR {
                if c.seq.load(Ordering::Acquire) != seq {
                    wait_rc = 0;
                    break;
                }
                continue;
            }
            wait_rc = err;
            break;
        }
    }

    c.waiters.fetch_sub(1, Ordering::SeqCst);
    let relock_rc = relock_after_cond_wait(m, saved_recursion);
    if wait_rc != 0 {
        wait_rc
    } else {
        relock_rc
    }
}

pub(crate) unsafe extern "C" fn cond_wait(cond: *mut c_void, mutex: *mut c_void) -> c_int {
    // SAFETY: bionic's contract is 48-byte `pthread_cond_t` and 40-byte `pthread_mutex_t`.
    let (Some(c), Some(m)) = (
        unsafe { overlay_ref::<InlineCond>(cond) },
        unsafe { overlay_ref::<InlineMutex>(mutex) },
    ) else {
        return libc::EINVAL;
    };
    cond_wait_impl(c, m, None)
}

pub(crate) unsafe extern "C" fn cond_timedwait(
    cond: *mut c_void,
    mutex: *mut c_void,
    abstime: *const c_void,
) -> c_int {
    // SAFETY: as `cond_wait`; `abstime` is checked non-null before reading `timespec`.
    let (Some(c), Some(m)) = (
        unsafe { overlay_ref::<InlineCond>(cond) },
        unsafe { overlay_ref::<InlineMutex>(mutex) },
    ) else {
        return libc::EINVAL;
    };
    if abstime.is_null() {
        return libc::EINVAL;
    }
    // SAFETY: `struct timespec` is ABI-identical between bionic and glibc.
    let ts = unsafe { *(abstime as *const libc::timespec) };
    cond_wait_impl(c, m, Some(ts))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{mpsc, Arc, Barrier};
    use std::time::Duration;

    fn now_timespec(clock: c_int) -> libc::timespec {
        let mut ts = libc::timespec { tv_sec: 0, tv_nsec: 0 };
        // SAFETY: `ts` is a valid out-parameter.
        assert_eq!(unsafe { libc::clock_gettime(clock, &mut ts) }, 0);
        ts
    }

    fn add_ms(mut ts: libc::timespec, ms: i64) -> libc::timespec {
        let total_ns = ts.tv_nsec as i128 + (ms as i128) * 1_000_000;
        ts.tv_sec += (total_ns / 1_000_000_000) as i64;
        ts.tv_nsec = (total_ns % 1_000_000_000) as i64;
        ts
    }

    #[test]
    fn inline_layouts_match_bionic_size_and_alignment() {
        assert_eq!(std::mem::size_of::<InlineMutex>(), 40);
        assert_eq!(std::mem::align_of::<InlineMutex>(), 4);
        assert_eq!(std::mem::size_of::<InlineCond>(), 48);
        assert_eq!(std::mem::align_of::<InlineCond>(), 4);
    }

    #[test]
    fn static_normal_recursive_and_errorcheck_mutexes_work() {
        // Normal (all zero)
        let mut normal = [0u32; 10];
        let m = normal.as_mut_ptr() as *mut c_void;
        assert_eq!(mutex_lock(m), 0);
        assert_eq!(mutex_trylock(m), libc::EBUSY);
        assert_eq!(mutex_destroy(m), libc::EBUSY);
        assert_eq!(mutex_unlock(m), 0);
        assert_eq!(mutex_destroy(m), 0);

        // Recursive (1 << 14)
        let mut rec = [0u32; 10];
        rec[0] = TYPE_RECURSIVE;
        let m = rec.as_mut_ptr() as *mut c_void;
        assert_eq!(mutex_lock(m), 0);
        assert_eq!(mutex_lock(m), 0);
        assert_eq!(mutex_trylock(m), 0);
        assert_eq!(mutex_unlock(m), 0);
        assert_eq!(mutex_unlock(m), 0);
        assert_eq!(mutex_unlock(m), 0);
        assert_eq!(mutex_unlock(m), libc::EPERM);
        assert_eq!(mutex_destroy(m), 0);

        // ErrorCheck (2 << 14)
        let mut err = [0u32; 10];
        err[0] = TYPE_ERRORCHECK;
        let m = err.as_mut_ptr() as *mut c_void;
        assert_eq!(mutex_unlock(m), libc::EPERM);
        assert_eq!(mutex_lock(m), 0);
        assert_eq!(mutex_lock(m), libc::EDEADLK);
        assert_eq!(mutex_trylock(m), libc::EBUSY);
        assert_eq!(mutex_unlock(m), 0);
        assert_eq!(mutex_destroy(m), 0);
    }

    #[test]
    fn explicit_mutex_init_honors_glibc_mutexattr_types() {
        for (glibc_kind, expect_relock) in [
            (libc::PTHREAD_MUTEX_NORMAL, None),
            (libc::PTHREAD_MUTEX_RECURSIVE, Some(0)),
            (libc::PTHREAD_MUTEX_ERRORCHECK, Some(libc::EDEADLK)),
        ] {
            // SAFETY: `pthread_mutexattr_t` is plain C POD initialized below.
            let mut attr: libc::pthread_mutexattr_t = unsafe { std::mem::zeroed() };
            let mut storage = [0u32; 10];
            let m = storage.as_mut_ptr() as *mut c_void;
            // SAFETY: `attr` is valid glibc storage; `m` is 40-byte storage.
            unsafe {
                assert_eq!(libc::pthread_mutexattr_init(&mut attr), 0);
                assert_eq!(libc::pthread_mutexattr_settype(&mut attr, glibc_kind), 0);
                assert_eq!(mutex_init(m, &attr as *const _ as *const c_void), 0);
                assert_eq!(libc::pthread_mutexattr_destroy(&mut attr), 0);
            }
            assert_eq!(mutex_lock(m), 0);
            if let Some(expected) = expect_relock {
                assert_eq!(mutex_lock(m), expected);
                if expected == 0 {
                    assert_eq!(mutex_unlock(m), 0);
                }
            }
            assert_eq!(mutex_unlock(m), 0);
            assert_eq!(mutex_destroy(m), 0);
        }

        // Unsupported process-shared attributes must return ENOTSUP rather than
        // silently degrading to FUTEX_PRIVATE_FLAG.
        let mut mattr: libc::pthread_mutexattr_t =
            // SAFETY: POD C struct initialized by `pthread_mutexattr_init`.
            unsafe { std::mem::zeroed() };
        let mut mstorage = [0u32; 10];
        // SAFETY: valid glibc mutexattr and 40-byte mutex storage.
        unsafe {
            assert_eq!(libc::pthread_mutexattr_init(&mut mattr), 0);
            assert_eq!(
                libc::pthread_mutexattr_setpshared(&mut mattr, libc::PTHREAD_PROCESS_SHARED),
                0
            );
            assert_eq!(
                mutex_init(
                    mstorage.as_mut_ptr() as *mut c_void,
                    &mattr as *const _ as *const c_void
                ),
                libc::ENOTSUP
            );
            assert_eq!(libc::pthread_mutexattr_destroy(&mut mattr), 0);
        }

        let mut cattr: libc::pthread_condattr_t =
            // SAFETY: POD C struct initialized by `pthread_condattr_init`.
            unsafe { std::mem::zeroed() };
        let mut cstorage = [0u32; 12];
        // SAFETY: valid glibc condattr and 48-byte cond storage.
        unsafe {
            assert_eq!(libc::pthread_condattr_init(&mut cattr), 0);
            assert_eq!(
                libc::pthread_condattr_setpshared(&mut cattr, libc::PTHREAD_PROCESS_SHARED),
                0
            );
            assert_eq!(
                cond_init(
                    cstorage.as_mut_ptr() as *mut c_void,
                    &cattr as *const _ as *const c_void
                ),
                libc::ENOTSUP
            );
            assert_eq!(libc::pthread_condattr_destroy(&mut cattr), 0);
        }
    }

    #[test]
    fn null_and_corrupt_states_are_refused_without_scribbling() {
        let null = std::ptr::null_mut::<c_void>();
        assert_eq!(mutex_init(null, std::ptr::null()), libc::EINVAL);
        assert_eq!(mutex_destroy(null), libc::EINVAL);
        assert_eq!(mutex_lock(null), libc::EINVAL);
        assert_eq!(mutex_trylock(null), libc::EINVAL);
        assert_eq!(mutex_unlock(null), libc::EINVAL);
        assert_eq!(mutex_timedlock(null, std::ptr::null()), libc::EINVAL);

        let mut corrupt = [0u32; 10];
        corrupt[0] = 0x1234;
        let m = corrupt.as_mut_ptr() as *mut c_void;
        assert_eq!(mutex_lock(m), libc::EINVAL);
        assert_eq!(mutex_trylock(m), libc::EINVAL);
        assert_eq!(mutex_unlock(m), libc::EINVAL);
        assert_eq!(corrupt[0], 0x1234, "corrupt state must not be overwritten");

        // Explicit init is the documented recovery path.
        assert_eq!(mutex_init(m, std::ptr::null()), 0);
        assert_eq!(mutex_lock(m), 0);
        assert_eq!(mutex_unlock(m), 0);
        assert_eq!(mutex_destroy(m), 0);
    }

    #[test]
    fn mutex_contention_is_strictly_exclusive_and_preserves_errno() {
        const THREADS: usize = 8;
        const ITERS: usize = 4000;

        #[repr(C)]
        struct Shared {
            mutex: [u32; 10],
            counter: AtomicU32,
        }
        let shared = Arc::new(Shared {
            mutex: [0u32; 10],
            counter: AtomicU32::new(0),
        });
        let barrier = Arc::new(Barrier::new(THREADS));

        let handles: Vec<_> = (0..THREADS)
            .map(|i| {
                let s = shared.clone();
                let b = barrier.clone();
                std::thread::spawn(move || {
                    b.wait();
                    let sentinel = libc::ENOENT + (i as c_int);
                    // SAFETY: `__errno_location` is valid for this thread; set
                    // after `b.wait()` because `std::sync::Barrier` uses a
                    // stdlib futex call that can itself set `errno` (`EAGAIN`).
                    unsafe { *libc::__errno_location() = sentinel };
                    let m = s.mutex.as_ptr() as *mut c_void;
                    for _ in 0..ITERS {
                        assert_eq!(mutex_lock(m), 0);
                        let v = s.counter.load(Ordering::Relaxed);
                        s.counter.store(v + 1, Ordering::Relaxed);
                        assert_eq!(mutex_unlock(m), 0);
                    }
                    // SAFETY: `__errno_location` is valid for this thread.
                    let after_errno = unsafe { *libc::__errno_location() };
                    assert_eq!(
                        after_errno,
                        sentinel,
                        "contended futex lock/unlock must not clobber errno"
                    );
                })
            })
            .collect();
        for h in handles {
            h.join().unwrap();
        }
        assert_eq!(shared.counter.load(Ordering::SeqCst), (THREADS * ITERS) as u32);
        assert_eq!(mutex_destroy(shared.mutex.as_ptr() as *mut c_void), 0);
    }

    #[test]
    fn mutex_timedlock_handles_timeouts_invalid_timespec_and_handover() {
        let shared = Arc::new([const { AtomicU32::new(0) }; 10]);
        let m = shared.as_ptr() as *mut c_void;
        assert_eq!(mutex_lock(m), 0);

        // From another thread: past deadline and bad tv_nsec.
        let s2 = shared.clone();
        std::thread::spawn(move || {
            let m2 = s2.as_ptr() as *mut c_void;
            let past = libc::timespec { tv_sec: 0, tv_nsec: 0 };
            assert_eq!(
                mutex_timedlock(m2, &past as *const _ as *const c_void),
                libc::ETIMEDOUT
            );
            let neg = libc::timespec { tv_sec: -5, tv_nsec: 0 };
            assert_eq!(
                mutex_timedlock(m2, &neg as *const _ as *const c_void),
                libc::ETIMEDOUT
            );
            let bad = libc::timespec { tv_sec: 1, tv_nsec: 1_000_000_000 };
            assert_eq!(
                mutex_timedlock(m2, &bad as *const _ as *const c_void),
                libc::EINVAL
            );
        })
        .join()
        .unwrap();

        // Handover before deadline succeeds.
        let s3 = shared.clone();
        let waiter = std::thread::spawn(move || {
            let m3 = s3.as_ptr() as *mut c_void;
            let deadline = add_ms(now_timespec(libc::CLOCK_REALTIME), 2000);
            assert_eq!(
                mutex_timedlock(m3, &deadline as *const _ as *const c_void),
                0
            );
            assert_eq!(mutex_unlock(m3), 0);
        });
        std::thread::sleep(Duration::from_millis(20));
        assert_eq!(mutex_unlock(m), 0);
        waiter.join().unwrap();
        assert_eq!(mutex_destroy(m), 0);
    }

    #[test]
    fn cond_timedwait_supports_realtime_and_monotonic_clocks() {
        for clock in [libc::CLOCK_REALTIME, libc::CLOCK_MONOTONIC] {
            let mut cond_storage = [0u32; 12];
            let mut mutex_storage = [0u32; 10];
            let c = cond_storage.as_mut_ptr() as *mut c_void;
            let m = mutex_storage.as_mut_ptr() as *mut c_void;

            // SAFETY: `pthread_condattr_t` is plain C POD initialized below.
            let mut attr: libc::pthread_condattr_t = unsafe { std::mem::zeroed() };
            // SAFETY: valid glibc condattr and 48-byte cond storage.
            unsafe {
                assert_eq!(libc::pthread_condattr_init(&mut attr), 0);
                assert_eq!(libc::pthread_condattr_setclock(&mut attr, clock), 0);
                assert_eq!(cond_init(c, &attr as *const _ as *const c_void), 0);
                assert_eq!(libc::pthread_condattr_destroy(&mut attr), 0);
            }

            assert_eq!(mutex_lock(m), 0);
            let deadline = add_ms(now_timespec(clock), 15);
            // SAFETY: live cond, locked mutex, valid timespec.
            let rc = unsafe { cond_timedwait(c, m, &deadline as *const _ as *const c_void) };
            assert_eq!(rc, libc::ETIMEDOUT, "clock={clock}");

            let bad = libc::timespec { tv_sec: 1, tv_nsec: -1 };
            // SAFETY: live cond, locked mutex, invalid timespec rejected before sleep.
            let bad_rc = unsafe { cond_timedwait(c, m, &bad as *const _ as *const c_void) };
            assert_eq!(bad_rc, libc::EINVAL);
            assert_eq!(mutex_unlock(m), 0);
            assert_eq!(cond_destroy(c), 0);
            assert_eq!(mutex_destroy(m), 0);
        }
    }

    #[test]
    fn cond_wait_preserves_recursive_mutex_depth_and_broadcast_wakes_all() {
        #[repr(C)]
        struct State {
            cond: [u32; 12],
            mutex: [u32; 10],
            entered: AtomicU32,
            go: AtomicU32,
            woke: AtomicU32,
        }
        let st = Arc::new(State {
            cond: [0u32; 12],
            mutex: {
                let mut m = [0u32; 10];
                m[0] = TYPE_RECURSIVE;
                m
            },
            entered: AtomicU32::new(0),
            go: AtomicU32::new(0),
            woke: AtomicU32::new(0),
        });

        const WAITERS: usize = 4;
        let mut threads = Vec::new();
        for _ in 0..WAITERS {
            let s = st.clone();
            threads.push(std::thread::spawn(move || {
                let c = s.cond.as_ptr() as *mut c_void;
                let m = s.mutex.as_ptr() as *mut c_void;
                // Lock recursively 3 deep before waiting.
                assert_eq!(mutex_lock(m), 0);
                assert_eq!(mutex_lock(m), 0);
                assert_eq!(mutex_lock(m), 0);
                s.entered.fetch_add(1, Ordering::Release);
                while s.go.load(Ordering::Acquire) == 0 {
                    // SAFETY: live cond and recursively-locked mutex.
                    assert_eq!(unsafe { cond_wait(c, m) }, 0);
                }
                s.woke.fetch_add(1, Ordering::Relaxed);
                // Must still hold all 3 recursive lock levels after waking.
                assert_eq!(mutex_unlock(m), 0);
                assert_eq!(mutex_unlock(m), 0);
                assert_eq!(mutex_unlock(m), 0);
                assert_eq!(mutex_unlock(m), libc::EPERM);
            }));
        }

        // Wait until all 4 threads have locked `m`, incremented `entered`, and
        // released `m` inside `cond_wait` (acquiring `m` below proves the last
        // waiter has already entered `cond_wait` and unlocked `m`).
        while st.entered.load(Ordering::Acquire) < WAITERS as u32 {
            std::thread::yield_now();
        }
        let c = st.cond.as_ptr() as *mut c_void;
        let m = st.mutex.as_ptr() as *mut c_void;
        assert_eq!(mutex_lock(m), 0);
        st.go.store(1, Ordering::Release);
        assert_eq!(cond_broadcast(c), 0);
        assert_eq!(mutex_unlock(m), 0);

        for t in threads {
            t.join().unwrap();
        }
        assert_eq!(st.woke.load(Ordering::SeqCst), WAITERS as u32);
        assert_eq!(cond_destroy(c), 0);
        assert_eq!(mutex_destroy(m), 0);
    }

    #[test]
    fn first_use_signal_outside_lock_never_loses_a_wakeup() {
        #[repr(C)]
        struct Fresh {
            cond: [u32; 12],
            mutex: [u32; 10],
            flag: AtomicU32,
        }

        const WORKERS: usize = 4;
        const ROUNDS: usize = 2000;
        let (tx, rx) = mpsc::channel::<usize>();
        for w in 0..WORKERS {
            let tx = tx.clone();
            std::thread::spawn(move || {
                for round in 0..ROUNDS {
                    let fresh = Arc::new(Fresh {
                        cond: [0u32; 12],
                        mutex: [0u32; 10],
                        flag: AtomicU32::new(0),
                    });
                    let f2 = fresh.clone();
                    let waiter = std::thread::spawn(move || {
                        let m = f2.mutex.as_ptr() as *mut c_void;
                        let c = f2.cond.as_ptr() as *mut c_void;
                        assert_eq!(mutex_lock(m), 0);
                        while f2.flag.load(Ordering::Acquire) == 0 {
                            // SAFETY: live inline cond and mutex.
                            assert_eq!(unsafe { cond_wait(c, m) }, 0);
                        }
                        assert_eq!(mutex_unlock(m), 0);
                    });
                    for _ in 0..(round % 7) * 32 {
                        std::hint::spin_loop();
                    }
                    let m = fresh.mutex.as_ptr() as *mut c_void;
                    let c = fresh.cond.as_ptr() as *mut c_void;
                    assert_eq!(mutex_lock(m), 0);
                    fresh.flag.store(1, Ordering::Release);
                    assert_eq!(mutex_unlock(m), 0);
                    if round % 2 == 0 {
                        assert_eq!(cond_signal(c), 0);
                    } else {
                        assert_eq!(cond_broadcast(c), 0);
                    }
                    waiter.join().unwrap();
                    assert_eq!(cond_destroy(c), 0);
                    assert_eq!(mutex_destroy(m), 0);
                }
                tx.send(w).unwrap();
            });
        }
        drop(tx);
        for _ in 0..WORKERS {
            rx.recv_timeout(Duration::from_secs(60))
                .expect("a worker hung: lost wakeup in InlineCond");
        }
    }
}
