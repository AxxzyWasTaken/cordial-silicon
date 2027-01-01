//! Queue submit dispatch hooks for Apple Silicon P-core render-thread affinity
//! with isolated per-device / ETC2-emulation / TBDR dispatch slots.

use std::ffi::c_void;

use super::VK_ERROR_INITIALIZATION_FAILED;

/// Route a resolved `vkQueueSubmit` / `vkQueueSubmit2` entry point into
/// isolated direct vs `vulkan_etc` wrapper slots so neither instance lookups
/// nor non-emulating device lookups can overwrite an emulating device's ETC2
/// decode wrapper, multi-device lookups with distinct host pointers never
/// overwrite an earlier device's dispatch target, and a null host pointer
/// always returns null without advertising an unsupported command.
fn resolve_submit_dispatch(
    host_ptr: *mut c_void,
    hook_fn: impl FnOnce(*mut c_void) -> Option<*mut c_void>,
    direct_slot: &std::sync::atomic::AtomicUsize,
    etc_slot: &std::sync::atomic::AtomicUsize,
    direct_trampoline: *mut c_void,
    etc_trampoline: *mut c_void,
) -> *mut c_void {
    if host_ptr.is_null() {
        return std::ptr::null_mut();
    }
    let (target, slot, trampoline) = match hook_fn(host_ptr) {
        Some(wrapper) if !wrapper.is_null() => (wrapper, etc_slot, etc_trampoline),
        _ => (host_ptr, direct_slot, direct_trampoline),
    };
    let target_addr = target as usize;
    match slot.compare_exchange(
        0,
        target_addr,
        std::sync::atomic::Ordering::Release,
        std::sync::atomic::Ordering::Acquire,
    ) {
        Ok(_) => trampoline,
        Err(existing) if existing == target_addr => trampoline,
        // A second distinct ICD/device pointer arrived after another device
        // already claimed this slot. Return `target` directly so the first
        // device never dispatches to the second device's entry point.
        Err(_) => target,
    }
}

/// Separate dispatch targets for instance vs device and direct vs `vulkan_etc`
/// `vkQueueSubmit` / `vkQueueSubmit2` lookups so an emulating device's wrapper
/// can never be overwritten by a subsequent instance or non-emulating lookup.
static HOST_INSTANCE_QUEUE_SUBMIT_DIRECT: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);
static HOST_INSTANCE_QUEUE_SUBMIT_ETC: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);
static HOST_DEVICE_QUEUE_SUBMIT_DIRECT: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);
static HOST_DEVICE_QUEUE_SUBMIT_ETC: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

static HOST_INSTANCE_QUEUE_SUBMIT2_DIRECT: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);
static HOST_INSTANCE_QUEUE_SUBMIT2_ETC: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);
static HOST_DEVICE_QUEUE_SUBMIT2_DIRECT: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);
static HOST_DEVICE_QUEUE_SUBMIT2_ETC: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

#[inline]
fn dispatch_queue_submit(
    slot: &std::sync::atomic::AtomicUsize,
    role: &'static str,
    queue: *mut c_void,
    submit_count: u32,
    submits: *const c_void,
    fence: u64,
) -> i32 {
    crate::bionic::affinity::pin_current_render_thread_once(role);
    let f = slot.load(std::sync::atomic::Ordering::Acquire);
    if f == 0 {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    type Fn_ = extern "C" fn(*mut c_void, u32, *const c_void, u64) -> i32;
    // SAFETY: resolved from the host loader (or `vulkan_etc`) for `vkQueueSubmit`
    // or `vkQueueSubmit2` / `vkQueueSubmit2KHR`, all sharing `(VkQueue, u32, *const _, VkFence) -> VkResult`.
    let f: Fn_ = unsafe { std::mem::transmute(f) };
    f(queue, submit_count, submits, fence)
}

extern "C" fn vk_instance_queue_submit_direct(
    queue: *mut c_void,
    submit_count: u32,
    submits: *const c_void,
    fence: u64,
) -> i32 {
    dispatch_queue_submit(&HOST_INSTANCE_QUEUE_SUBMIT_DIRECT, "vkQueueSubmit", queue, submit_count, submits, fence)
}

extern "C" fn vk_instance_queue_submit_etc(
    queue: *mut c_void,
    submit_count: u32,
    submits: *const c_void,
    fence: u64,
) -> i32 {
    dispatch_queue_submit(&HOST_INSTANCE_QUEUE_SUBMIT_ETC, "vkQueueSubmit", queue, submit_count, submits, fence)
}

extern "C" fn vk_device_queue_submit_direct(
    queue: *mut c_void,
    submit_count: u32,
    submits: *const c_void,
    fence: u64,
) -> i32 {
    dispatch_queue_submit(&HOST_DEVICE_QUEUE_SUBMIT_DIRECT, "vkQueueSubmit", queue, submit_count, submits, fence)
}

extern "C" fn vk_device_queue_submit_etc(
    queue: *mut c_void,
    submit_count: u32,
    submits: *const c_void,
    fence: u64,
) -> i32 {
    dispatch_queue_submit(&HOST_DEVICE_QUEUE_SUBMIT_ETC, "vkQueueSubmit", queue, submit_count, submits, fence)
}

extern "C" fn vk_instance_queue_submit2_direct(
    queue: *mut c_void,
    submit_count: u32,
    submits: *const c_void,
    fence: u64,
) -> i32 {
    dispatch_queue_submit(&HOST_INSTANCE_QUEUE_SUBMIT2_DIRECT, "vkQueueSubmit2", queue, submit_count, submits, fence)
}

extern "C" fn vk_instance_queue_submit2_etc(
    queue: *mut c_void,
    submit_count: u32,
    submits: *const c_void,
    fence: u64,
) -> i32 {
    dispatch_queue_submit(&HOST_INSTANCE_QUEUE_SUBMIT2_ETC, "vkQueueSubmit2", queue, submit_count, submits, fence)
}

extern "C" fn vk_device_queue_submit2_direct(
    queue: *mut c_void,
    submit_count: u32,
    submits: *const c_void,
    fence: u64,
) -> i32 {
    dispatch_queue_submit(&HOST_DEVICE_QUEUE_SUBMIT2_DIRECT, "vkQueueSubmit2", queue, submit_count, submits, fence)
}

extern "C" fn vk_device_queue_submit2_etc(
    queue: *mut c_void,
    submit_count: u32,
    submits: *const c_void,
    fence: u64,
) -> i32 {
    dispatch_queue_submit(&HOST_DEVICE_QUEUE_SUBMIT2_ETC, "vkQueueSubmit2", queue, submit_count, submits, fence)
}


/// Hook `vkQueueSubmit` / `vkQueueSubmit2` / `vkQueueSubmit2KHR`, preserving
/// ETC2-emulation and TBDR wrapper chains plus isolated direct/emulated slots.
pub(super) fn hook(name: &[u8], host: *mut c_void, device: *mut c_void) -> Option<*mut c_void> {
    let is_device = !device.is_null();
    let chain = |h: *mut c_void| {
        // SAFETY: `h` is the host's entry point for `name` on `device`.
        let after_etc = unsafe { super::super::etc_emulation::hook(name, h, device) };
        let base = after_etc.unwrap_or(h);
        let after_tbdr = super::super::vulkan_tbdr::hook(name, base, device);
        if after_tbdr.is_some() {
            after_tbdr
        } else {
            after_etc
        }
    };
    match (name, is_device) {
        (b"vkQueueSubmit", false) => Some(resolve_submit_dispatch(
            host,
            chain,
            &HOST_INSTANCE_QUEUE_SUBMIT_DIRECT,
            &HOST_INSTANCE_QUEUE_SUBMIT_ETC,
            vk_instance_queue_submit_direct as *const () as *mut c_void,
            vk_instance_queue_submit_etc as *const () as *mut c_void,
        )),
        (b"vkQueueSubmit", true) => Some(resolve_submit_dispatch(
            host,
            chain,
            &HOST_DEVICE_QUEUE_SUBMIT_DIRECT,
            &HOST_DEVICE_QUEUE_SUBMIT_ETC,
            vk_device_queue_submit_direct as *const () as *mut c_void,
            vk_device_queue_submit_etc as *const () as *mut c_void,
        )),
        (b"vkQueueSubmit2" | b"vkQueueSubmit2KHR", false) => Some(resolve_submit_dispatch(
            host,
            chain,
            &HOST_INSTANCE_QUEUE_SUBMIT2_DIRECT,
            &HOST_INSTANCE_QUEUE_SUBMIT2_ETC,
            vk_instance_queue_submit2_direct as *const () as *mut c_void,
            vk_instance_queue_submit2_etc as *const () as *mut c_void,
        )),
        (b"vkQueueSubmit2" | b"vkQueueSubmit2KHR", true) => Some(resolve_submit_dispatch(
            host,
            chain,
            &HOST_DEVICE_QUEUE_SUBMIT2_DIRECT,
            &HOST_DEVICE_QUEUE_SUBMIT2_ETC,
            vk_device_queue_submit2_direct as *const () as *mut c_void,
            vk_device_queue_submit2_etc as *const () as *mut c_void,
        )),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn submit_dispatch_isolates_etc_wrapper_from_instance_and_non_emulating_lookups() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        static ETC_CALLS: AtomicUsize = AtomicUsize::new(0);
        static DIRECT_CALLS: AtomicUsize = AtomicUsize::new(0);
        static INST_CALLS: AtomicUsize = AtomicUsize::new(0);

        extern "C" fn fake_etc(_q: *mut c_void, _c: u32, _s: *const c_void, _f: u64) -> i32 {
            ETC_CALLS.fetch_add(1, Ordering::Relaxed);
            11
        }
        extern "C" fn fake_direct(_q: *mut c_void, _c: u32, _s: *const c_void, _f: u64) -> i32 {
            DIRECT_CALLS.fetch_add(1, Ordering::Relaxed);
            22
        }
        extern "C" fn fake_inst(_q: *mut c_void, _c: u32, _s: *const c_void, _f: u64) -> i32 {
            INST_CALLS.fetch_add(1, Ordering::Relaxed);
            33
        }

        static TEST_DEV_DIRECT: AtomicUsize = AtomicUsize::new(0);
        static TEST_DEV_ETC: AtomicUsize = AtomicUsize::new(0);
        static TEST_INST_DIRECT: AtomicUsize = AtomicUsize::new(0);
        static TEST_INST_ETC: AtomicUsize = AtomicUsize::new(0);

        extern "C" fn tramp_dev_direct(q: *mut c_void, c: u32, s: *const c_void, f: u64) -> i32 {
            dispatch_queue_submit(&TEST_DEV_DIRECT, "test_direct", q, c, s, f)
        }
        extern "C" fn tramp_dev_etc(q: *mut c_void, c: u32, s: *const c_void, f: u64) -> i32 {
            dispatch_queue_submit(&TEST_DEV_ETC, "test_etc", q, c, s, f)
        }
        extern "C" fn tramp_inst_direct(q: *mut c_void, c: u32, s: *const c_void, f: u64) -> i32 {
            dispatch_queue_submit(&TEST_INST_DIRECT, "test_inst", q, c, s, f)
        }
        extern "C" fn tramp_inst_etc(q: *mut c_void, c: u32, s: *const c_void, f: u64) -> i32 {
            dispatch_queue_submit(&TEST_INST_ETC, "test_inst_etc", q, c, s, f)
        }

        // Null host pointer must return null WITHOUT invoking the ETC hook.
        let mut hook_called_on_null = false;
        let null_res = resolve_submit_dispatch(
            std::ptr::null_mut(),
            |_| {
                hook_called_on_null = true;
                Some(fake_etc as *const () as *mut c_void)
            },
            &TEST_DEV_DIRECT,
            &TEST_DEV_ETC,
            tramp_dev_direct as *const () as *mut c_void,
            tramp_dev_etc as *const () as *mut c_void,
        );
        assert!(null_res.is_null());
        assert!(!hook_called_on_null);

        // 1. Emulating device resolves `vkQueueSubmit` -> gets ETC trampoline.
        let emulating_fn_ptr = resolve_submit_dispatch(
            fake_direct as *const () as *mut c_void,
            |_| Some(fake_etc as *const () as *mut c_void),
            &TEST_DEV_DIRECT,
            &TEST_DEV_ETC,
            tramp_dev_direct as *const () as *mut c_void,
            tramp_dev_etc as *const () as *mut c_void,
        );
        assert_eq!(emulating_fn_ptr, tramp_dev_etc as *const () as *mut c_void);

        // 2. Subsequent instance lookup (unhooked) must NOT clobber ETC slot.
        let instance_fn_ptr = resolve_submit_dispatch(
            fake_inst as *const () as *mut c_void,
            |_| None,
            &TEST_INST_DIRECT,
            &TEST_INST_ETC,
            tramp_inst_direct as *const () as *mut c_void,
            tramp_inst_etc as *const () as *mut c_void,
        );
        assert_eq!(instance_fn_ptr, tramp_inst_direct as *const () as *mut c_void);

        // 3. Subsequent non-emulating device lookup must NOT clobber ETC slot.
        let non_emulating_fn_ptr = resolve_submit_dispatch(
            fake_direct as *const () as *mut c_void,
            |_| None,
            &TEST_DEV_DIRECT,
            &TEST_DEV_ETC,
            tramp_dev_direct as *const () as *mut c_void,
            tramp_dev_etc as *const () as *mut c_void,
        );
        assert_eq!(non_emulating_fn_ptr, tramp_dev_direct as *const () as *mut c_void);

        // 4. Second distinct device host pointer must NOT overwrite the first
        //    device's direct slot; it receives its own host pointer directly.
        static OTHER_DEV_CALLS: AtomicUsize = AtomicUsize::new(0);
        extern "C" fn fake_other_direct(_q: *mut c_void, _c: u32, _s: *const c_void, _f: u64) -> i32 {
            OTHER_DEV_CALLS.fetch_add(1, Ordering::Relaxed);
            44
        }
        let other_dev_fn_ptr = resolve_submit_dispatch(
            fake_other_direct as *const () as *mut c_void,
            |_| None,
            &TEST_DEV_DIRECT,
            &TEST_DEV_ETC,
            tramp_dev_direct as *const () as *mut c_void,
            tramp_dev_etc as *const () as *mut c_void,
        );
        assert_eq!(other_dev_fn_ptr, fake_other_direct as *const () as *mut c_void);

        type SubmitFn = extern "C" fn(*mut c_void, u32, *const c_void, u64) -> i32;
        // SAFETY: all four pointers are `extern "C"` trampolines/functions defined above.
        unsafe {
            let emulating_fn: SubmitFn = std::mem::transmute(emulating_fn_ptr);
            let instance_fn: SubmitFn = std::mem::transmute(instance_fn_ptr);
            let non_emulating_fn: SubmitFn = std::mem::transmute(non_emulating_fn_ptr);
            let other_dev_fn: SubmitFn = std::mem::transmute(other_dev_fn_ptr);
            assert_eq!(emulating_fn(std::ptr::null_mut(), 0, std::ptr::null(), 0), 11);
            assert_eq!(instance_fn(std::ptr::null_mut(), 0, std::ptr::null(), 0), 33);
            assert_eq!(non_emulating_fn(std::ptr::null_mut(), 0, std::ptr::null(), 0), 22);
            assert_eq!(other_dev_fn(std::ptr::null_mut(), 0, std::ptr::null(), 0), 44);
        }
        assert_eq!(ETC_CALLS.load(Ordering::Relaxed), 1);
        assert_eq!(INST_CALLS.load(Ordering::Relaxed), 1);
        assert_eq!(DIRECT_CALLS.load(Ordering::Relaxed), 1);
        assert_eq!(OTHER_DEV_CALLS.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn merged_device_dispatch_chains_tbdr_after_etc_and_preserves_multi_device_isolation() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        static DESTROY_CALLS: AtomicUsize = AtomicUsize::new(0);
        extern "C" fn fake_destroy_a(_dev: *mut c_void, _alloc: *const c_void) {
            DESTROY_CALLS.fetch_add(1, Ordering::Relaxed);
        }
        extern "C" fn fake_destroy_b(_dev: *mut c_void, _alloc: *const c_void) {
            DESTROY_CALLS.fetch_add(10, Ordering::Relaxed);
        }

        let dev_a = 0xDEAD_1001usize as *mut c_void;
        let dev_b = 0xDEAD_1002usize as *mut c_void;

        // Exercise the exact `_ =>` chain from `vk_get_device_proc_addr`:
        // `etc_emulation::hook` first, then `vulkan_tbdr::hook`.
        let raw_a = fake_destroy_a as *const () as *mut c_void;
        let after_etc_a = unsafe { super::super::super::etc_emulation::hook(b"vkDestroyDevice", raw_a, dev_a) }
            .unwrap_or(raw_a);
        let chained_a = super::super::super::vulkan_tbdr::hook(b"vkDestroyDevice", after_etc_a, dev_a)
            .unwrap_or(after_etc_a);

        let raw_b = fake_destroy_b as *const () as *mut c_void;
        let after_etc_b = unsafe { super::super::super::etc_emulation::hook(b"vkDestroyDevice", raw_b, dev_b) }
            .unwrap_or(raw_b);
        let chained_b = super::super::super::vulkan_tbdr::hook(b"vkDestroyDevice", after_etc_b, dev_b)
            .unwrap_or(after_etc_b);

        // Null host pointer must remain null across both layers.
        let null_etc =
            unsafe { super::super::super::etc_emulation::hook(b"vkDestroyDevice", std::ptr::null_mut(), dev_a) };
        let null_tbdr = super::super::super::vulkan_tbdr::hook(b"vkDestroyDevice", std::ptr::null_mut(), dev_a);
        assert!(null_etc.is_none());
        assert!(null_tbdr.is_none());

        // Destroying dev_a and dev_b must invoke each device's distinct host destructor.
        type DestroyFn = extern "C" fn(*mut c_void, *const c_void);
        // SAFETY: `chained_a` and `chained_b` are valid `vkDestroyDevice` entry points.
        unsafe {
            let f_a: DestroyFn = std::mem::transmute(chained_a);
            let f_b: DestroyFn = std::mem::transmute(chained_b);
            f_a(dev_a, std::ptr::null());
            f_b(dev_b, std::ptr::null());
        }
        assert_eq!(DESTROY_CALLS.load(Ordering::Relaxed), 11);
    }

}
