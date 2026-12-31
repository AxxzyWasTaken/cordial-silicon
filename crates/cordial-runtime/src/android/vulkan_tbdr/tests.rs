use super::*;
use std::sync::atomic::AtomicU32;
use std::time::Instant;
use transient::{
    VkExtent3D, VkImageViewUsageCreateInfo, VkMemoryDedicatedAllocateInfo,
    VK_IMAGE_TILING_OPTIMAL, VK_IMAGE_TYPE_2D, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
    VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, VK_IMAGE_USAGE_SAMPLED_BIT,
    VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT, VK_IMAGE_USAGE_TRANSFER_DST_BIT,
    VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, VK_MEMORY_PROPERTY_LAZILY_ALLOCATED_BIT,
    VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO,
    VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO,
};

static TEST_LOCK: Mutex<()> = Mutex::new(());

#[repr(C)]
struct MockAllocateInfo {
    s_type: i32,
    p_next: *const c_void,
    command_pool: u64,
    level: i32,
    count: u32,
}

#[repr(C)]
struct MockDynStateInfo {
    s_type: i32,
    p_next: *const c_void,
    flags: u32,
    dyn_count: u32,
    p_dyn_states: *const i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MockGraphicsPipelineCI {
    raw: [u8; SIZEOF_GRAPHICS_PIPELINE_CREATE_INFO],
}

impl MockGraphicsPipelineCI {
    fn with_dyn_state(dyn_info: &MockDynStateInfo) -> Self {
        let mut raw = [0u8; SIZEOF_GRAPHICS_PIPELINE_CREATE_INFO];
        let p = (dyn_info as *const MockDynStateInfo) as usize;
        raw[96..104].copy_from_slice(&p.to_ne_bytes());
        Self { raw }
    }
}

static DEV_A_PIPE_CALLS: AtomicU64 = AtomicU64::new(0);
static DEV_B_PIPE_CALLS: AtomicU64 = AtomicU64::new(0);
static MOCK_VP_CALLS: AtomicU64 = AtomicU64::new(0);
static MOCK_SC_CALLS: AtomicU64 = AtomicU64::new(0);
static MOCK_IB_CALLS: AtomicU64 = AtomicU64::new(0);
static MOCK_VB_CALLS: AtomicU64 = AtomicU64::new(0);
static MOCK_DS_CALLS: AtomicU64 = AtomicU64::new(0);
static MOCK_PC_CALLS: AtomicU64 = AtomicU64::new(0);
static MOCK_NEXT_CB: AtomicUsize = AtomicUsize::new(0x1000_0000);
static MOCK_NEXT_IMG: AtomicU64 = AtomicU64::new(0x2000_0000);
static MOCK_NEXT_MEM: AtomicU64 = AtomicU64::new(0x3000_0000);
static MOCK_LAST_IMAGE_USAGE: AtomicU32 = AtomicU32::new(0);
static MOCK_LAST_VIEW_USAGE: AtomicU32 = AtomicU32::new(0);
static MOCK_LAST_MEM_TYPE: AtomicU32 = AtomicU32::new(u32::MAX);
static MOCK_FAIL_LAZY_ALLOC: AtomicBool = AtomicBool::new(false);
static MOCK_IMG_MEM_TYPE_BITS: AtomicU32 = AtomicU32::new(0b111);
static MOCK_FORMAT_PROBE_CALLS: AtomicU32 = AtomicU32::new(0);
static MOCK_FORMAT_PROBE_RC: AtomicU32 = AtomicU32::new(0);
static MOCK_FORMAT_MAX_W: AtomicU32 = AtomicU32::new(8192);
static MOCK_FORMAT_SAMPLES: AtomicU32 = AtomicU32::new(0xF);

extern "C" fn mock_alloc_cbs(_dev: *mut c_void, info: *const c_void, out: *mut *mut c_void) -> i32 {
    let count: u32 = read_unaligned_offset(info, 28);
    for i in 0..count as usize {
        let h = MOCK_NEXT_CB.fetch_add(0x100, Ordering::Relaxed);
        // SAFETY: test passes valid `out` array of length `count`.
        unsafe { *out.add(i) = h as *mut c_void };
    }
    VK_SUCCESS
}
extern "C" fn mock_begin_cb(_cb: *mut c_void, _info: *const c_void) -> i32 { VK_SUCCESS }
extern "C" fn mock_end_cb(_cb: *mut c_void) -> i32 { VK_SUCCESS }
extern "C" fn mock_reset_cb(_cb: *mut c_void, _flags: u32) -> i32 { VK_SUCCESS }
extern "C" fn mock_free_cbs(_dev: *mut c_void, _pool: u64, _count: u32, _cbs: *const *mut c_void) {}
extern "C" fn mock_reset_pool(_dev: *mut c_void, _pool: u64, _flags: u32) -> i32 { VK_SUCCESS }
extern "C" fn mock_destroy_pool(_dev: *mut c_void, _pool: u64, _alloc: *const c_void) {}
extern "C" fn mock_destroy_device(_dev: *mut c_void, _alloc: *const c_void) {}
extern "C" fn mock_bind_pipeline_a(_cb: *mut c_void, _bp: i32, _pipe: u64) {
    DEV_A_PIPE_CALLS.fetch_add(1, Ordering::Relaxed);
}
extern "C" fn mock_bind_pipeline_b(_cb: *mut c_void, _bp: i32, _pipe: u64) {
    DEV_B_PIPE_CALLS.fetch_add(1, Ordering::Relaxed);
}
extern "C" fn mock_bind_pipeline_noop(_cb: *mut c_void, _bp: i32, _pipe: u64) {
    std::hint::black_box(_pipe);
}
extern "C" fn mock_set_vp(_cb: *mut c_void, _first: u32, _cnt: u32, _vps: *const c_void) {
    MOCK_VP_CALLS.fetch_add(1, Ordering::Relaxed);
}
extern "C" fn mock_set_vp_noop(_cb: *mut c_void, _first: u32, _cnt: u32, p: *const c_void) {
    std::hint::black_box(p);
}
extern "C" fn mock_set_sc(_cb: *mut c_void, _first: u32, _cnt: u32, _scs: *const c_void) {
    MOCK_SC_CALLS.fetch_add(1, Ordering::Relaxed);
}
extern "C" fn mock_set_sc_noop(_cb: *mut c_void, _first: u32, _cnt: u32, p: *const c_void) {
    std::hint::black_box(p);
}
extern "C" fn mock_bind_ib(_cb: *mut c_void, _buf: u64, _off: u64, _ty: i32) {
    MOCK_IB_CALLS.fetch_add(1, Ordering::Relaxed);
}
extern "C" fn mock_bind_ib_noop(_cb: *mut c_void, buf: u64, _off: u64, _ty: i32) {
    std::hint::black_box(buf);
}
extern "C" fn mock_bind_vb(_cb: *mut c_void, _f: u32, _c: u32, _b: *const u64, _o: *const u64) {
    MOCK_VB_CALLS.fetch_add(1, Ordering::Relaxed);
}
extern "C" fn mock_bind_vb_noop(_cb: *mut c_void, _f: u32, _c: u32, b: *const u64, _o: *const u64) {
    std::hint::black_box(b);
}
extern "C" fn mock_bind_ds(
    _cb: *mut c_void, _bp: i32, _l: u64, _f: u32, _c: u32, _s: *const u64, _dc: u32, _do: *const u32,
) {
    MOCK_DS_CALLS.fetch_add(1, Ordering::Relaxed);
}
extern "C" fn mock_bind_ds_noop(
    _cb: *mut c_void, _bp: i32, l: u64, _f: u32, _c: u32, _s: *const u64, _dc: u32, _do: *const u32,
) {
    std::hint::black_box(l);
}
extern "C" fn mock_push_constants(
    _cb: *mut c_void, _l: u64, _s: u32, _o: u32, _sz: u32, _v: *const c_void,
) {
    MOCK_PC_CALLS.fetch_add(1, Ordering::Relaxed);
}
extern "C" fn mock_push_constants_noop(
    _cb: *mut c_void, l: u64, _s: u32, _o: u32, _sz: u32, _v: *const c_void,
) {
    std::hint::black_box(l);
}
extern "C" fn mock_begin_rp(_cb: *mut c_void, _info: *const c_void, _contents: i32) {}
extern "C" fn mock_end_rp(_cb: *mut c_void) {}
extern "C" fn mock_begin_rendering(_cb: *mut c_void, _info: *const c_void) {}
extern "C" fn mock_end_rendering(_cb: *mut c_void) {}
extern "C" fn mock_exec_cmds(_cb: *mut c_void, _cnt: u32, _cbs: *const *mut c_void) {}
extern "C" fn mock_set_blend(_cb: *mut c_void, _c: *const f32) {}
extern "C" fn mock_set_stipple(_cb: *mut c_void, _f: u32, _p: u16) {}
extern "C" fn mock_create_gfx_pipes(
    _dev: *mut c_void, _cache: u64, count: u32, _cis: *const c_void, _alloc: *const c_void, out: *mut u64,
) -> i32 {
    for i in 0..count as usize {
        // SAFETY: test passes valid `out` array of length `count`.
        unsafe { *out.add(i) = 0x5000 + i as u64 };
    }
    VK_SUCCESS
}
extern "C" fn mock_destroy_pipe(_dev: *mut c_void, _pipe: u64, _alloc: *const c_void) {}
extern "C" fn mock_destroy_layout(_dev: *mut c_void, _layout: u64, _alloc: *const c_void) {}
extern "C" fn mock_format_probe(
    _pd: *mut c_void, _fmt: i32, _ty: i32, _tiling: i32, _usage: u32, _flags: u32,
    out: *mut VkImageFormatProperties,
) -> i32 {
    MOCK_FORMAT_PROBE_CALLS.fetch_add(1, Ordering::Relaxed);
    let rc = MOCK_FORMAT_PROBE_RC.load(Ordering::Relaxed) as i32;
    if rc == VK_SUCCESS {
        // SAFETY: caller provides valid output pointer.
        unsafe {
            *out = VkImageFormatProperties {
                max_extent: VkExtent3D {
                    width: MOCK_FORMAT_MAX_W.load(Ordering::Relaxed),
                    height: 8192,
                    depth: 1,
                },
                max_mip_levels: 1,
                max_array_layers: 1,
                sample_counts: MOCK_FORMAT_SAMPLES.load(Ordering::Relaxed),
                max_resource_size: 4u64 << 30,
            };
        }
    }
    rc
}
extern "C" fn mock_create_image(
    _dev: *mut c_void, ci: *const VkImageCreateInfo, _alloc: *const c_void, out: *mut u64,
) -> i32 {
    // SAFETY: valid test `VkImageCreateInfo`.
    let usage = unsafe { (*ci).usage };
    MOCK_LAST_IMAGE_USAGE.store(usage, Ordering::Relaxed);
    let img = MOCK_NEXT_IMG.fetch_add(1, Ordering::Relaxed);
    // SAFETY: valid test `out`.
    unsafe { *out = img };
    VK_SUCCESS
}
extern "C" fn mock_destroy_image(_dev: *mut c_void, _img: u64, _alloc: *const c_void) {}
extern "C" fn mock_create_image_view(
    _dev: *mut c_void, ci: *const c_void, _alloc: *const c_void, out: *mut u64,
) -> i32 {
    let p_next: *const c_void = read_unaligned_offset(ci, 8);
    if !p_next.is_null() {
        let s_type: i32 = read_unaligned_offset(p_next, 0);
        if s_type == VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO {
            let usage: u32 = read_unaligned_offset(p_next, 16);
            MOCK_LAST_VIEW_USAGE.store(usage, Ordering::Relaxed);
        }
    }
    // SAFETY: valid test `out`.
    unsafe { *out = 0x7777 };
    VK_SUCCESS
}
extern "C" fn mock_get_img_reqs(_dev: *mut c_void, _img: u64, out: *mut VkMemoryRequirements) {
    // SAFETY: valid test `out`.
    unsafe {
        (*out).size = 73 * 1024 * 1024;
        (*out).alignment = 16384;
        (*out).memory_type_bits = MOCK_IMG_MEM_TYPE_BITS.load(Ordering::Relaxed);
    }
}
extern "C" fn mock_get_dev_img_reqs(
    _dev: *mut c_void, info: *const VkDeviceImageMemoryRequirements, out: *mut VkMemoryRequirements2,
) {
    // SAFETY: valid test structs.
    unsafe {
        let usage = (*(*info).p_create_info).usage;
        MOCK_LAST_IMAGE_USAGE.store(usage, Ordering::Relaxed);
        (*out).memory_requirements.size = 73 * 1024 * 1024;
        (*out).memory_requirements.alignment = 16384;
        (*out).memory_requirements.memory_type_bits = MOCK_IMG_MEM_TYPE_BITS.load(Ordering::Relaxed);
    }
}
extern "C" fn mock_alloc_mem(
    _dev: *mut c_void, info: *const VkMemoryAllocateInfo, _alloc: *const c_void, out: *mut u64,
) -> i32 {
    // SAFETY: valid test structs.
    let mt = unsafe { (*info).memory_type_index };
    MOCK_LAST_MEM_TYPE.store(mt, Ordering::Relaxed);
    if MOCK_FAIL_LAZY_ALLOC.load(Ordering::Relaxed) && mt == 2 {
        return -2;
    }
    let m = MOCK_NEXT_MEM.fetch_add(1, Ordering::Relaxed);
    // SAFETY: valid test `out`.
    unsafe { *out = m };
    VK_SUCCESS
}
extern "C" fn mock_copy_image(
    _cb: *mut c_void, _s: u64, _sl: i32, _d: u64, _dl: i32, _n: u32, _r: *const c_void,
) {}

fn hook_fn<F: Copy>(name: &[u8], host: *const (), dev: *mut c_void) -> F {
    let p = hook_with_flags(name, host as *mut c_void, dev, true, true)
        .expect("hook must wrap command");
    // SAFETY: caller matches `F` to the exact Vulkan command `name`.
    unsafe { as_fn::<F>(p as usize).unwrap() }
}

fn msaa4_ci(usage: u32) -> VkImageCreateInfo {
    VkImageCreateInfo {
        s_type: 14,
        p_next: std::ptr::null(),
        flags: 0,
        image_type: VK_IMAGE_TYPE_2D,
        format: 64,
        extent: VkExtent3D { width: 2658, height: 1718, depth: 1 },
        mip_levels: 1,
        array_layers: 1,
        samples: 4,
        tiling: VK_IMAGE_TILING_OPTIMAL,
        usage,
        sharing_mode: 0,
        queue_family_index_count: 0,
        p_queue_family_indices: std::ptr::null(),
        initial_layout: 0,
    }
}

#[test]
fn config_parsing_defaults_and_overrides() {
    assert!(parse_default_on(None));
    assert!(parse_default_on(Some("1")));
    assert!(!parse_default_on(Some("0")));
    assert!(!parse_default_on(Some("OFF")));
    assert!(!parse_default_on(Some("false")));
    assert!(!parse_default_off(None));
    assert!(!parse_default_off(Some("0")));
    assert!(parse_default_off(Some("1")));
    assert!(parse_default_off(Some("true")));
    // State elision must default OFF when unset (Mesa hk already early-outs identical binds).
    assert!(!parse_state_elision_env(None, None));
    assert!(parse_state_elision_env(None, Some("1")));
    assert!(parse_state_elision_env(Some("1"), Some("on")));
    assert!(!parse_state_elision_env(Some("0"), Some("1")));
}

#[test]
fn m5_fail_closed_disables_unmodeled_extensions_without_false_positives() {
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    GLOBAL_ELISION_DISABLED.store(0, Ordering::Relaxed);
    DEVICES_ELISION_DISABLED_EVER.store(0, Ordering::Relaxed);
    DEV_A_PIPE_CALLS.store(0, Ordering::Relaxed);
    DEV_B_PIPE_CALLS.store(0, Ordering::Relaxed);
    MOCK_DS_CALLS.store(0, Ordering::Relaxed);

    // Unmodeled `vkCmdBindVertexBuffers3KHR` can alter stride state (`setStride`),
    // so it must disable BOTH vertex-buffer and graphics-pipeline elision.
    assert_eq!(
        unmodeled_command_disable_mask(b"vkCmdBindVertexBuffers3KHR"),
        DISABLE_VB | DISABLE_GFX_PIPELINE
    );

    let dev_a = 0xFA00_0001usize as *mut c_void;
    let dev_b = 0xFB00_0002usize as *mut c_void;
    let dummy_host = mock_set_stipple as *const () as *mut c_void;

    let alloc_a: extern "C" fn(*mut c_void, *const c_void, *mut *mut c_void) -> i32 =
        hook_fn(b"vkAllocateCommandBuffers", mock_alloc_cbs as *const (), dev_a);
    let alloc_b: extern "C" fn(*mut c_void, *const c_void, *mut *mut c_void) -> i32 =
        hook_fn(b"vkAllocateCommandBuffers", mock_alloc_cbs as *const (), dev_b);
    let bind_a: extern "C" fn(*mut c_void, i32, u64) =
        hook_fn(b"vkCmdBindPipeline", mock_bind_pipeline_a as *const (), dev_a);
    let bind_b: extern "C" fn(*mut c_void, i32, u64) =
        hook_fn(b"vkCmdBindPipeline", mock_bind_pipeline_b as *const (), dev_b);
    let bind_ds_a: extern "C" fn(*mut c_void, i32, u64, u32, u32, *const u64, u32, *const u32) =
        hook_fn(b"vkCmdBindDescriptorSets", mock_bind_ds as *const (), dev_a);
    let destroy_a: extern "C" fn(*mut c_void, *const c_void) =
        hook_fn(b"vkDestroyDevice", mock_destroy_device as *const (), dev_a);
    let destroy_b: extern "C" fn(*mut c_void, *const c_void) =
        hook_fn(b"vkDestroyDevice", mock_destroy_device as *const (), dev_b);

    // Core non-dynamic-state commands MUST NOT trigger fail-closed.
    assert!(hook_with_flags(b"vkCmdSetEvent", dummy_host, dev_a, true, true).is_none());
    assert!(hook_with_flags(b"vkCmdSetEvent2", dummy_host, dev_a, true, true).is_none());
    assert!(hook_with_flags(b"vkCmdSetDeviceMask", dummy_host, dev_a, true, true).is_none());
    assert!(hook_with_flags(b"vkCmdSetRenderingAttachmentLocations", dummy_host, dev_a, true, true).is_none());
    // VK 1.4 core vkCmdSetLineStipple IS hooked (not unmodeled!).
    assert!(hook_with_flags(b"vkCmdSetLineStipple", dummy_host, dev_a, true, true).is_some());
    assert_eq!(get_device(dev_a as usize).unwrap().elision_disabled_mask(), 0);

    let ai = MockAllocateInfo { s_type: 40, p_next: std::ptr::null(), command_pool: 0x901, level: 0, count: 1 };
    let mut cb_a = std::ptr::null_mut();
    let mut cb_b = std::ptr::null_mut();
    assert_eq!(alloc_a(dev_a, &ai as *const _ as *const c_void, &mut cb_a), VK_SUCCESS);
    assert_eq!(alloc_b(dev_b, &ai as *const _ as *const c_void, &mut cb_b), VK_SUCCESS);

    // Resolving unmodeled EDS3 `vkCmdSetPolygonModeEXT` on dev_a disables
    // graphics pipeline elision on dev_a ONLY (not dev_b, not compute!).
    assert!(hook_with_flags(b"vkCmdSetPolygonModeEXT", dummy_host, dev_a, true, true).is_none());
    bind_a(cb_a, 0, 111);
    bind_a(cb_a, 0, 111); // MUST NOT elide on dev_a!
    assert_eq!(DEV_A_PIPE_CALLS.load(Ordering::Relaxed), 2);
    // Compute pipeline on dev_a still elides!
    bind_a(cb_a, 1, 222);
    bind_a(cb_a, 1, 222);
    assert_eq!(DEV_A_PIPE_CALLS.load(Ordering::Relaxed), 3);
    // dev_b is unaffected and still elides graphics pipeline!
    bind_b(cb_b, 0, 333);
    bind_b(cb_b, 0, 333);
    assert_eq!(DEV_B_PIPE_CALLS.load(Ordering::Relaxed), 1);

    // Resolving `vkCmdBindDescriptorBuffersEXT` on dev_a disables descriptor elision on dev_a.
    assert!(hook_with_flags(b"vkCmdBindDescriptorBuffersEXT", dummy_host, dev_a, true, true).is_none());
    let sets = [77u64];
    bind_ds_a(cb_a, 0, 999, 0, 1, sets.as_ptr(), 0, std::ptr::null());
    bind_ds_a(cb_a, 0, 999, 0, 1, sets.as_ptr(), 0, std::ptr::null()); // MUST NOT elide!
    assert_eq!(MOCK_DS_CALLS.load(Ordering::Relaxed), 2);

    // Per-device fail-closed mask must remain visible in `format_summary()`
    // even after the device is destroyed.
    destroy_a(dev_a, std::ptr::null());
    destroy_b(dev_b, std::ptr::null());
    let summary = format_summary();
    assert!(
        summary.contains("dev_disabled=0x"),
        "expected per-device fail-closed mask in summary, got: {summary}"
    );
    GLOBAL_ELISION_DISABLED.store(0, Ordering::Relaxed);
    DEVICES_ELISION_DISABLED_EVER.store(0, Ordering::Relaxed);
}

#[test]
fn multi_device_isolation_lifecycle_and_tls_aba_safety() {
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    GLOBAL_ELISION_DISABLED.store(0, Ordering::Relaxed);
    DEV_A_PIPE_CALLS.store(0, Ordering::Relaxed);
    DEV_B_PIPE_CALLS.store(0, Ordering::Relaxed);
    MOCK_VP_CALLS.store(0, Ordering::Relaxed);
    MOCK_SC_CALLS.store(0, Ordering::Relaxed);
    MOCK_IB_CALLS.store(0, Ordering::Relaxed);
    MOCK_VB_CALLS.store(0, Ordering::Relaxed);
    MOCK_DS_CALLS.store(0, Ordering::Relaxed);

    let dev_a = 0xAA00_0001usize as *mut c_void;
    let dev_b = 0xBB00_0002usize as *mut c_void;

    let alloc_a: extern "C" fn(*mut c_void, *const c_void, *mut *mut c_void) -> i32 =
        hook_fn(b"vkAllocateCommandBuffers", mock_alloc_cbs as *const (), dev_a);
    let alloc_b: extern "C" fn(*mut c_void, *const c_void, *mut *mut c_void) -> i32 =
        hook_fn(b"vkAllocateCommandBuffers", mock_alloc_cbs as *const (), dev_b);
    let begin_cb: extern "C" fn(*mut c_void, *const c_void) -> i32 =
        hook_fn(b"vkBeginCommandBuffer", mock_begin_cb as *const (), dev_a);
    let _: extern "C" fn(*mut c_void, *const c_void) -> i32 =
        hook_fn(b"vkBeginCommandBuffer", mock_begin_cb as *const (), dev_b);
    let end_cb: extern "C" fn(*mut c_void) -> i32 =
        hook_fn(b"vkEndCommandBuffer", mock_end_cb as *const (), dev_a);
    let reset_cb: extern "C" fn(*mut c_void, u32) -> i32 =
        hook_fn(b"vkResetCommandBuffer", mock_reset_cb as *const (), dev_a);
    let free_cbs: extern "C" fn(*mut c_void, u64, u32, *const *mut c_void) =
        hook_fn(b"vkFreeCommandBuffers", mock_free_cbs as *const (), dev_a);
    let reset_pool: extern "C" fn(*mut c_void, u64, u32) -> i32 =
        hook_fn(b"vkResetCommandPool", mock_reset_pool as *const (), dev_a);
    let destroy_pool: extern "C" fn(*mut c_void, u64, *const c_void) =
        hook_fn(b"vkDestroyCommandPool", mock_destroy_pool as *const (), dev_a);
    let destroy_dev_a: extern "C" fn(*mut c_void, *const c_void) =
        hook_fn(b"vkDestroyDevice", mock_destroy_device as *const (), dev_a);
    let destroy_dev_b: extern "C" fn(*mut c_void, *const c_void) =
        hook_fn(b"vkDestroyDevice", mock_destroy_device as *const (), dev_b);
    let bind_pipe_a: extern "C" fn(*mut c_void, i32, u64) =
        hook_fn(b"vkCmdBindPipeline", mock_bind_pipeline_a as *const (), dev_a);
    let bind_pipe_b: extern "C" fn(*mut c_void, i32, u64) =
        hook_fn(b"vkCmdBindPipeline", mock_bind_pipeline_b as *const (), dev_b);
    let set_vp: extern "C" fn(*mut c_void, u32, u32, *const c_void) =
        hook_fn(b"vkCmdSetViewport", mock_set_vp as *const (), dev_a);
    let set_sc: extern "C" fn(*mut c_void, u32, u32, *const c_void) =
        hook_fn(b"vkCmdSetScissor", mock_set_sc as *const (), dev_a);
    let bind_ib: extern "C" fn(*mut c_void, u64, u64, i32) =
        hook_fn(b"vkCmdBindIndexBuffer", mock_bind_ib as *const (), dev_a);
    let bind_vb: extern "C" fn(*mut c_void, u32, u32, *const u64, *const u64) =
        hook_fn(b"vkCmdBindVertexBuffers", mock_bind_vb as *const (), dev_a);
    let bind_ds: extern "C" fn(*mut c_void, i32, u64, u32, u32, *const u64, u32, *const u32) =
        hook_fn(b"vkCmdBindDescriptorSets", mock_bind_ds as *const (), dev_a);
    let push_pc: extern "C" fn(*mut c_void, u64, u32, u32, u32, *const c_void) =
        hook_fn(b"vkCmdPushConstants", mock_push_constants as *const (), dev_a);
    let begin_rp: extern "C" fn(*mut c_void, *const c_void, i32) =
        hook_fn(b"vkCmdBeginRenderPass", mock_begin_rp as *const (), dev_a);
    let end_rp: extern "C" fn(*mut c_void) =
        hook_fn(b"vkCmdEndRenderPass", mock_end_rp as *const (), dev_a);
    let begin_rend: extern "C" fn(*mut c_void, *const c_void) =
        hook_fn(b"vkCmdBeginRendering", mock_begin_rendering as *const (), dev_a);
    let end_rend: extern "C" fn(*mut c_void) =
        hook_fn(b"vkCmdEndRendering", mock_end_rendering as *const (), dev_a);
    let exec_cmds: extern "C" fn(*mut c_void, u32, *const *mut c_void) =
        hook_fn(b"vkCmdExecuteCommands", mock_exec_cmds as *const (), dev_a);
    let set_blend: extern "C" fn(*mut c_void, *const f32) =
        hook_fn(b"vkCmdSetBlendConstants", mock_set_blend as *const (), dev_a);
    let create_pipes: extern "C" fn(*mut c_void, u64, u32, *const c_void, *const c_void, *mut u64) -> i32 =
        hook_fn(b"vkCreateGraphicsPipelines", mock_create_gfx_pipes as *const (), dev_a);
    let destroy_pipe: extern "C" fn(*mut c_void, u64, *const c_void) =
        hook_fn(b"vkDestroyPipeline", mock_destroy_pipe as *const (), dev_a);
    let destroy_layout: extern "C" fn(*mut c_void, u64, *const c_void) =
        hook_fn(b"vkDestroyPipelineLayout", mock_destroy_layout as *const (), dev_a);

    // Minor 1 check: device hook registration MUST NOT seed INSTANCE_DISPATCH.
    assert_eq!(INSTANCE_DISPATCH.cmd_bind_pipeline.load(Ordering::Relaxed), 0);

    let dyn_states = [0i32, 1i32];
    let dyn_info = MockDynStateInfo {
        s_type: 27, p_next: std::ptr::null(), flags: 0, dyn_count: 2, p_dyn_states: dyn_states.as_ptr(),
    };
    let gp_ci = MockGraphicsPipelineCI::with_dyn_state(&dyn_info);
    let mut pipe_handle = 0u64;
    assert_eq!(
        create_pipes(dev_a, 0, 1, &gp_ci as *const _ as *const c_void, std::ptr::null(), &mut pipe_handle),
        VK_SUCCESS
    );

    let ai_a = MockAllocateInfo { s_type: 40, p_next: std::ptr::null(), command_pool: 0x111, level: 0, count: 1 };
    let ai_b = MockAllocateInfo { command_pool: 0x222, ..ai_a };
    let mut cb_a = std::ptr::null_mut();
    let mut cb_b = std::ptr::null_mut();
    assert_eq!(alloc_a(dev_a, &ai_a as *const _ as *const c_void, &mut cb_a), VK_SUCCESS);
    assert_eq!(alloc_b(dev_b, &ai_b as *const _ as *const c_void, &mut cb_b), VK_SUCCESS);

    assert_eq!(begin_cb(cb_a, std::ptr::null()), VK_SUCCESS);
    assert_eq!(begin_cb(cb_b, std::ptr::null()), VK_SUCCESS);
    bind_pipe_a(cb_a, 0, pipe_handle);
    bind_pipe_a(cb_a, 0, pipe_handle);
    bind_pipe_b(cb_b, 0, 999);
    bind_pipe_b(cb_b, 0, 999);
    assert_eq!(DEV_A_PIPE_CALLS.load(Ordering::Relaxed), 1);
    assert_eq!(DEV_B_PIPE_CALLS.load(Ordering::Relaxed), 1);

    let vp = [0.0f32, 0.0, 1920.0, 1080.0, 0.0, 1.0];
    let sc = [0i32, 0, 1920, 1080];
    set_vp(cb_a, 0, 1, vp.as_ptr() as *const c_void);
    set_vp(cb_a, 0, 1, vp.as_ptr() as *const c_void);
    set_sc(cb_a, 0, 1, sc.as_ptr() as *const c_void);
    set_sc(cb_a, 0, 1, sc.as_ptr() as *const c_void);
    bind_pipe_a(cb_a, 0, pipe_handle);
    assert_eq!(MOCK_VP_CALLS.load(Ordering::Relaxed), 1);
    assert_eq!(MOCK_SC_CALLS.load(Ordering::Relaxed), 1);
    assert_eq!(DEV_A_PIPE_CALLS.load(Ordering::Relaxed), 1);

    let blend = [1.0f32, 0.5, 0.25, 1.0];
    set_blend(cb_a, blend.as_ptr());
    bind_pipe_a(cb_a, 0, pipe_handle);
    assert_eq!(DEV_A_PIPE_CALLS.load(Ordering::Relaxed), 2);

    bind_ib(cb_a, 50, 0, 0);
    bind_ib(cb_a, 50, 0, 0);
    let vbs = [60u64, 61u64];
    let offs = [0u64, 32u64];
    bind_vb(cb_a, 0, 2, vbs.as_ptr(), offs.as_ptr());
    bind_vb(cb_a, 0, 2, vbs.as_ptr(), offs.as_ptr());
    let sets = [70u64];
    let dyn_offs = [128u32];
    bind_ds(cb_a, 0, 800, 0, 1, sets.as_ptr(), 1, dyn_offs.as_ptr());
    bind_ds(cb_a, 0, 800, 0, 1, sets.as_ptr(), 1, dyn_offs.as_ptr());
    assert_eq!(MOCK_IB_CALLS.load(Ordering::Relaxed), 1);
    assert_eq!(MOCK_VB_CALLS.load(Ordering::Relaxed), 1);
    assert_eq!(MOCK_DS_CALLS.load(Ordering::Relaxed), 1);

    // PushConstants always forwards; same layout preserves descriptor cache,
    // different layout invalidates it.
    let pc_before = MOCK_PC_CALLS.load(Ordering::Relaxed);
    let pc_vals = [1.0f32; 4];
    push_pc(cb_a, 800, 0x1, 0, 16, pc_vals.as_ptr() as *const c_void);
    bind_ds(cb_a, 0, 800, 0, 1, sets.as_ptr(), 1, dyn_offs.as_ptr());
    assert_eq!(MOCK_DS_CALLS.load(Ordering::Relaxed), 1);
    push_pc(cb_a, 801, 0x1, 0, 16, pc_vals.as_ptr() as *const c_void);
    bind_ds(cb_a, 0, 800, 0, 1, sets.as_ptr(), 1, dyn_offs.as_ptr());
    assert_eq!(MOCK_PC_CALLS.load(Ordering::Relaxed), pc_before + 2);
    assert_eq!(MOCK_DS_CALLS.load(Ordering::Relaxed), 2);

    destroy_layout(dev_a, 800, std::ptr::null());
    bind_ds(cb_a, 0, 800, 0, 1, sets.as_ptr(), 1, dyn_offs.as_ptr());
    assert_eq!(MOCK_DS_CALLS.load(Ordering::Relaxed), 3);

    destroy_pipe(dev_a, pipe_handle, std::ptr::null());
    bind_pipe_a(cb_a, 0, pipe_handle);
    assert_eq!(DEV_A_PIPE_CALLS.load(Ordering::Relaxed), 3);

    begin_rp(cb_a, std::ptr::null(), 0);
    bind_pipe_a(cb_a, 0, pipe_handle);
    end_rp(cb_a);
    bind_pipe_a(cb_a, 0, pipe_handle);
    begin_rend(cb_a, std::ptr::null());
    bind_pipe_a(cb_a, 0, pipe_handle);
    end_rend(cb_a);
    bind_pipe_a(cb_a, 0, pipe_handle);
    exec_cmds(cb_a, 1, &cb_b);
    bind_pipe_a(cb_a, 0, pipe_handle);
    assert_eq!(reset_cb(cb_a, 0), VK_SUCCESS);
    bind_pipe_a(cb_a, 0, pipe_handle);
    assert_eq!(reset_pool(dev_a, 0x111, 0), VK_SUCCESS);
    bind_pipe_a(cb_a, 0, pipe_handle);
    assert_eq!(DEV_A_PIPE_CALLS.load(Ordering::Relaxed), 10);

    // TLS ABA test: free cb_a, re-insert same address on dev_b -> TLS evicts stale node!
    assert_eq!(end_cb(cb_a), VK_SUCCESS);
    free_cbs(dev_a, 0x111, 1, &cb_a);
    cmd_table().insert(cb_a as usize, get_device(dev_b as usize).unwrap());
    bind_pipe_b(cb_a, 0, pipe_handle); // must dispatch to dev_b, NOT stale dev_a!
    assert_eq!(DEV_B_PIPE_CALLS.load(Ordering::Relaxed), 2);
    assert_eq!(DEV_A_PIPE_CALLS.load(Ordering::Relaxed), 10);
    cmd_table().remove(cb_a as usize);

    destroy_pool(dev_a, 0x111, std::ptr::null());
    destroy_dev_a(dev_a, std::ptr::null());
    assert!(get_device(dev_a as usize).is_none());
    assert!(get_device(dev_b as usize).is_some());
    bind_pipe_b(cb_b, 0, 999);
    assert_eq!(DEV_B_PIPE_CALLS.load(Ordering::Relaxed), 2);
    bind_pipe_b(cb_b, 0, 1000);
    assert_eq!(DEV_B_PIPE_CALLS.load(Ordering::Relaxed), 3);

    destroy_dev_b(dev_b, std::ptr::null());
}

#[test]
fn transient_gating_cached_format_probe_safe_defaults_and_opt_in_strip() {
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    MOCK_FAIL_LAZY_ALLOC.store(false, Ordering::Relaxed);
    MOCK_IMG_MEM_TYPE_BITS.store(0b111, Ordering::Relaxed);
    MOCK_FORMAT_PROBE_CALLS.store(0, Ordering::Relaxed);
    MOCK_FORMAT_PROBE_RC.store(0, Ordering::Relaxed);
    MOCK_FORMAT_MAX_W.store(8192, Ordering::Relaxed);
    MOCK_FORMAT_SAMPLES.store(0xF, Ordering::Relaxed);

    let dev = 0xCC00_0003usize as *mut c_void;
    let create_img: extern "C" fn(*mut c_void, *const VkImageCreateInfo, *const c_void, *mut u64) -> i32 =
        hook_fn(b"vkCreateImage", mock_create_image as *const (), dev);
    let destroy_img: extern "C" fn(*mut c_void, u64, *const c_void) =
        hook_fn(b"vkDestroyImage", mock_destroy_image as *const (), dev);
    let create_view: extern "C" fn(*mut c_void, *const c_void, *const c_void, *mut u64) -> i32 =
        hook_fn(b"vkCreateImageView", mock_create_image_view as *const (), dev);
    let get_reqs: extern "C" fn(*mut c_void, u64, *mut VkMemoryRequirements) =
        hook_fn(b"vkGetImageMemoryRequirements", mock_get_img_reqs as *const (), dev);
    let get_dev_reqs: extern "C" fn(*mut c_void, *const VkDeviceImageMemoryRequirements, *mut VkMemoryRequirements2) =
        hook_fn(b"vkGetDeviceImageMemoryRequirements", mock_get_dev_img_reqs as *const (), dev);
    let alloc_mem: extern "C" fn(*mut c_void, *const VkMemoryAllocateInfo, *const c_void, *mut u64) -> i32 =
        hook_fn(b"vkAllocateMemory", mock_alloc_mem as *const (), dev);
    let alloc_cbs: extern "C" fn(*mut c_void, *const c_void, *mut *mut c_void) -> i32 =
        hook_fn(b"vkAllocateCommandBuffers", mock_alloc_cbs as *const (), dev);
    let copy_img: extern "C" fn(*mut c_void, u64, i32, u64, i32, u32, *const c_void) =
        hook_fn(b"vkCmdCopyImage", mock_copy_image as *const (), dev);
    let destroy_dev: extern "C" fn(*mut c_void, *const c_void) =
        hook_fn(b"vkDestroyDevice", mock_destroy_device as *const (), dev);

    let d = get_or_create_device(dev as usize);
    d.physical_device.store(0x1234, Ordering::Release);
    d.format_probe_fn.store(mock_format_probe as *const () as usize, Ordering::Release);
    d.supports_view_usage_ci.store(true, Ordering::Release);
    let gib = 1u64 << 30;
    let mib = 1u64 << 20;

    // M2: With current `hk` (no LAZILY_ALLOCATED memory type -> lazy_mask == 0),
    // promotion MUST NOT touch even pure MSAA4 attachments!
    d.set_mem_catalog(MemoryTypeCatalog::from_types_and_heaps(
        &[(VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, 0)],
        &[16 * gib],
    ));
    let pure_ci = msaa4_ci(VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT);
    let mut img0 = 0u64;
    assert_eq!(create_img(dev, &pure_ci, std::ptr::null(), &mut img0), VK_SUCCESS);
    assert_eq!(MOCK_LAST_IMAGE_USAGE.load(Ordering::Relaxed), VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT);
    assert_eq!(MOCK_FORMAT_PROBE_CALLS.load(Ordering::Relaxed), 0);
    destroy_img(dev, img0, std::ptr::null());

    // Now configure a driver exposing type 0 = DEVICE_LOCAL, type 1 = HOST_VISIBLE|DEVICE_LOCAL,
    // type 2 = DEVICE_LOCAL|LAZILY_ALLOCATED (heap 1 = 256 MiB).
    d.set_mem_catalog(MemoryTypeCatalog::from_types_and_heaps(
        &[
            (VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0),
            (VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, 0),
            (VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_LAZILY_ALLOCATED_BIT, 1),
        ],
        &[8 * gib, 256 * mib],
    ));
    d.strip_transfer_override.store(false, Ordering::Relaxed);

    // M1: Default mode does NOT strip transfer bits (0x13 stays 0x13)!
    let xfer_ci = msaa4_ci(
        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT
            | VK_IMAGE_USAGE_TRANSFER_SRC_BIT
            | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
    );
    let mut img_xfer = 0u64;
    assert_eq!(create_img(dev, &xfer_ci, std::ptr::null(), &mut img_xfer), VK_SUCCESS);
    assert_eq!(MOCK_LAST_IMAGE_USAGE.load(Ordering::Relaxed), xfer_ci.usage);
    destroy_img(dev, img_xfer, std::ptr::null());

    // Pure MSAA4 color attachment promotes in default mode, probing format limits ONCE
    // and sharing the exact cached decision across GetDeviceImageMemoryRequirements & CreateImage!
    let dev_req_in = VkDeviceImageMemoryRequirements {
        s_type: 1_000_413_003, p_next: std::ptr::null(), p_create_info: &pure_ci, plane_aspect: 0,
    };
    let mut reqs2 = VkMemoryRequirements2 {
        s_type: 1_000_146_003, p_next: std::ptr::null_mut(), memory_requirements: VkMemoryRequirements::default(),
    };
    get_dev_reqs(dev, &dev_req_in, &mut reqs2);
    assert_eq!(
        MOCK_LAST_IMAGE_USAGE.load(Ordering::Relaxed),
        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT
    );
    assert_eq!(MOCK_FORMAT_PROBE_CALLS.load(Ordering::Relaxed), 1);

    let mut img = 0u64;
    assert_eq!(create_img(dev, &pure_ci, std::ptr::null(), &mut img), VK_SUCCESS);
    assert_eq!(
        MOCK_LAST_IMAGE_USAGE.load(Ordering::Relaxed),
        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT
    );
    // Cached — no second probe!
    assert_eq!(MOCK_FORMAT_PROBE_CALLS.load(Ordering::Relaxed), 1);

    // M3: Oversized extent exceeding cached max_extent is NOT promoted.
    let mut huge_ci = pure_ci;
    huge_ci.extent.width = 16384;
    let mut img_huge = 0u64;
    assert_eq!(create_img(dev, &huge_ci, std::ptr::null(), &mut img_huge), VK_SUCCESS);
    assert_eq!(MOCK_LAST_IMAGE_USAGE.load(Ordering::Relaxed), VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT);
    destroy_img(dev, img_huge, std::ptr::null());

    // M3: Format unsupported by vkGetPhysicalDeviceImageFormatProperties is NOT promoted.
    MOCK_FORMAT_PROBE_RC.store((-11i32) as u32, Ordering::Relaxed);
    let mut bad_fmt_ci = pure_ci;
    bad_fmt_ci.format = 999;
    let mut img_bad = 0u64;
    assert_eq!(create_img(dev, &bad_fmt_ci, std::ptr::null(), &mut img_bad), VK_SUCCESS);
    assert_eq!(MOCK_LAST_IMAGE_USAGE.load(Ordering::Relaxed), VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT);
    destroy_img(dev, img_bad, std::ptr::null());
    MOCK_FORMAT_PROBE_RC.store(0, Ordering::Relaxed);

    // Dedicated allocation on non-HOST_VISIBLE type 0 -> upgrades to lazy type 2!
    let mut reqs = VkMemoryRequirements::default();
    get_reqs(dev, img, &mut reqs);
    let dai = VkMemoryDedicatedAllocateInfo {
        s_type: VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO,
        p_next: std::ptr::null(),
        image: img,
        buffer: 0,
    };
    let ai_dev = VkMemoryAllocateInfo {
        s_type: 5,
        p_next: &dai as *const _ as *const c_void,
        allocation_size: reqs.size,
        memory_type_index: 0,
    };
    let mut mem = 0u64;
    assert_eq!(alloc_mem(dev, &ai_dev, std::ptr::null(), &mut mem), VK_SUCCESS);
    assert_eq!(MOCK_LAST_MEM_TYPE.load(Ordering::Relaxed), 2);

    // M4: Dedicated allocation on HOST_VISIBLE type 1 MUST NOT redirect to lazy type 2!
    let ai_host = VkMemoryAllocateInfo { memory_type_index: 1, ..ai_dev };
    assert_eq!(alloc_mem(dev, &ai_host, std::ptr::null(), &mut mem), VK_SUCCESS);
    assert_eq!(MOCK_LAST_MEM_TYPE.load(Ordering::Relaxed), 1);

    // Minor 5: Allocation exceeding lazy heap size (256 MiB) MUST NOT redirect!
    let ai_big = VkMemoryAllocateInfo { allocation_size: 512 * mib, ..ai_dev };
    assert_eq!(alloc_mem(dev, &ai_big, std::ptr::null(), &mut mem), VK_SUCCESS);
    assert_eq!(MOCK_LAST_MEM_TYPE.load(Ordering::Relaxed), 0);

    // Minor 4: On a default non-stripped promoted image, vkCreateImageView chains
    // `VkImageViewUsageCreateInfo { usage: orig_usage }` so imageless framebuffers
    // checking exact inherited usage (`VUID-VkRenderPassBeginInfo-framebuffer-04627`)
    // still see `COLOR_ATTACHMENT_BIT` while the `VkImage` keeps `TRANSIENT`.
    let mut pure_view_ci = VkImageViewCreateInfoRaw([0u8; 80]);
    pure_view_ci.0[24..32].copy_from_slice(&img.to_ne_bytes());
    let mut pure_view = 0u64;
    MOCK_LAST_VIEW_USAGE.store(0, Ordering::Relaxed);
    assert_eq!(
        create_view(
            dev,
            (&pure_view_ci as *const _) as *const c_void,
            std::ptr::null(),
            &mut pure_view
        ),
        VK_SUCCESS
    );
    assert_eq!(
        MOCK_LAST_VIEW_USAGE.load(Ordering::Relaxed),
        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT
    );

    // Opt-in strip-transfer mode: sanitizes view usage & per-device transfer guard disarms unseen formats!
    d.strip_transfer_override.store(true, Ordering::Relaxed);
    let mut img_opt = 0u64;
    assert_eq!(create_img(dev, &xfer_ci, std::ptr::null(), &mut img_opt), VK_SUCCESS);
    assert_eq!(
        MOCK_LAST_IMAGE_USAGE.load(Ordering::Relaxed),
        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT
    );

    let vu = VkImageViewUsageCreateInfo {
        s_type: VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO,
        p_next: std::ptr::null(),
        usage: VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
    };
    let mut view_ci = VkImageViewCreateInfoRaw([0u8; 80]);
    let vu_ptr = (&vu as *const _) as usize;
    view_ci.0[8..16].copy_from_slice(&vu_ptr.to_ne_bytes());
    view_ci.0[24..32].copy_from_slice(&img_opt.to_ne_bytes());
    let mut view = 0u64;
    assert_eq!(
        create_view(dev, (&view_ci as *const _) as *const c_void, std::ptr::null(), &mut view),
        VK_SUCCESS
    );
    assert_eq!(
        MOCK_LAST_VIEW_USAGE.load(Ordering::Relaxed),
        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT
    );

    let cb_ai = MockAllocateInfo { s_type: 40, p_next: std::ptr::null(), command_pool: 0x333, level: 0, count: 1 };
    let mut cb = std::ptr::null_mut();
    assert_eq!(alloc_cbs(dev, &cb_ai as *const _ as *const c_void, &mut cb), VK_SUCCESS);
    let before = STATS.transient_transfer_warnings.load(Ordering::Relaxed);
    copy_img(cb, img_opt, 6, img_opt, 7, 0, std::ptr::null());
    assert_eq!(STATS.transient_transfer_warnings.load(Ordering::Relaxed), before + 1);
    assert!(d.transfer_strip_disarmed.load(Ordering::Relaxed));

    // Unseen depth 0x23 format sees per-device disarm and keeps original usage; pure 0x20 still promotes!
    let depth_xfer = msaa4_ci(
        VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT
            | VK_IMAGE_USAGE_TRANSFER_SRC_BIT
            | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
    );
    let mut img_dx = 0u64;
    assert_eq!(create_img(dev, &depth_xfer, std::ptr::null(), &mut img_dx), VK_SUCCESS);
    assert_eq!(MOCK_LAST_IMAGE_USAGE.load(Ordering::Relaxed), depth_xfer.usage);

    let depth_pure = msaa4_ci(VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT);
    let mut img_dp = 0u64;
    assert_eq!(create_img(dev, &depth_pure, std::ptr::null(), &mut img_dp), VK_SUCCESS);
    assert_eq!(
        MOCK_LAST_IMAGE_USAGE.load(Ordering::Relaxed),
        VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT
    );

    // Sampled MSAA image NEVER promotes.
    let sampled = msaa4_ci(VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
    let mut img_s = 0u64;
    assert_eq!(create_img(dev, &sampled, std::ptr::null(), &mut img_s), VK_SUCCESS);
    assert_eq!(MOCK_LAST_IMAGE_USAGE.load(Ordering::Relaxed), sampled.usage);

    destroy_img(dev, img, std::ptr::null());
    destroy_img(dev, img_opt, std::ptr::null());
    destroy_img(dev, img_dx, std::ptr::null());
    destroy_img(dev, img_dp, std::ptr::null());
    destroy_img(dev, img_s, std::ptr::null());
    destroy_dev(dev, std::ptr::null());
}

#[test]
fn transient_only_mode_tracks_cbs_for_transfer_guard() {
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dev = 0xEE00_0005usize as *mut c_void;
    let hook_tr = |name: &[u8], host: *const ()| -> usize {
        hook_with_flags(name, host as *mut c_void, dev, false, true)
            .expect("transient-only mode must hook this command") as usize
    };
    assert!(hook_with_flags(
        b"vkCmdBindPipeline",
        mock_bind_pipeline_a as *const () as *mut c_void,
        dev,
        false,
        true
    )
    .is_none());

    // SAFETY: mock matches `vkCreateImage` signature.
    let create_img: extern "C" fn(*mut c_void, *const VkImageCreateInfo, *const c_void, *mut u64) -> i32 =
        unsafe { as_fn(hook_tr(b"vkCreateImage", mock_create_image as *const ())).unwrap() };
    // SAFETY: mock matches `vkDestroyImage` signature.
    let destroy_img: extern "C" fn(*mut c_void, u64, *const c_void) =
        unsafe { as_fn(hook_tr(b"vkDestroyImage", mock_destroy_image as *const ())).unwrap() };
    // SAFETY: mock matches `vkAllocateCommandBuffers` signature.
    let alloc_cbs: extern "C" fn(*mut c_void, *const c_void, *mut *mut c_void) -> i32 =
        unsafe { as_fn(hook_tr(b"vkAllocateCommandBuffers", mock_alloc_cbs as *const ())).unwrap() };
    // SAFETY: mock matches `vkCmdCopyImage` signature.
    let copy_img: extern "C" fn(*mut c_void, u64, i32, u64, i32, u32, *const c_void) =
        unsafe { as_fn(hook_tr(b"vkCmdCopyImage", mock_copy_image as *const ())).unwrap() };
    // SAFETY: mock matches `vkDestroyDevice` signature.
    let destroy_dev: extern "C" fn(*mut c_void, *const c_void) =
        unsafe { as_fn(hook_tr(b"vkDestroyDevice", mock_destroy_device as *const ())).unwrap() };

    let d = get_or_create_device(dev as usize);
    d.physical_device.store(0x5678, Ordering::Release);
    d.format_probe_fn.store(mock_format_probe as *const () as usize, Ordering::Release);
    d.set_mem_catalog(MemoryTypeCatalog::from_types_and_heaps(
        &[
            (VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0),
            (VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_LAZILY_ALLOCATED_BIT, 0),
        ],
        &[4u64 << 30],
    ));
    d.strip_transfer_override.store(true, Ordering::Relaxed);
    MOCK_FORMAT_PROBE_RC.store(0, Ordering::Relaxed);

    let xfer = msaa4_ci(VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
    let mut img = 0u64;
    assert_eq!(create_img(dev, &xfer, std::ptr::null(), &mut img), VK_SUCCESS);

    let cb_ai = MockAllocateInfo { s_type: 40, p_next: std::ptr::null(), command_pool: 0x555, level: 0, count: 1 };
    let mut cb = std::ptr::null_mut();
    assert_eq!(alloc_cbs(dev, &cb_ai as *const _ as *const c_void, &mut cb), VK_SUCCESS);

    let before = STATS.transient_transfer_warnings.load(Ordering::Relaxed);
    copy_img(cb, img, 6, img, 7, 0, std::ptr::null());
    assert_eq!(STATS.transient_transfer_warnings.load(Ordering::Relaxed), before + 1);
    assert!(d.transfer_strip_disarmed.load(Ordering::Relaxed));

    destroy_img(dev, img, std::ptr::null());
    destroy_dev(dev, std::ptr::null());
}

/// When `device_created` confirms `lazy_mask == 0` (current Mesa `hk`) and
/// state elision is off (the default), `vkGetDeviceProcAddr` must skip hooking
/// image, memory, command-buffer, and transfer commands on that device while
/// keeping `vkDestroyDevice` hooked for leak-free teardown.
#[test]
fn non_lazy_device_skips_transient_hooks_at_device_lookup() {
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dev = 0xEE00_0006usize as *mut c_void;
    let d = get_or_create_device(dev as usize);
    d.set_mem_catalog(MemoryTypeCatalog::from_types_and_heaps(
        &[(VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, 0)],
        &[16u64 << 30],
    ));
    d.mem_catalog_known.store(true, Ordering::Release);

    let dummy = mock_create_image as *const () as *mut c_void;
    assert!(hook_with_flags(b"vkCreateImage", dummy, dev, false, true).is_none());
    assert!(hook_with_flags(b"vkDestroyImage", dummy, dev, false, true).is_none());
    assert!(hook_with_flags(b"vkCreateImageView", dummy, dev, false, true).is_none());
    assert!(hook_with_flags(b"vkAllocateMemory", dummy, dev, false, true).is_none());
    assert!(hook_with_flags(b"vkCmdCopyImage", dummy, dev, false, true).is_none());
    assert!(hook_with_flags(b"vkAllocateCommandBuffers", dummy, dev, false, true).is_none());
    // `vkDestroyDevice` stays hooked to remove `DeviceState`.
    let destroy_p = hook_with_flags(
        b"vkDestroyDevice",
        mock_destroy_device as *const () as *mut c_void,
        dev,
        false,
        true,
    )
    .expect("vkDestroyDevice must stay hooked");
    // SAFETY: `destroy_p` is the layer's `vkDestroyDevice` wrapper matching this signature.
    let destroy_dev: extern "C" fn(*mut c_void, *const c_void) =
        unsafe { as_fn(destroy_p as usize).unwrap() };
    destroy_dev(dev, std::ptr::null());
    assert!(get_device(dev as usize).is_none());
}

/// Deterministic correctness test for cache-miss and multithreaded paths
/// (always runs in `cargo test`, free of wall-clock timing flakes):
/// - 8T parallel recording over 64 pipelines (>32 per-CB cache capacity -> `RwLock` misses)
/// - 1T alternating between two CBs colliding on the exact same TLS slot (shard-mutex misses)
/// - Interleaved `vkDestroyPipeline` epoch bumps forcing safe re-bind without stale elision.
#[test]
fn multithreaded_and_cache_miss_paths_correctness() {
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    GLOBAL_ELISION_DISABLED.store(0, Ordering::Relaxed);
    DEV_A_PIPE_CALLS.store(0, Ordering::Relaxed);
    let dev = 0xDD00_0005usize as *mut c_void;

    let alloc_cbs: extern "C" fn(*mut c_void, *const c_void, *mut *mut c_void) -> i32 =
        hook_fn(b"vkAllocateCommandBuffers", mock_alloc_cbs as *const (), dev);
    let begin_cb: extern "C" fn(*mut c_void, *const c_void) -> i32 =
        hook_fn(b"vkBeginCommandBuffer", mock_begin_cb as *const (), dev);
    let create_pipes: extern "C" fn(*mut c_void, u64, u32, *const c_void, *const c_void, *mut u64) -> i32 =
        hook_fn(b"vkCreateGraphicsPipelines", mock_create_gfx_pipes as *const (), dev);
    let destroy_pipe: extern "C" fn(*mut c_void, u64, *const c_void) =
        hook_fn(b"vkDestroyPipeline", mock_destroy_pipe as *const (), dev);
    let bind_pipe: extern "C" fn(*mut c_void, i32, u64) =
        hook_fn(b"vkCmdBindPipeline", mock_bind_pipeline_a as *const (), dev);
    let destroy_dev: extern "C" fn(*mut c_void, *const c_void) =
        hook_fn(b"vkDestroyDevice", mock_destroy_device as *const (), dev);

    let dyn_states = [0i32, 1i32];
    let dyn_info = MockDynStateInfo {
        s_type: 27, p_next: std::ptr::null(), flags: 0, dyn_count: 2, p_dyn_states: dyn_states.as_ptr(),
    };
    let cis = [MockGraphicsPipelineCI::with_dyn_state(&dyn_info); 64];
    let mut pipes = [0u64; 64];
    assert_eq!(
        create_pipes(dev, 0, 64, cis.as_ptr() as *const c_void, std::ptr::null(), pipes.as_mut_ptr()),
        VK_SUCCESS
    );

    // 1. 8T parallel recording cycling 64 pipelines (>32-entry per-CB cache).
    let cb_ai = MockAllocateInfo {
        s_type: 40, p_next: std::ptr::null(), command_pool: 0x555, level: 0, count: 16,
    };
    let mut cbs = [std::ptr::null_mut(); 16];
    assert_eq!(alloc_cbs(dev, &cb_ai as *const _ as *const c_void, cbs.as_mut_ptr()), VK_SUCCESS);
    for &cb in &cbs {
        assert_eq!(begin_cb(cb, std::ptr::null()), VK_SUCCESS);
    }

    let mt_addrs: [usize; 8] = std::array::from_fn(|i| cbs[i] as usize);
    std::thread::scope(|s| {
        for &addr in &mt_addrs {
            s.spawn(move || {
                let cb = addr as *mut c_void;
                for i in 0..128usize {
                    let p = pipes[i & 63];
                    bind_pipe(cb, 0, p);
                    bind_pipe(cb, 0, p); // duplicate immediately after must elide
                }
            });
        }
    });
    // 8 threads * 128 distinct switches = 1024 forwarded calls (1024 duplicates elided).
    assert_eq!(DEV_A_PIPE_CALLS.load(Ordering::Relaxed), 8 * 128);

    // 2. Find two distinct CBs colliding on the exact same TLS slot and alternate.
    let (cb_x, cb_y) = {
        let mut pair = None;
        'outer: for i in 0..cbs.len() {
            for j in (i + 1)..cbs.len() {
                if tls_slot_idx(cbs[i] as usize) == tls_slot_idx(cbs[j] as usize) {
                    pair = Some((cbs[i], cbs[j]));
                    break 'outer;
                }
            }
        }
        pair.expect("16 CBs must have at least one pigeonhole collision across 4 TLS slots")
    };
    assert_eq!(begin_cb(cb_x, std::ptr::null()), VK_SUCCESS);
    assert_eq!(begin_cb(cb_y, std::ptr::null()), VK_SUCCESS);
    let before = DEV_A_PIPE_CALLS.load(Ordering::Relaxed);
    for _ in 0..16 {
        bind_pipe(cb_x, 0, pipes[0]);
        bind_pipe(cb_y, 0, pipes[1]);
    }
    // Each CB binds its pipeline once and elides the remaining 15 repeats despite TLS thrashing!
    assert_eq!(DEV_A_PIPE_CALLS.load(Ordering::Relaxed), before + 2);

    // 3. Interleaved `vkDestroyPipeline` bumps epoch and prevents stale elision.
    let before_destroy = DEV_A_PIPE_CALLS.load(Ordering::Relaxed);
    destroy_pipe(dev, pipes[0], std::ptr::null());
    bind_pipe(cb_x, 0, pipes[0]); // handle reused after destroy MUST NOT elide!
    assert_eq!(DEV_A_PIPE_CALLS.load(Ordering::Relaxed), before_destroy + 1);

    destroy_dev(dev, std::ptr::null());
}

/// Opt-in contrasting worst-case microbenchmark suite (`agent-guidelines#27` gate).
///
/// Marked `#[ignore]` so wall-clock latency never flakes ordinary `cargo test`
/// runs on busy build hosts. Run explicitly in release mode with:
/// `cargo test --release -p cordial-runtime --lib vulkan_tbdr::tests::contrasting_worst_case_microbenchmark_suite -- --ignored --nocapture`
#[test]
#[ignore]
fn contrasting_worst_case_microbenchmark_suite() {
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    GLOBAL_ELISION_DISABLED.store(0, Ordering::Relaxed);
    let dev = 0xDD00_0004usize as *mut c_void;

    let alloc_cbs: extern "C" fn(*mut c_void, *const c_void, *mut *mut c_void) -> i32 =
        hook_fn(b"vkAllocateCommandBuffers", mock_alloc_cbs as *const (), dev);
    let begin_cb: extern "C" fn(*mut c_void, *const c_void) -> i32 =
        hook_fn(b"vkBeginCommandBuffer", mock_begin_cb as *const (), dev);
    let create_pipes: extern "C" fn(*mut c_void, u64, u32, *const c_void, *const c_void, *mut u64) -> i32 =
        hook_fn(b"vkCreateGraphicsPipelines", mock_create_gfx_pipes as *const (), dev);
    let destroy_pipe: extern "C" fn(*mut c_void, u64, *const c_void) =
        hook_fn(b"vkDestroyPipeline", mock_destroy_pipe as *const (), dev);
    let bind_pipe: extern "C" fn(*mut c_void, i32, u64) =
        hook_fn(b"vkCmdBindPipeline", mock_bind_pipeline_noop as *const (), dev);
    let set_vp: extern "C" fn(*mut c_void, u32, u32, *const c_void) =
        hook_fn(b"vkCmdSetViewport", mock_set_vp_noop as *const (), dev);
    let set_sc: extern "C" fn(*mut c_void, u32, u32, *const c_void) =
        hook_fn(b"vkCmdSetScissor", mock_set_sc_noop as *const (), dev);
    let bind_ib: extern "C" fn(*mut c_void, u64, u64, i32) =
        hook_fn(b"vkCmdBindIndexBuffer", mock_bind_ib_noop as *const (), dev);
    let bind_vb: extern "C" fn(*mut c_void, u32, u32, *const u64, *const u64) =
        hook_fn(b"vkCmdBindVertexBuffers", mock_bind_vb_noop as *const (), dev);
    let bind_ds: extern "C" fn(*mut c_void, i32, u64, u32, u32, *const u64, u32, *const u32) =
        hook_fn(b"vkCmdBindDescriptorSets", mock_bind_ds_noop as *const (), dev);
    let push_pc: extern "C" fn(*mut c_void, u64, u32, u32, u32, *const c_void) =
        hook_fn(b"vkCmdPushConstants", mock_push_constants_noop as *const (), dev);
    let destroy_dev: extern "C" fn(*mut c_void, *const c_void) =
        hook_fn(b"vkDestroyDevice", mock_destroy_device as *const (), dev);

    // Register 64 real pipelines so both the <=32 cache-hit and >32 RwLock-miss paths are measured.
    let dyn_states = [0i32, 1i32];
    let dyn_info = MockDynStateInfo {
        s_type: 27, p_next: std::ptr::null(), flags: 0, dyn_count: 2, p_dyn_states: dyn_states.as_ptr(),
    };
    let cis = [MockGraphicsPipelineCI::with_dyn_state(&dyn_info); 64];
    let mut pipes = [0u64; 64];
    assert_eq!(
        create_pipes(dev, 0, 64, cis.as_ptr() as *const c_void, std::ptr::null(), pipes.as_mut_ptr()),
        VK_SUCCESS
    );

    const THREADS: usize = 8;
    const ITERS_1T: u64 = 50_000;
    const ITERS_8T: u64 = 30_000;

    let cb_ai = MockAllocateInfo {
        s_type: 40, p_next: std::ptr::null(), command_pool: 0x444, level: 0, count: 16,
    };
    let mut cbs = [std::ptr::null_mut(); 16];
    assert_eq!(alloc_cbs(dev, &cb_ai as *const _ as *const c_void, cbs.as_mut_ptr()), VK_SUCCESS);
    for &cb in &cbs {
        assert_eq!(begin_cb(cb, std::ptr::null()), VK_SUCCESS);
    }

    let cb0 = cbs[0];
    let mut vp = [0.0f32, 0.0, 1920.0, 1080.0, 0.0, 1.0];
    let mut sc = [0i32, 0, 1920, 1080];
    let mut vbs = [1u64, 2u64];
    let offs = [0u64, 64u64];
    let mut sets = [10u64];
    let mut dyn_offs = [0u32, 256u32];
    let pc_data = [1.0f32; 16];

    for &p in &pipes[..16] {
        bind_pipe(cb0, 0, p);
    }

    // 1. 1T unhooked baseline (7 calls/iter including push constants).
    let t0 = Instant::now();
    for i in 0..ITERS_1T {
        vp[0] = i as f32;
        sc[0] = i as i32;
        vbs[0] = i + 1;
        sets[0] = i + 100;
        dyn_offs[0] = (i as u32) * 16;
        mock_bind_pipeline_noop(cb0, 0, pipes[(i as usize) & 15]);
        mock_set_vp_noop(cb0, 0, 1, vp.as_ptr() as *const c_void);
        mock_set_sc_noop(cb0, 0, 1, sc.as_ptr() as *const c_void);
        mock_bind_ib_noop(cb0, i + 1, i * 4, 0);
        mock_bind_vb_noop(cb0, 0, 2, vbs.as_ptr(), offs.as_ptr());
        mock_bind_ds_noop(cb0, 0, 900, 0, 1, sets.as_ptr(), 2, dyn_offs.as_ptr());
        mock_push_constants_noop(cb0, 900, 0x11, 0, 64, pc_data.as_ptr() as *const c_void);
    }
    let base_1t_ns = t0.elapsed().as_nanos() as f64 / (ITERS_1T as f64 * 7.0);

    // 2. 1T worst case (16 pipelines in cache, 0% elision + push constants).
    let t1 = Instant::now();
    for i in 0..ITERS_1T {
        vp[0] = (i + 1) as f32;
        sc[0] = (i + 1) as i32;
        vbs[0] = i + 10;
        sets[0] = i + 200;
        dyn_offs[0] = ((i + 1) as u32) * 16;
        bind_pipe(cb0, 0, pipes[(i as usize) & 15]);
        set_vp(cb0, 0, 1, vp.as_ptr() as *const c_void);
        set_sc(cb0, 0, 1, sc.as_ptr() as *const c_void);
        bind_ib(cb0, i + 10_000, i * 4, 0);
        bind_vb(cb0, 0, 2, vbs.as_ptr(), offs.as_ptr());
        bind_ds(cb0, 0, 900, 0, 1, sets.as_ptr(), 2, dyn_offs.as_ptr());
        push_pc(cb0, 900, 0x11, 0, 64, pc_data.as_ptr() as *const c_void);
    }
    let worst_1t_ns = t1.elapsed().as_nanos() as f64 / (ITERS_1T as f64 * 7.0);

    // 3. Push-constant-only overhead test (never elidable).
    let t_pc = Instant::now();
    for _ in 0..ITERS_1T {
        push_pc(cb0, 900, 0x11, 0, 64, pc_data.as_ptr() as *const c_void);
    }
    let pc_only_ns = t_pc.elapsed().as_nanos() as f64 / ITERS_1T as f64;

    // 4. 1T best case: redundant binds (6/7 elided, push_pc forwarded).
    let t2 = Instant::now();
    for _ in 0..ITERS_1T {
        bind_pipe(cb0, 0, pipes[0]);
        set_vp(cb0, 0, 1, vp.as_ptr() as *const c_void);
        set_sc(cb0, 0, 1, sc.as_ptr() as *const c_void);
        bind_ib(cb0, 777_777, 0, 0);
        bind_vb(cb0, 0, 2, vbs.as_ptr(), offs.as_ptr());
        bind_ds(cb0, 0, 900, 0, 1, sets.as_ptr(), 2, dyn_offs.as_ptr());
        push_pc(cb0, 900, 0x11, 0, 64, pc_data.as_ptr() as *const c_void);
    }
    let elided_1t_ns = t2.elapsed().as_nanos() as f64 / (ITERS_1T as f64 * 7.0);

    let cb_addrs: [usize; THREADS] = std::array::from_fn(|t| cbs[t] as usize);

    // 5. 8T unhooked baseline (same thread spawn/join structure as hooked 8T runs).
    let t8_base = Instant::now();
    std::thread::scope(|s| {
        for &addr in &cb_addrs {
            s.spawn(move || {
                let cb = addr as *mut c_void;
                let mut lvp = [0.0f32, 0.0, 1920.0, 1080.0, 0.0, 1.0];
                let mut lsc = [0i32, 0, 1920, 1080];
                let mut lvbs = [1u64, 2u64];
                let loffs = [0u64, 64u64];
                let mut lsets = [10u64];
                let mut ldyn = [0u32, 256u32];
                let lpc = [1.0f32; 16];
                for i in 0..ITERS_8T {
                    lvp[0] = i as f32;
                    lsc[0] = i as i32;
                    lvbs[0] = i + 1;
                    lsets[0] = i + 100;
                    ldyn[0] = (i as u32) * 16;
                    mock_bind_pipeline_noop(cb, 0, pipes[(i as usize) & 15]);
                    mock_set_vp_noop(cb, 0, 1, lvp.as_ptr() as *const c_void);
                    mock_set_sc_noop(cb, 0, 1, lsc.as_ptr() as *const c_void);
                    mock_bind_ib_noop(cb, i + 1, i * 4, 0);
                    mock_bind_vb_noop(cb, 0, 2, lvbs.as_ptr(), loffs.as_ptr());
                    mock_bind_ds_noop(cb, 0, 900, 0, 1, lsets.as_ptr(), 2, ldyn.as_ptr());
                    mock_push_constants_noop(cb, 900, 0x11, 0, 64, lpc.as_ptr() as *const c_void);
                }
            });
        }
    });
    let mt8_base_ns = t8_base.elapsed().as_nanos() as f64 / (ITERS_8T as f64 * 7.0);

    // 6. 8T hooked worst case (16 pipelines — fits per-CB 32-entry cache).
    let t8_16 = Instant::now();
    std::thread::scope(|s| {
        for &addr in &cb_addrs {
            s.spawn(move || {
                let cb = addr as *mut c_void;
                let mut lvp = [0.0f32, 0.0, 1920.0, 1080.0, 0.0, 1.0];
                let mut lsc = [0i32, 0, 1920, 1080];
                let mut lvbs = [1u64, 2u64];
                let loffs = [0u64, 64u64];
                let mut lsets = [10u64];
                let mut ldyn = [0u32, 256u32];
                let lpc = [1.0f32; 16];
                for i in 0..ITERS_8T {
                    lvp[0] = i as f32;
                    lsc[0] = i as i32;
                    lvbs[0] = i + 1;
                    lsets[0] = i + 100;
                    ldyn[0] = (i as u32) * 16;
                    bind_pipe(cb, 0, pipes[(i as usize) & 15]);
                    set_vp(cb, 0, 1, lvp.as_ptr() as *const c_void);
                    set_sc(cb, 0, 1, lsc.as_ptr() as *const c_void);
                    bind_ib(cb, i + 1, i * 4, 0);
                    bind_vb(cb, 0, 2, lvbs.as_ptr(), loffs.as_ptr());
                    bind_ds(cb, 0, 900, 0, 1, lsets.as_ptr(), 2, ldyn.as_ptr());
                    push_pc(cb, 900, 0x11, 0, 64, lpc.as_ptr() as *const c_void);
                }
            });
        }
    });
    let mt8_16pipe_ns = t8_16.elapsed().as_nanos() as f64 / (ITERS_8T as f64 * 7.0);

    // 7. 8T hooked worst case (64 pipelines > 32-entry cache -> hits shared RwLock!).
    let t8_64 = Instant::now();
    std::thread::scope(|s| {
        for &addr in &cb_addrs {
            s.spawn(move || {
                let cb = addr as *mut c_void;
                let mut lvp = [0.0f32, 0.0, 1920.0, 1080.0, 0.0, 1.0];
                let mut lsc = [0i32, 0, 1920, 1080];
                let mut lvbs = [1u64, 2u64];
                let loffs = [0u64, 64u64];
                let mut lsets = [10u64];
                let mut ldyn = [0u32, 256u32];
                let lpc = [1.0f32; 16];
                for i in 0..ITERS_8T {
                    lvp[0] = i as f32;
                    lsc[0] = i as i32;
                    lvbs[0] = i + 1;
                    lsets[0] = i + 100;
                    ldyn[0] = (i as u32) * 16;
                    bind_pipe(cb, 0, pipes[(i as usize) & 63]);
                    set_vp(cb, 0, 1, lvp.as_ptr() as *const c_void);
                    set_sc(cb, 0, 1, lsc.as_ptr() as *const c_void);
                    bind_ib(cb, i + 1, i * 4, 0);
                    bind_vb(cb, 0, 2, lvbs.as_ptr(), loffs.as_ptr());
                    bind_ds(cb, 0, 900, 0, 1, lsets.as_ptr(), 2, ldyn.as_ptr());
                    push_pc(cb, 900, 0x11, 0, 64, lpc.as_ptr() as *const c_void);
                }
            });
        }
    });
    let mt8_64pipe_ns = t8_64.elapsed().as_nanos() as f64 / (ITERS_8T as f64 * 7.0);

    // 8. 1T TLS-slot collision thrash (two CBs hashing to the exact same TLS slot).
    let (cb_c0, cb_c1) = {
        let mut pair = None;
        'find: for i in 0..cbs.len() {
            for j in (i + 1)..cbs.len() {
                if tls_slot_idx(cbs[i] as usize) == tls_slot_idx(cbs[j] as usize) {
                    pair = Some((cbs[i], cbs[j]));
                    break 'find;
                }
            }
        }
        pair.unwrap()
    };
    let t_tls = Instant::now();
    for i in 0..ITERS_1T {
        let cb = if (i & 1) == 0 { cb_c0 } else { cb_c1 };
        bind_pipe(cb, 0, pipes[(i as usize) & 15]);
    }
    let tls_thrash_ns = t_tls.elapsed().as_nanos() as f64 / ITERS_1T as f64;

    // 9. 1T pipeline-destroy churn (periodic `vkDestroyPipeline` flushes per-CB cache).
    let t_churn = Instant::now();
    for i in 0..ITERS_1T {
        if (i & 63) == 0 {
            destroy_pipe(dev, 0x9999_0000 + i, std::ptr::null());
        }
        bind_pipe(cb0, 0, pipes[(i as usize) & 15]);
    }
    let destroy_churn_ns = t_churn.elapsed().as_nanos() as f64 / ITERS_1T as f64;

    println!(
        "[bench] vulkan_tbdr:\n  \
         1T_base={base_1t_ns:.1}ns 1T_worst_16pipe={worst_1t_ns:.1}ns (delta={:.1}ns) \
         1T_pc_only={pc_only_ns:.1}ns 1T_elided={elided_1t_ns:.1}ns\n  \
         8T_base={mt8_base_ns:.1}ns 8T_worst_16pipe={mt8_16pipe_ns:.1}ns \
         8T_worst_64pipe_rwlock={mt8_64pipe_ns:.1}ns\n  \
         1T_tls_slot_collision={tls_thrash_ns:.1}ns 1T_destroy_pipeline_churn={destroy_churn_ns:.1}ns",
        worst_1t_ns - base_1t_ns
    );

    destroy_dev(dev, std::ptr::null());
}
