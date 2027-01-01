//! Cordial Vulkan TBDR & Command-Buffer Interception Layer (`CORDIAL_VK_TBDR`).
//!
//! Pure Vulkan API layer interposed inside `cordial-runtime` (zero binary
//! patching of `libroblox.so`), compatible with `guest_vk.rs`'s LP64 layout
//! gate and multi-device sessions (GTK4 / WebView / Roblox).
//!
//! ## Active Optimizations
//! 1. **Per-`VkDevice` Dispatch Tables (`HashMap<VkDevice, Arc<DeviceState>>`):**
//!    Every `VkDevice` owns its own atomic dispatch table, pipeline/layout
//!    epochs, pipeline dynamic-state table, command-pool map, physical-device
//!    memory & image-format caches, and transient-image registry — cleaned up
//!    atomically on `vkDestroyDevice`. `INSTANCE_DISPATCH` is populated solely
//!    from `vkGetInstanceProcAddr` and never seeded with device pointers.
//! 2. **Per-`VkCommandBuffer` Redundant State-Bind Elision (`CORDIAL_VK_TBDR_STATE_ELISION=0`, opt-in):**
//!    Defaults OFF because Mesa `hk` already early-outs identical pipeline,
//!    viewport, scissor, vertex-buffer, and descriptor-set binds, leaving
//!    little headroom unless live A/B/B/A shows lower recording CPU time.
//!    When enabled (`CORDIAL_VK_TBDR_STATE_ELISION=1`), a 4-slot thread-local
//!    cache points directly at each command buffer's 64-byte-aligned
//!    [`CmdBufNode`] (avoiding the shard mutex and `Arc::clone` on TLS hits,
//!    and using a per-CB 32-entry pipeline dynamic-state cache to avoid shared
//!    `RwLock` reads across `<= 32` active pipelines). Elides strictly
//!    redundant `vkCmdBindPipeline`, `vkCmdSetViewport`/`vkCmdSetScissor`
//!    (`0,1`), `vkCmdBindIndexBuffer`, `vkCmdBindVertexBuffers`, and
//!    `vkCmdBindDescriptorSets`, failing closed automatically per device (or
//!    globally on instance lookup) if any unmodeled dynamic-state or binding
//!    extension command is resolved.
//! 3. **MSAA Transient + `LAZILY_ALLOCATED` Promotion (`CORDIAL_VK_TBDR_TRANSIENT=1`):**
//!    Strictly gated on `MemoryTypeCatalog::lazy_mask != 0`: when a device is
//!    created on a physical device exposing no `LAZILY_ALLOCATED` memory type
//!    (such as current `hk`), `vkGetDeviceProcAddr` skips installing all
//!    transient image, memory, command-buffer, and transfer hooks for that
//!    device (only `vkDestroyDevice` stays hooked to clean up `DeviceState`).
//!    On drivers with a `LAZILY_ALLOCATED` memory type, deterministically
//!    probes `vkGetPhysicalDeviceImageFormatProperties` once per
//!    `(format, samples, usage)` and shares that cached decision across
//!    `vkGetDeviceImageMemoryRequirements*` and `vkCreateImage`. By default
//!    (`CORDIAL_VK_TBDR_TRANSIENT_STRIP_TRANSFER=0`), only pure non-transfer
//!    MSAA attachments are promoted; stripping `TRANSFER_SRC|TRANSFER_DST`
//!    requires explicit opt-in (`CORDIAL_VK_TBDR_TRANSIENT_STRIP_TRANSFER=1`).
//!    Dedicated allocations only redirect when the original memory type is
//!    non-`HOST_VISIBLE` `DEVICE_LOCAL` and the lazy heap fits `allocationSize`.
//!
//! ## Intentionally Skipped (Empirically Proven No-Op / Unsafe on Roblox Traces)
//! - **`MAIN_3D_MSAA4` `STORE -> DONT_CARE` & `local_read` pass merging:**
//!   Across all 6 audited Roblox titles on M4 Max, Roblox already emits
//!   `STORE_OP_DONT_CARE` on MSAA4 color & depth, and bloom reads the half-res
//!   resolved HDR image before `FINAL_UI_COMP` (`0.0 MiB/f` gain).
//! - **SPIR-V `NoContraction` micro-pass:**
//!   0 user fragment `NoContraction` ops across 734 NIR dumps; compute `exact`
//!   ops guard Dekker/Kahan compensated products.

pub mod cmd_state;
pub mod transient;

#[cfg(test)]
mod tests;

use std::cell::{RefCell, UnsafeCell};
use std::collections::{HashMap, HashSet};
use std::ffi::{c_int, c_void};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};

use cmd_state::{
    vk_dynamic_state_bit, BindAction, CmdBufState, CmdStats, DYN_BLEND_CONSTANTS, DYN_CULL_MODE,
    DYN_DEPTH_BIAS, DYN_DEPTH_BIAS_ENABLE, DYN_DEPTH_BOUNDS, DYN_DEPTH_BOUNDS_TEST_ENABLE,
    DYN_DEPTH_COMPARE_OP, DYN_DEPTH_TEST_ENABLE, DYN_DEPTH_WRITE_ENABLE, DYN_FRONT_FACE,
    DYN_LINE_WIDTH, DYN_OTHER, DYN_PRIMITIVE_RESTART_ENABLE, DYN_PRIMITIVE_TOPOLOGY,
    DYN_RASTERIZER_DISCARD_ENABLE, DYN_SCISSOR_WITH_COUNT, DYN_STENCIL_COMPARE_MASK,
    DYN_STENCIL_OP, DYN_STENCIL_REFERENCE, DYN_STENCIL_TEST_ENABLE, DYN_STENCIL_WRITE_MASK,
    DYN_VIEWPORT_WITH_COUNT, VK_PIPELINE_BIND_POINT_COMPUTE, VK_PIPELINE_BIND_POINT_GRAPHICS,
};
use transient::{
    evaluate_transient_promotion, extract_dedicated_transient_image,
    inspect_image_view_usage_chain, pnext_has_image_view_usage, ImageViewUsageAction,
    MemoryTypeCatalog, TransientImageRecord, TransientPromotion, VkDeviceImageMemoryRequirements,
    VkExtent3D, VkImageCreateInfo, VkImageFormatProperties, VkImageMemoryRequirementsInfo2,
    VkImageViewCreateInfoHead, VkImageViewCreateInfoRaw, VkImageViewUsageCreateInfo,
    VkMemoryAllocateInfo, VkMemoryRequirements, VkMemoryRequirements2,
    VkPhysicalDeviceMemoryPropertiesRaw, VK_IMAGE_TILING_OPTIMAL, VK_IMAGE_TYPE_2D,
    VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO,
};

const VK_SUCCESS: i32 = 0;
const VK_ERROR_INITIALIZATION_FAILED: i32 = -3;

const VK_PIPELINE_CREATE_LIBRARY_BIT_KHR: u32 = 0x0000_0800;
const VK_STRUCTURE_TYPE_PIPELINE_LIBRARY_CREATE_INFO_KHR: i32 = 1_000_290_000;
const SIZEOF_GRAPHICS_PIPELINE_CREATE_INFO: usize = 144;

const CMD_SHARDS: usize = 64;
const PIPELINE_SHARDS: usize = 16;
const TLS_CB_SLOTS: usize = 4;
const STATS_PRESENT_INTERVAL: u64 = 300;

// Fail-closed category disable bitmask (M5).
const DISABLE_GFX_PIPELINE: u32 = 1 << 0;
const DISABLE_COMPUTE_PIPELINE: u32 = 1 << 1;
const DISABLE_VIEWPORT: u32 = 1 << 2;
const DISABLE_SCISSOR: u32 = 1 << 3;
const DISABLE_VB: u32 = 1 << 4;
const DISABLE_IB: u32 = 1 << 5;
const DISABLE_DESC: u32 = 1 << 6;
const DISABLE_ALL_ELISION: u32 = DISABLE_GFX_PIPELINE
    | DISABLE_COMPUTE_PIPELINE
    | DISABLE_VIEWPORT
    | DISABLE_SCISSOR
    | DISABLE_VB
    | DISABLE_IB
    | DISABLE_DESC;

unsafe extern "C" {
    fn atexit(cb: extern "C" fn()) -> c_int;
}

// ------------------------------------------------------------------ config

fn parse_default_on(val: Option<&str>) -> bool {
    !matches!(
        val.map(str::trim),
        Some(s) if s == "0"
            || s.eq_ignore_ascii_case("off")
            || s.eq_ignore_ascii_case("false")
            || s.eq_ignore_ascii_case("no")
    )
}

fn parse_default_off(val: Option<&str>) -> bool {
    matches!(
        val.map(str::trim),
        Some(s) if s == "1"
            || s.eq_ignore_ascii_case("on")
            || s.eq_ignore_ascii_case("true")
            || s.eq_ignore_ascii_case("yes")
    )
}

fn parse_state_elision_env(master: Option<&str>, flag: Option<&str>) -> bool {
    parse_default_on(master) && parse_default_off(flag)
}

/// Master enable (`CORDIAL_VK_TBDR`, default `1`).
pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| parse_default_on(std::env::var("CORDIAL_VK_TBDR").ok().as_deref()))
}

/// Per-command-buffer redundant state-bind elision (`CORDIAL_VK_TBDR_STATE_ELISION`, default `0`).
///
/// Opt-in until M4 Max A/B/B/A demonstrates lower recording CPU time: Mesa `hk`
/// already early-outs identical pipeline, viewport, scissor, vertex-buffer, and
/// descriptor-set binds, so enabling this unmeasured risks net CPU overhead.
pub fn state_elision_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        parse_state_elision_env(
            std::env::var("CORDIAL_VK_TBDR").ok().as_deref(),
            std::env::var("CORDIAL_VK_TBDR_STATE_ELISION")
                .ok()
                .as_deref(),
        )
    })
}

/// MSAA transient + `LAZILY_ALLOCATED` promotion (`CORDIAL_VK_TBDR_TRANSIENT`, default `1`).
/// Automatically no-ops when the physical device exposes `lazy_mask == 0`.
pub fn transient_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        enabled()
            && parse_default_on(std::env::var("CORDIAL_VK_TBDR_TRANSIENT").ok().as_deref())
    })
}

/// Explicit opt-in to strip `TRANSFER_SRC | TRANSFER_DST` on non-sampled MSAA
/// attachments when promoting to `TRANSIENT_ATTACHMENT_BIT`
/// (`CORDIAL_VK_TBDR_TRANSIENT_STRIP_TRANSFER`, default `0`).
pub fn transient_strip_transfer_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        transient_enabled()
            && parse_default_off(
                std::env::var("CORDIAL_VK_TBDR_TRANSIENT_STRIP_TRANSFER")
                    .ok()
                    .as_deref(),
            )
    })
}

/// Periodic / exit stats dump (`CORDIAL_VK_TBDR_STATS`, default `0`).
pub fn stats_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| parse_default_off(std::env::var("CORDIAL_VK_TBDR_STATS").ok().as_deref()))
}

fn ensure_atexit_registered() {
    static REGISTERED: AtomicBool = AtomicBool::new(false);
    if stats_enabled() && !REGISTERED.swap(true, Ordering::Relaxed) {
        // SAFETY: `atexit_dump_stats` is a plain `extern "C" fn()` reading only static atomics.
        unsafe {
            atexit(atexit_dump_stats);
        }
    }
}

extern "C" fn atexit_dump_stats() {
    dump_stats("exit");
}

// ------------------------------------------------------------------ stats

struct TbdrStats {
    pipeline_calls: AtomicU64,
    pipeline_elided: AtomicU64,
    viewport_calls: AtomicU64,
    viewport_elided: AtomicU64,
    scissor_calls: AtomicU64,
    scissor_elided: AtomicU64,
    index_buf_calls: AtomicU64,
    index_buf_elided: AtomicU64,
    vertex_buf_calls: AtomicU64,
    vertex_buf_elided: AtomicU64,
    desc_set_calls: AtomicU64,
    desc_set_elided: AtomicU64,
    transient_images_promoted: AtomicU64,
    transient_images_stripped_transfer: AtomicU64,
    transient_transfer_warnings: AtomicU64,
    lazy_memory_allocs: AtomicU64,
    lazy_memory_bytes: AtomicU64,
    lazy_alloc_fallbacks: AtomicU64,
    presents: AtomicU64,
}

impl TbdrStats {
    const fn new() -> Self {
        Self {
            pipeline_calls: AtomicU64::new(0),
            pipeline_elided: AtomicU64::new(0),
            viewport_calls: AtomicU64::new(0),
            viewport_elided: AtomicU64::new(0),
            scissor_calls: AtomicU64::new(0),
            scissor_elided: AtomicU64::new(0),
            index_buf_calls: AtomicU64::new(0),
            index_buf_elided: AtomicU64::new(0),
            vertex_buf_calls: AtomicU64::new(0),
            vertex_buf_elided: AtomicU64::new(0),
            desc_set_calls: AtomicU64::new(0),
            desc_set_elided: AtomicU64::new(0),
            transient_images_promoted: AtomicU64::new(0),
            transient_images_stripped_transfer: AtomicU64::new(0),
            transient_transfer_warnings: AtomicU64::new(0),
            lazy_memory_allocs: AtomicU64::new(0),
            lazy_memory_bytes: AtomicU64::new(0),
            lazy_alloc_fallbacks: AtomicU64::new(0),
            presents: AtomicU64::new(0),
        }
    }

    #[inline]
    fn merge_cmd(&self, s: CmdStats) {
        if s.pipeline_calls != 0 {
            self.pipeline_calls.fetch_add(s.pipeline_calls, Ordering::Relaxed);
            self.pipeline_elided.fetch_add(s.pipeline_elided, Ordering::Relaxed);
        }
        if s.viewport_calls != 0 {
            self.viewport_calls.fetch_add(s.viewport_calls, Ordering::Relaxed);
            self.viewport_elided.fetch_add(s.viewport_elided, Ordering::Relaxed);
        }
        if s.scissor_calls != 0 {
            self.scissor_calls.fetch_add(s.scissor_calls, Ordering::Relaxed);
            self.scissor_elided.fetch_add(s.scissor_elided, Ordering::Relaxed);
        }
        if s.index_buf_calls != 0 {
            self.index_buf_calls.fetch_add(s.index_buf_calls, Ordering::Relaxed);
            self.index_buf_elided.fetch_add(s.index_buf_elided, Ordering::Relaxed);
        }
        if s.vertex_buf_calls != 0 {
            self.vertex_buf_calls.fetch_add(s.vertex_buf_calls, Ordering::Relaxed);
            self.vertex_buf_elided.fetch_add(s.vertex_buf_elided, Ordering::Relaxed);
        }
        if s.desc_set_calls != 0 {
            self.desc_set_calls.fetch_add(s.desc_set_calls, Ordering::Relaxed);
            self.desc_set_elided.fetch_add(s.desc_set_elided, Ordering::Relaxed);
        }
    }
}

static STATS: TbdrStats = TbdrStats::new();

/// Number of live promoted transient `VkImage`s across all devices. Used to
/// skip transient-map checks in `vkCreateImageView`, `vkAllocateMemory`, and
/// transfer commands (which still resolve per-device `next_fn` via TLS).
static LIVE_TRANSIENT_IMAGES: AtomicUsize = AtomicUsize::new(0);

/// Global fail-closed mask set when an unmodeled extension command is resolved
/// via `vkGetInstanceProcAddr` (where the target `VkDevice` is unknown).
static GLOBAL_ELISION_DISABLED: AtomicU32 = AtomicU32::new(0);

/// Cumulative union of per-device fail-closed masks observed in this process so
/// `format_summary()` always reports fail-closed disables even after
/// `vkDestroyDevice` removes the `DeviceState`.
static DEVICES_ELISION_DISABLED_EVER: AtomicU32 = AtomicU32::new(0);

/// Log-once diagnostic for missing host dispatch pointers (never drop silently).
#[cold]
#[inline(never)]
fn warn_missing_proc(name: &'static str) {
    static LOGGED: OnceLock<Mutex<HashSet<&'static str>>> = OnceLock::new();
    let mut set = LOGGED
        .get_or_init(|| Mutex::new(HashSet::new()))
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    if set.insert(name) {
        eprintln!("[android] vulkan-tbdr: WARNING: missing host dispatch pointer for {name}");
    }
}

/// Counters suitable for inclusion alongside `glcount::report()`.
pub fn report() -> Vec<(&'static str, u64)> {
    let r = Ordering::Relaxed;
    vec![
        ("tbdr_pipeline_calls", STATS.pipeline_calls.load(r)),
        ("tbdr_pipeline_elided", STATS.pipeline_elided.load(r)),
        ("tbdr_viewport_calls", STATS.viewport_calls.load(r)),
        ("tbdr_viewport_elided", STATS.viewport_elided.load(r)),
        ("tbdr_scissor_calls", STATS.scissor_calls.load(r)),
        ("tbdr_scissor_elided", STATS.scissor_elided.load(r)),
        ("tbdr_index_buf_calls", STATS.index_buf_calls.load(r)),
        ("tbdr_index_buf_elided", STATS.index_buf_elided.load(r)),
        ("tbdr_vertex_buf_calls", STATS.vertex_buf_calls.load(r)),
        ("tbdr_vertex_buf_elided", STATS.vertex_buf_elided.load(r)),
        ("tbdr_desc_set_calls", STATS.desc_set_calls.load(r)),
        ("tbdr_desc_set_elided", STATS.desc_set_elided.load(r)),
        ("tbdr_transient_images", STATS.transient_images_promoted.load(r)),
        ("tbdr_transient_stripped_xfer", STATS.transient_images_stripped_transfer.load(r)),
        ("tbdr_transient_xfer_warnings", STATS.transient_transfer_warnings.load(r)),
        ("tbdr_lazy_allocs", STATS.lazy_memory_allocs.load(r)),
        ("tbdr_lazy_bytes", STATS.lazy_memory_bytes.load(r)),
    ]
}

/// Format a compact single-line summary of layer counters.
pub fn format_summary() -> String {
    let r = Ordering::Relaxed;
    let (p_c, p_e) = (STATS.pipeline_calls.load(r), STATS.pipeline_elided.load(r));
    let (v_c, v_e) = (STATS.viewport_calls.load(r), STATS.viewport_elided.load(r));
    let (s_c, s_e) = (STATS.scissor_calls.load(r), STATS.scissor_elided.load(r));
    let (i_c, i_e) = (STATS.index_buf_calls.load(r), STATS.index_buf_elided.load(r));
    let (vb_c, vb_e) = (STATS.vertex_buf_calls.load(r), STATS.vertex_buf_elided.load(r));
    let (d_c, d_e) = (STATS.desc_set_calls.load(r), STATS.desc_set_elided.load(r));
    let tr = STATS.transient_images_promoted.load(r);
    let tr_w = STATS.transient_transfer_warnings.load(r);
    let la = STATS.lazy_memory_allocs.load(r);
    let la_mib = STATS.lazy_memory_bytes.load(r) as f64 / (1024.0 * 1024.0);
    let total_c = p_c + v_c + s_c + i_c + vb_c + d_c;
    let total_e = p_e + v_e + s_e + i_e + vb_e + d_e;
    let pct = if total_c > 0 { (total_e as f64 * 100.0) / total_c as f64 } else { 0.0 };
    let global_dis = GLOBAL_ELISION_DISABLED.load(r);
    let dev_dis = DEVICES_ELISION_DISABLED_EVER.load(r);
    let dis_suffix = match (dev_dis != 0, global_dis != 0) {
        (true, true) => format!(" [dev_disabled=0x{dev_dis:x} global_disabled=0x{global_dis:x}]"),
        (true, false) => format!(" [dev_disabled=0x{dev_dis:x}]"),
        (false, true) => format!(" [global_disabled=0x{global_dis:x}]"),
        (false, false) => String::new(),
    };
    format!(
        "elided {total_e}/{total_c} ({pct:.1}%): pipe={p_e}/{p_c} vp={v_e}/{v_c} sc={s_e}/{s_c} \
         ib={i_e}/{i_c} vb={vb_e}/{vb_c} ds={d_e}/{d_c}{dis_suffix} | \
         transient={tr} (xfer_warn={tr_w}) lazy={la} ({la_mib:.1} MiB)"
    )
}

fn dump_stats(reason: &str) {
    let r = Ordering::Relaxed;
    let any = STATS.pipeline_calls.load(r)
        | STATS.viewport_calls.load(r)
        | STATS.scissor_calls.load(r)
        | STATS.index_buf_calls.load(r)
        | STATS.vertex_buf_calls.load(r)
        | STATS.desc_set_calls.load(r)
        | STATS.transient_images_promoted.load(r)
        | STATS.lazy_memory_allocs.load(r)
        | GLOBAL_ELISION_DISABLED.load(r) as u64
        | DEVICES_ELISION_DISABLED_EVER.load(r) as u64;
    if any != 0 {
        println!("[android] vulkan-tbdr ({reason}): {}", format_summary());
    }
}

/// Called from `vkQueuePresentKHR` to periodically dump stats when `CORDIAL_VK_TBDR_STATS=1`.
pub fn on_present() {
    if !stats_enabled() {
        return;
    }
    let n = STATS.presents.fetch_add(1, Ordering::Relaxed) + 1;
    if n.is_multiple_of(STATS_PRESENT_INTERVAL) {
        dump_stats(&format!("present #{n}"));
    }
}

// ------------------------------------------------------------------ dispatch table

macro_rules! define_dispatch {
    ($($field:ident),* $(,)?) => {
        struct DeviceDispatch { $($field: AtomicUsize,)* }
        impl DeviceDispatch {
            const fn new() -> Self { Self { $($field: AtomicUsize::new(0),)* } }
        }
    };
}

define_dispatch!(
    // Lifecycle
    allocate_command_buffers, begin_command_buffer, end_command_buffer,
    reset_command_buffer, free_command_buffers, reset_command_pool,
    destroy_command_pool, destroy_device,
    // State-bind elision targets
    cmd_bind_pipeline, cmd_set_viewport, cmd_set_scissor,
    cmd_bind_index_buffer, cmd_bind_vertex_buffers, cmd_bind_descriptor_sets,
    // Render pass / dynamic rendering boundaries
    cmd_begin_render_pass, cmd_begin_render_pass2, cmd_begin_render_pass2_khr,
    cmd_next_subpass, cmd_next_subpass2, cmd_next_subpass2_khr,
    cmd_end_render_pass, cmd_end_render_pass2, cmd_end_render_pass2_khr,
    cmd_begin_rendering, cmd_begin_rendering_khr,
    cmd_end_rendering, cmd_end_rendering_khr,
    // Secondary / generated commands & alternative bind paths
    cmd_execute_commands, cmd_execute_generated_commands_ext, cmd_execute_generated_commands_nv,
    cmd_bind_shaders_ext,
    cmd_bind_index_buffer2, cmd_bind_index_buffer2_khr,
    cmd_bind_vertex_buffers2, cmd_bind_vertex_buffers2_ext,
    cmd_push_constants, cmd_push_constants2, cmd_push_constants2_khr,
    cmd_bind_descriptor_sets2, cmd_bind_descriptor_sets2_khr,
    cmd_push_descriptor_set, cmd_push_descriptor_set_khr,
    cmd_push_descriptor_set2, cmd_push_descriptor_set2_khr,
    cmd_push_descriptor_set_with_template, cmd_push_descriptor_set_with_template_khr,
    cmd_push_descriptor_set_with_template2, cmd_push_descriptor_set_with_template2_khr,
    cmd_set_descriptor_buffer_offsets_ext, cmd_set_descriptor_buffer_offsets2_ext,
    cmd_bind_descriptor_buffer_embedded_samplers_ext,
    cmd_bind_descriptor_buffer_embedded_samplers2_ext,
    // Dynamic state setters (all VK 1.0–1.4 core + EDS1/EDS2)
    cmd_set_line_width, cmd_set_depth_bias, cmd_set_depth_bias2_ext,
    cmd_set_blend_constants, cmd_set_depth_bounds,
    cmd_set_stencil_compare_mask, cmd_set_stencil_write_mask, cmd_set_stencil_reference,
    cmd_set_cull_mode, cmd_set_cull_mode_ext,
    cmd_set_front_face, cmd_set_front_face_ext,
    cmd_set_primitive_topology, cmd_set_primitive_topology_ext,
    cmd_set_viewport_with_count, cmd_set_viewport_with_count_ext,
    cmd_set_scissor_with_count, cmd_set_scissor_with_count_ext,
    cmd_set_depth_test_enable, cmd_set_depth_test_enable_ext,
    cmd_set_depth_write_enable, cmd_set_depth_write_enable_ext,
    cmd_set_depth_compare_op, cmd_set_depth_compare_op_ext,
    cmd_set_depth_bounds_test_enable, cmd_set_depth_bounds_test_enable_ext,
    cmd_set_stencil_test_enable, cmd_set_stencil_test_enable_ext,
    cmd_set_stencil_op, cmd_set_stencil_op_ext,
    cmd_set_rasterizer_discard_enable, cmd_set_rasterizer_discard_enable_ext,
    cmd_set_depth_bias_enable, cmd_set_depth_bias_enable_ext,
    cmd_set_primitive_restart_enable, cmd_set_primitive_restart_enable_ext,
    cmd_set_patch_control_points_ext, cmd_set_logic_op_ext,
    cmd_set_line_stipple, cmd_set_line_stipple_khr, cmd_set_line_stipple_ext,
    // Pipeline & layout lifetime
    create_graphics_pipelines, destroy_pipeline, destroy_pipeline_layout,
    // Transient MSAA & LAZILY_ALLOCATED memory
    create_image, destroy_image, create_image_view,
    get_image_memory_requirements, get_image_memory_requirements2,
    get_image_memory_requirements2_khr,
    get_device_image_memory_requirements, get_device_image_memory_requirements_khr,
    allocate_memory,
    // Transfer-on-transient runtime monitors (opt-in strip mode)
    cmd_copy_image, cmd_copy_image2, cmd_copy_image2_khr,
    cmd_blit_image, cmd_blit_image2, cmd_blit_image2_khr,
    cmd_resolve_image, cmd_resolve_image2, cmd_resolve_image2_khr,
    cmd_copy_buffer_to_image, cmd_copy_buffer_to_image2, cmd_copy_buffer_to_image2_khr,
    cmd_copy_image_to_buffer, cmd_copy_image_to_buffer2, cmd_copy_image_to_buffer2_khr,
    cmd_clear_color_image, cmd_clear_depth_stencil_image,
);

/// Instance-level loader dispatch populated ONLY by `vkGetInstanceProcAddr`
/// (never seeded with device-specific pointers from `vkGetDeviceProcAddr`).
static INSTANCE_DISPATCH: DeviceDispatch = DeviceDispatch::new();

#[inline(always)]
unsafe fn as_fn<F: Copy>(p: usize) -> Option<F> {
    debug_assert_eq!(std::mem::size_of::<F>(), std::mem::size_of::<usize>());
    if p == 0 {
        None
    } else {
        // SAFETY: caller guarantees `p` was resolved from Vulkan for function type `F`.
        Some(unsafe { std::mem::transmute_copy::<usize, F>(&p) })
    }
}

#[inline(always)]
fn read_unaligned_offset<T: Copy>(base: *const c_void, offset: usize) -> T {
    // SAFETY: caller passes a valid Vulkan struct pointer and verified LP64 field offset.
    unsafe { std::ptr::read_unaligned((base as *const u8).add(offset) as *const T) }
}

// ------------------------------------------------------------------ per-device state

struct PipelineDynTable {
    shards: [RwLock<HashMap<u64, u32>>; PIPELINE_SHARDS],
}

impl PipelineDynTable {
    fn new() -> Self {
        Self {
            shards: std::array::from_fn(|_| RwLock::new(HashMap::new())),
        }
    }

    #[inline(always)]
    fn shard_idx(pipeline: u64) -> usize {
        ((pipeline.wrapping_mul(0x9e37_79b9_7f4a_7c15)) >> 60) as usize & (PIPELINE_SHARDS - 1)
    }

    #[inline]
    fn get(&self, pipeline: u64) -> u32 {
        let shard = self.shards[Self::shard_idx(pipeline)]
            .read()
            .unwrap_or_else(|e| e.into_inner());
        shard.get(&pipeline).copied().unwrap_or(0)
    }

    fn insert(&self, pipeline: u64, dyn_mask: u32) {
        let mut shard = self.shards[Self::shard_idx(pipeline)]
            .write()
            .unwrap_or_else(|e| e.into_inner());
        shard.insert(pipeline, dyn_mask);
    }

    fn remove(&self, pipeline: u64) {
        let mut shard = self.shards[Self::shard_idx(pipeline)]
            .write()
            .unwrap_or_else(|e| e.into_inner());
        shard.remove(&pipeline);
    }

    fn clear(&self) {
        for s in &self.shards {
            s.write().unwrap_or_else(|e| e.into_inner()).clear();
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct TransientFormatKey {
    format: i32,
    samples: u32,
    orig_usage: u32,
}

#[derive(Clone, Copy, Debug)]
struct CachedFormatDecision {
    promo: TransientPromotion,
    max_extent: VkExtent3D,
    sample_counts: u32,
}

type FormatProbeFn =
    extern "C" fn(*mut c_void, i32, i32, i32, u32, u32, *mut VkImageFormatProperties) -> i32;

/// All state scoped to a single `VkDevice`.
///
/// Lock hierarchy (strict acyclic DAG; NEVER hold any lock across host Vulkan calls):
/// 1. `DEVICES` (briefly to clone/insert/remove `Arc<DeviceState>`)
/// 2. `CMD_TABLE.shards[i]` (briefly to lookup/insert/remove `Arc<CmdBufNode>` only)
/// 3. `CmdBufNode.state` (`CbSpinLock`, acquired outside `CMD_TABLE`; may read leaf `pipeline_dyn`)
/// 4. `DeviceState` leaf locks (`pipeline_dyn`, `pool_cmds`, `mem_catalog`,
///    `transient_format_decisions`, `transient_images`) — never nested with each other.
struct DeviceState {
    device: usize,
    physical_device: AtomicUsize,
    format_probe_fn: AtomicUsize,
    dispatch: DeviceDispatch,
    pipeline_epoch: AtomicU64,
    layout_epoch: AtomicU64,
    has_registered_pipelines: AtomicBool,
    elision_disabled: AtomicU32,
    mem_catalog_known: AtomicBool,
    has_lazy_memory: AtomicBool,
    supports_view_usage_ci: AtomicBool,
    strip_transfer_override: AtomicBool,
    transfer_strip_disarmed: AtomicBool,
    pipeline_dyn: PipelineDynTable,
    pool_cmds: Mutex<HashMap<u64, HashSet<usize>>>,
    mem_catalog: RwLock<MemoryTypeCatalog>,
    transient_format_decisions: Mutex<HashMap<TransientFormatKey, Option<CachedFormatDecision>>>,
    transient_images: RwLock<HashMap<u64, TransientImageRecord>>,
}

impl DeviceState {
    fn new(device: usize) -> Self {
        Self {
            device,
            physical_device: AtomicUsize::new(0),
            format_probe_fn: AtomicUsize::new(0),
            dispatch: DeviceDispatch::new(),
            pipeline_epoch: AtomicU64::new(1),
            layout_epoch: AtomicU64::new(1),
            has_registered_pipelines: AtomicBool::new(false),
            elision_disabled: AtomicU32::new(0),
            mem_catalog_known: AtomicBool::new(false),
            has_lazy_memory: AtomicBool::new(false),
            supports_view_usage_ci: AtomicBool::new(false),
            strip_transfer_override: AtomicBool::new(transient_strip_transfer_enabled()),
            transfer_strip_disarmed: AtomicBool::new(false),
            pipeline_dyn: PipelineDynTable::new(),
            pool_cmds: Mutex::new(HashMap::new()),
            mem_catalog: RwLock::new(MemoryTypeCatalog::default()),
            transient_format_decisions: Mutex::new(HashMap::new()),
            transient_images: RwLock::new(HashMap::new()),
        }
    }

    #[inline(always)]
    fn resolve(&self, slot: impl Fn(&DeviceDispatch) -> &AtomicUsize) -> usize {
        let p = slot(&self.dispatch).load(Ordering::Relaxed);
        if p != 0 {
            p
        } else {
            slot(&INSTANCE_DISPATCH).load(Ordering::Relaxed)
        }
    }

    #[inline(always)]
    fn elision_disabled_mask(&self) -> u32 {
        self.elision_disabled.load(Ordering::Relaxed)
            | GLOBAL_ELISION_DISABLED.load(Ordering::Relaxed)
    }

    fn set_mem_catalog(&self, catalog: MemoryTypeCatalog) {
        self.has_lazy_memory
            .store(catalog.lazy_mask != 0, Ordering::Release);
        *self.mem_catalog.write().unwrap_or_else(|e| e.into_inner()) = catalog;
    }
}

static DEVICES: OnceLock<RwLock<HashMap<usize, Arc<DeviceState>>>> = OnceLock::new();

#[inline]
fn devices_map() -> &'static RwLock<HashMap<usize, Arc<DeviceState>>> {
    DEVICES.get_or_init(|| RwLock::new(HashMap::new()))
}

fn get_device(device: usize) -> Option<Arc<DeviceState>> {
    if device == 0 {
        return None;
    }
    devices_map()
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .get(&device)
        .cloned()
}

fn get_or_create_device(device: usize) -> Arc<DeviceState> {
    if let Some(existing) = get_device(device) {
        return existing;
    }
    let mut map = devices_map().write().unwrap_or_else(|e| e.into_inner());
    map.entry(device)
        .or_insert_with(|| Arc::new(DeviceState::new(device)))
        .clone()
}

#[inline]
fn resolve_for_device(
    device: usize,
    slot: impl Fn(&DeviceDispatch) -> &AtomicUsize,
) -> (Option<Arc<DeviceState>>, usize) {
    if let Some(dev) = get_device(device) {
        let p = dev.resolve(slot);
        (Some(dev), p)
    } else {
        (None, slot(&INSTANCE_DISPATCH).load(Ordering::Relaxed))
    }
}

/// Called from `android::vulkan::vk_create_device` immediately after the host
/// driver creates `device` on `physical_device`.
pub fn device_created(physical_device: *mut c_void, device: *mut c_void) {
    if (!state_elision_enabled() && !transient_enabled()) || device.is_null() {
        return;
    }
    ensure_atexit_registered();
    let dev = get_or_create_device(device as usize);
    if !physical_device.is_null() {
        dev.physical_device
            .store(physical_device as usize, Ordering::Release);
        let probe = super::vulkan::host_instance_proc(c"vkGetPhysicalDeviceImageFormatProperties");
        if !probe.is_null() {
            dev.format_probe_fn.store(probe as usize, Ordering::Release);
        }
        if let Some(catalog) = query_physical_device_memory_catalog(physical_device) {
            dev.set_mem_catalog(catalog);
            dev.mem_catalog_known.store(true, Ordering::Release);
        }
    }
    // `VkImageViewUsageCreateInfo` is core in Vulkan 1.1 (same version as
    // `vkGetImageMemoryRequirements2`).
    let has_vk11 = !super::vulkan::host_device_proc(device, c"vkGetImageMemoryRequirements2")
        .is_null();
    dev.supports_view_usage_ci.store(has_vk11, Ordering::Release);
}

fn query_physical_device_memory_catalog(pd: *mut c_void) -> Option<MemoryTypeCatalog> {
    let f_ptr = super::vulkan::host_instance_proc(c"vkGetPhysicalDeviceMemoryProperties") as usize;
    // SAFETY: resolved from host Vulkan loader for `vkGetPhysicalDeviceMemoryProperties`.
    let f: extern "C" fn(*mut c_void, *mut c_void) = unsafe { as_fn(f_ptr)? };
    let mut raw = VkPhysicalDeviceMemoryPropertiesRaw::default();
    f(pd, (&mut raw as *mut VkPhysicalDeviceMemoryPropertiesRaw) as *mut c_void);
    Some(MemoryTypeCatalog::from_raw_mem_props(&raw))
}

// ------------------------------------------------------------------ lock-free TLS + per-CB nodes

/// Lightweight mutual exclusion for one externally-synchronized `VkCommandBuffer`.
/// Stays L1D-exclusive to the recording core with zero cross-thread sharing.
struct CbSpinLock<T> {
    locked: AtomicBool,
    data: UnsafeCell<T>,
}

// SAFETY: `CbSpinLock` enforces Acquire/Release mutual exclusion around `&mut T`.
unsafe impl<T: Send> Send for CbSpinLock<T> {}
// SAFETY: `CbSpinLock` enforces Acquire/Release mutual exclusion around `&mut T`.
unsafe impl<T: Send> Sync for CbSpinLock<T> {}

impl<T> CbSpinLock<T> {
    fn new(val: T) -> Self {
        Self {
            locked: AtomicBool::new(false),
            data: UnsafeCell::new(val),
        }
    }

    #[inline(always)]
    fn with<R>(&self, f: impl FnOnce(&mut T) -> R) -> R {
        if self
            .locked
            .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            self.lock_slow();
        }
        struct Unlock<'a>(&'a AtomicBool);
        impl Drop for Unlock<'_> {
            #[inline(always)]
            fn drop(&mut self) {
                self.0.store(false, Ordering::Release);
            }
        }
        let _unlock = Unlock(&self.locked);
        // SAFETY: mutual exclusion established by the Acquire CAS above.
        f(unsafe { &mut *self.data.get() })
    }

    #[cold]
    #[inline(never)]
    fn lock_slow(&self) {
        let mut spins = 0u32;
        while self
            .locked
            .compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            spins = spins.wrapping_add(1);
            if spins < 64 {
                std::hint::spin_loop();
            } else {
                std::thread::yield_now();
            }
        }
    }
}

#[repr(align(64))]
struct CmdBufNode {
    alive: AtomicBool,
    device: Arc<DeviceState>,
    state: CbSpinLock<CmdBufState>,
}

impl CmdBufNode {
    fn new(device: Arc<DeviceState>) -> Self {
        Self {
            alive: AtomicBool::new(true),
            device,
            state: CbSpinLock::new(CmdBufState::new()),
        }
    }

    fn deactivate_and_flush(&self) {
        self.alive.store(false, Ordering::Release);
        self.state.with(|st| {
            STATS.merge_cmd(st.stats.take());
            st.reset_state();
        });
    }
}

#[derive(Default)]
struct ShardInner {
    keys: Vec<usize>,
    nodes: Vec<Arc<CmdBufNode>>,
    index: Option<HashMap<usize, usize>>,
}

impl ShardInner {
    #[inline(always)]
    fn find_idx(&self, key: usize) -> Option<usize> {
        if let Some(map) = &self.index {
            return map.get(&key).copied();
        }
        self.keys.iter().position(|&k| k == key)
    }

    fn insert(&mut self, key: usize, node: Arc<CmdBufNode>) -> Option<Arc<CmdBufNode>> {
        if let Some(idx) = self.find_idx(key) {
            return Some(std::mem::replace(&mut self.nodes[idx], node));
        }
        let idx = self.keys.len();
        self.keys.push(key);
        self.nodes.push(node);
        if let Some(map) = &mut self.index {
            map.insert(key, idx);
        } else if self.keys.len() > 32 {
            let map = self.keys.iter().enumerate().map(|(i, &k)| (k, i)).collect();
            self.index = Some(map);
        }
        None
    }

    fn remove(&mut self, key: usize) -> Option<Arc<CmdBufNode>> {
        let idx = self.find_idx(key)?;
        let last = self.keys.len() - 1;
        self.keys.swap_remove(idx);
        let node = self.nodes.swap_remove(idx);
        if let Some(map) = &mut self.index {
            map.remove(&key);
            if idx != last {
                let moved_key = self.keys[idx];
                map.insert(moved_key, idx);
            }
            if self.keys.len() <= 16 {
                self.index = None;
            }
        }
        Some(node)
    }

    fn remove_all_for_device(&mut self, device: usize, out: &mut Vec<Arc<CmdBufNode>>) {
        let mut i = 0;
        while i < self.nodes.len() {
            if self.nodes[i].device.device == device {
                let key = self.keys[i];
                if let Some(node) = self.remove(key) {
                    out.push(node);
                }
            } else {
                i += 1;
            }
        }
    }
}

#[repr(align(64))]
struct CmdShard {
    inner: Mutex<ShardInner>,
}

struct CmdBufTable {
    shards: [CmdShard; CMD_SHARDS],
}

impl CmdBufTable {
    fn new() -> Self {
        Self {
            shards: std::array::from_fn(|_| CmdShard {
                inner: Mutex::new(ShardInner::default()),
            }),
        }
    }

    #[inline(always)]
    fn shard_for(&self, cb: usize) -> &CmdShard {
        let idx = (((cb >> 4).wrapping_mul(0x9e37_79b9_7f4a_7c15)) >> 58) & (CMD_SHARDS - 1);
        &self.shards[idx]
    }

    fn insert(&self, cb: usize, device: Arc<DeviceState>) {
        let node = Arc::new(CmdBufNode::new(device));
        let prev = {
            let mut shard = self.shard_for(cb).inner.lock().unwrap_or_else(|e| e.into_inner());
            shard.insert(cb, node)
        };
        if let Some(old) = prev {
            old.deactivate_and_flush();
        }
    }

    fn get(&self, cb: usize) -> Option<Arc<CmdBufNode>> {
        let shard = self.shard_for(cb).inner.lock().unwrap_or_else(|e| e.into_inner());
        shard.find_idx(cb).map(|idx| shard.nodes[idx].clone())
    }

    fn remove(&self, cb: usize) {
        let removed = {
            let mut shard = self.shard_for(cb).inner.lock().unwrap_or_else(|e| e.into_inner());
            shard.remove(cb)
        };
        if let Some(node) = removed {
            node.deactivate_and_flush();
        }
    }

    fn remove_all_for_device(&self, device: usize) {
        let mut removed = Vec::new();
        for s in &self.shards {
            let mut shard = s.inner.lock().unwrap_or_else(|e| e.into_inner());
            shard.remove_all_for_device(device, &mut removed);
        }
        for node in removed {
            node.deactivate_and_flush();
        }
    }
}

static CMD_TABLE: OnceLock<CmdBufTable> = OnceLock::new();

#[inline(always)]
fn cmd_table() -> &'static CmdBufTable {
    CMD_TABLE.get_or_init(CmdBufTable::new)
}

struct TlsCbSlot {
    cb: usize,
    node: Option<Arc<CmdBufNode>>,
}

struct TlsCbCache {
    slots: [TlsCbSlot; TLS_CB_SLOTS],
}

thread_local! {
    static TLS_CB: RefCell<TlsCbCache> = const {
        RefCell::new(TlsCbCache {
            slots: [
                TlsCbSlot { cb: 0, node: None },
                TlsCbSlot { cb: 0, node: None },
                TlsCbSlot { cb: 0, node: None },
                TlsCbSlot { cb: 0, node: None },
            ],
        })
    };
}

#[inline(always)]
fn tls_slot_idx(key: usize) -> usize {
    (((key >> 4).wrapping_mul(0x9e37_79b9_7f4a_7c15)) >> 62) & (TLS_CB_SLOTS - 1)
}

/// Fast path: borrow the thread-local cached [`CmdBufNode`] with ZERO shard
/// mutex and ZERO `Arc::clone`, verify `alive`, run `f` under its uncontended
/// per-CB spinlock, and return `(Some(res), next_fn)` after releasing everything.
#[inline(always)]
fn with_cb<R>(
    cb: *mut c_void,
    slot: impl Fn(&DeviceDispatch) -> &AtomicUsize,
    f: impl FnOnce(&DeviceState, &mut CmdBufState) -> R,
) -> (Option<R>, usize) {
    let key = cb as usize;
    if key == 0 {
        return (None, slot(&INSTANCE_DISPATCH).load(Ordering::Relaxed));
    }
    let idx = tls_slot_idx(key);
    let mut f_opt = Some(f);
    let hit = TLS_CB.try_with(|cell| {
        if let Ok(cache) = cell.try_borrow() {
            let entry = &cache.slots[idx];
            if entry.cb == key {
                if let Some(node) = &entry.node {
                    if node.alive.load(Ordering::Acquire) {
                        let next_fn = node.device.resolve(&slot);
                        let func = f_opt.take().unwrap();
                        let res = node.state.with(|st| func(&node.device, st));
                        return Some((res, next_fn));
                    }
                }
            }
        }
        None
    });
    if let Ok(Some((res, next_fn))) = hit {
        return (Some(res), next_fn);
    }
    with_cb_slow(key, idx, slot, f_opt.unwrap())
}

#[cold]
#[inline(never)]
fn with_cb_slow<R>(
    key: usize,
    idx: usize,
    slot: impl Fn(&DeviceDispatch) -> &AtomicUsize,
    f: impl FnOnce(&DeviceState, &mut CmdBufState) -> R,
) -> (Option<R>, usize) {
    let Some(node) = cmd_table().get(key) else {
        // Evict stale TLS entry if this slot pointed at a dead node with the same address.
        let _ = TLS_CB.try_with(|cell| {
            if let Ok(mut cache) = cell.try_borrow_mut() {
                if cache.slots[idx].cb == key {
                    cache.slots[idx].cb = 0;
                    cache.slots[idx].node = None;
                }
            }
        });
        return (None, slot(&INSTANCE_DISPATCH).load(Ordering::Relaxed));
    };
    let next_fn = node.device.resolve(&slot);
    let res = node.state.with(|st| f(&node.device, st));
    let _ = TLS_CB.try_with(|cell| {
        if let Ok(mut cache) = cell.try_borrow_mut() {
            cache.slots[idx].cb = key;
            cache.slots[idx].node = Some(node);
        }
    });
    (Some(res), next_fn)
}

/// Fast path for transfer-on-transient monitors: resolves `next_fn` via TLS
/// (zero shard lock, zero `Arc::clone`) and runs `on_device` ONLY when
/// `LIVE_TRANSIENT_IMAGES != 0`.
#[inline(always)]
fn resolve_cb_and_check_transfer(
    cb: *mut c_void,
    slot: impl Fn(&DeviceDispatch) -> &AtomicUsize,
    images: &[u64],
    cmd_name: &str,
) -> usize {
    let key = cb as usize;
    if key == 0 {
        return slot(&INSTANCE_DISPATCH).load(Ordering::Relaxed);
    }
    let check_needed = LIVE_TRANSIENT_IMAGES.load(Ordering::Relaxed) != 0;
    let idx = tls_slot_idx(key);
    let hit = TLS_CB.try_with(|cell| {
        if let Ok(cache) = cell.try_borrow() {
            let entry = &cache.slots[idx];
            if entry.cb == key {
                if let Some(node) = &entry.node {
                    if node.alive.load(Ordering::Acquire) {
                        if check_needed {
                            check_transfer_on_transient(&node.device, images, cmd_name);
                        }
                        return Some(node.device.resolve(&slot));
                    }
                }
            }
        }
        None
    });
    if let Ok(Some(next_fn)) = hit {
        return next_fn;
    }
    if let Some(node) = cmd_table().get(key) {
        if check_needed {
            check_transfer_on_transient(&node.device, images, cmd_name);
        }
        let next_fn = node.device.resolve(&slot);
        let _ = TLS_CB.try_with(|cell| {
            if let Ok(mut cache) = cell.try_borrow_mut() {
                cache.slots[idx].cb = key;
                cache.slots[idx].node = Some(node);
            }
        });
        return next_fn;
    }
    slot(&INSTANCE_DISPATCH).load(Ordering::Relaxed)
}

// ------------------------------------------------------------------ M5 fail-closed classifier

/// Classify any unhandled command name returned non-null from
/// `vkGetDeviceProcAddr`/`vkGetInstanceProcAddr` into elision categories that
/// must fail closed so unmodeled extensions can never cause unsound elision.
fn unmodeled_command_disable_mask(name: &[u8]) -> u32 {
    // Verified non-dynamic-state `vkCmdSet*` commands in Vulkan 1.0–1.4 + extensions.
    match name {
        b"vkCmdSetEvent"
        | b"vkCmdSetEvent2"
        | b"vkCmdSetEvent2KHR"
        | b"vkCmdSetDeviceMask"
        | b"vkCmdSetDeviceMaskKHR"
        | b"vkCmdSetCheckpointNV"
        | b"vkCmdSetComputeOccupancyPriorityNV"
        | b"vkCmdSetPerformanceMarkerINTEL"
        | b"vkCmdSetPerformanceOverrideINTEL"
        | b"vkCmdSetPerformanceStreamMarkerINTEL"
        | b"vkCmdSetRayTracingPipelineStackSizeKHR"
        | b"vkCmdSetRenderingAttachmentLocations"
        | b"vkCmdSetRenderingAttachmentLocationsKHR"
        | b"vkCmdSetRenderingInputAttachmentIndices"
        | b"vkCmdSetRenderingInputAttachmentIndicesKHR" => return 0,
        _ => {}
    }

    if name.starts_with(b"vkCmdSet") {
        let mut mask = DISABLE_GFX_PIPELINE;
        if name.starts_with(b"vkCmdSetViewport") {
            mask |= DISABLE_VIEWPORT;
        }
        if name.starts_with(b"vkCmdSetScissor") {
            mask |= DISABLE_SCISSOR;
        }
        if name.starts_with(b"vkCmdSetDescriptor") {
            mask |= DISABLE_DESC;
        }
        return mask;
    }
    if name.starts_with(b"vkCmdBindPipeline") || name.starts_with(b"vkCmdBindShaders") {
        return DISABLE_GFX_PIPELINE | DISABLE_COMPUTE_PIPELINE;
    }
    if name.starts_with(b"vkCmdBindDescriptor")
        || name.starts_with(b"vkCmdBindResourceHeap")
        || name.starts_with(b"vkCmdBindSamplerHeap")
        || name.starts_with(b"vkCmdPushDescriptor")
        || name.starts_with(b"vkCmdPushConstants")
        || name.starts_with(b"vkCmdPushData")
    {
        return DISABLE_DESC;
    }
    if name.starts_with(b"vkCmdBindVertexBuffers") {
        // `vkCmdBindVertexBuffers3KHR` (and future variants) can modify vertex
        // input stride state (`setStride`), which interacts with static-stride
        // graphics pipelines; fail closed for both vertex buffers and graphics
        // pipeline binding.
        return DISABLE_VB | DISABLE_GFX_PIPELINE;
    }
    if name.starts_with(b"vkCmdBindIndexBuffer") {
        return DISABLE_IB;
    }
    if name.starts_with(b"vkCmdExecute") {
        return DISABLE_ALL_ELISION;
    }
    0
}

// ------------------------------------------------------------------ hook registration

/// Interpose Vulkan device/command-buffer entry points when `CORDIAL_VK_TBDR=1`.
///
/// `device` is non-null from `vkGetDeviceProcAddr`, and null from
/// `vkGetInstanceProcAddr`. `INSTANCE_DISPATCH` is NEVER seeded from a
/// device-specific lookup.
pub fn hook(name: &[u8], host: *mut c_void, device: *mut c_void) -> Option<*mut c_void> {
    hook_with_flags(
        name,
        host,
        device,
        state_elision_enabled(),
        transient_enabled(),
    )
}

fn hook_with_flags(
    name: &[u8],
    host: *mut c_void,
    device: *mut c_void,
    elision: bool,
    transient: bool,
) -> Option<*mut c_void> {
    if host.is_null() || (!elision && !transient) {
        return None;
    }
    ensure_atexit_registered();

    // When `device_created` already queried physical-device memory properties
    // and found zero `LAZILY_ALLOCATED` memory types (e.g. current Mesa `hk`),
    // skip installing transient image/memory/transfer/CB hooks on this device so
    // default-mode overhead on non-lazy drivers is zero. `vkDestroyDevice`
    // remains hooked so `DeviceState` is cleaned up without leaking.
    let device_confirmed_no_lazy = !device.is_null()
        && get_device(device as usize)
            .map(|d| {
                d.mem_catalog_known.load(Ordering::Acquire)
                    && !d.has_lazy_memory.load(Ordering::Acquire)
            })
            .unwrap_or(false);
    let transient_active = transient && !device_confirmed_no_lazy;

    type SlotFn = fn(&DeviceDispatch) -> &AtomicUsize;

    let matched: Option<(SlotFn, *const ())> = match name {
        // Always hooked whenever either sub-feature is enabled so `DeviceState`
        // created by `device_created` is removed on `vkDestroyDevice`.
        b"vkDestroyDevice" => Some((|d| &d.destroy_device, destroy_device as *const ())),
        b"vkAllocateCommandBuffers" if elision || transient_active => Some((
            |d| &d.allocate_command_buffers,
            allocate_command_buffers as *const (),
        )),
        b"vkFreeCommandBuffers" if elision || transient_active => {
            Some((|d| &d.free_command_buffers, free_command_buffers as *const ()))
        }
        b"vkDestroyCommandPool" if elision || transient_active => {
            Some((|d| &d.destroy_command_pool, destroy_command_pool as *const ()))
        }

        // CB lifecycle & elision targets
        b"vkBeginCommandBuffer" if elision => {
            Some((|d| &d.begin_command_buffer, begin_command_buffer as *const ()))
        }
        b"vkEndCommandBuffer" if elision => {
            Some((|d| &d.end_command_buffer, end_command_buffer as *const ()))
        }
        b"vkResetCommandBuffer" if elision => {
            Some((|d| &d.reset_command_buffer, reset_command_buffer as *const ()))
        }
        b"vkResetCommandPool" if elision => {
            Some((|d| &d.reset_command_pool, reset_command_pool as *const ()))
        }
        b"vkCmdBindPipeline" if elision => {
            Some((|d| &d.cmd_bind_pipeline, cmd_bind_pipeline as *const ()))
        }
        b"vkCmdSetViewport" if elision => {
            Some((|d| &d.cmd_set_viewport, cmd_set_viewport as *const ()))
        }
        b"vkCmdSetScissor" if elision => {
            Some((|d| &d.cmd_set_scissor, cmd_set_scissor as *const ()))
        }
        b"vkCmdBindIndexBuffer" if elision => {
            Some((|d| &d.cmd_bind_index_buffer, cmd_bind_index_buffer as *const ()))
        }
        b"vkCmdBindVertexBuffers" if elision => Some((
            |d| &d.cmd_bind_vertex_buffers,
            cmd_bind_vertex_buffers as *const (),
        )),
        b"vkCmdBindDescriptorSets" if elision => Some((
            |d| &d.cmd_bind_descriptor_sets,
            cmd_bind_descriptor_sets as *const (),
        )),

        // Render-pass & dynamic-rendering boundaries
        b"vkCmdBeginRenderPass" if elision => {
            Some((|d| &d.cmd_begin_render_pass, cmd_begin_render_pass as *const ()))
        }
        b"vkCmdBeginRenderPass2" if elision => Some((
            |d| &d.cmd_begin_render_pass2,
            cmd_begin_render_pass2 as *const (),
        )),
        b"vkCmdBeginRenderPass2KHR" if elision => Some((
            |d| &d.cmd_begin_render_pass2_khr,
            cmd_begin_render_pass2_khr as *const (),
        )),
        b"vkCmdNextSubpass" if elision => {
            Some((|d| &d.cmd_next_subpass, cmd_next_subpass as *const ()))
        }
        b"vkCmdNextSubpass2" if elision => {
            Some((|d| &d.cmd_next_subpass2, cmd_next_subpass2 as *const ()))
        }
        b"vkCmdNextSubpass2KHR" if elision => {
            Some((|d| &d.cmd_next_subpass2_khr, cmd_next_subpass2_khr as *const ()))
        }
        b"vkCmdEndRenderPass" if elision => {
            Some((|d| &d.cmd_end_render_pass, cmd_end_render_pass as *const ()))
        }
        b"vkCmdEndRenderPass2" if elision => {
            Some((|d| &d.cmd_end_render_pass2, cmd_end_render_pass2 as *const ()))
        }
        b"vkCmdEndRenderPass2KHR" if elision => Some((
            |d| &d.cmd_end_render_pass2_khr,
            cmd_end_render_pass2_khr as *const (),
        )),
        b"vkCmdBeginRendering" if elision => {
            Some((|d| &d.cmd_begin_rendering, cmd_begin_rendering as *const ()))
        }
        b"vkCmdBeginRenderingKHR" if elision => Some((
            |d| &d.cmd_begin_rendering_khr,
            cmd_begin_rendering_khr as *const (),
        )),
        b"vkCmdEndRendering" if elision => {
            Some((|d| &d.cmd_end_rendering, cmd_end_rendering as *const ()))
        }
        b"vkCmdEndRenderingKHR" if elision => {
            Some((|d| &d.cmd_end_rendering_khr, cmd_end_rendering_khr as *const ()))
        }

        // Invalidation hooks
        b"vkCmdExecuteCommands" if elision => {
            Some((|d| &d.cmd_execute_commands, cmd_execute_commands as *const ()))
        }
        b"vkCmdExecuteGeneratedCommandsEXT" if elision => Some((
            |d| &d.cmd_execute_generated_commands_ext,
            cmd_execute_generated_commands_ext as *const (),
        )),
        b"vkCmdExecuteGeneratedCommandsNV" if elision => Some((
            |d| &d.cmd_execute_generated_commands_nv,
            cmd_execute_generated_commands_nv as *const (),
        )),
        b"vkCmdBindShadersEXT" if elision => {
            Some((|d| &d.cmd_bind_shaders_ext, cmd_bind_shaders_ext as *const ()))
        }
        b"vkCmdBindIndexBuffer2" if elision => Some((
            |d| &d.cmd_bind_index_buffer2,
            cmd_bind_index_buffer2 as *const (),
        )),
        b"vkCmdBindIndexBuffer2KHR" if elision => Some((
            |d| &d.cmd_bind_index_buffer2_khr,
            cmd_bind_index_buffer2_khr as *const (),
        )),
        b"vkCmdBindVertexBuffers2" if elision => Some((
            |d| &d.cmd_bind_vertex_buffers2,
            cmd_bind_vertex_buffers2 as *const (),
        )),
        b"vkCmdBindVertexBuffers2EXT" if elision => Some((
            |d| &d.cmd_bind_vertex_buffers2_ext,
            cmd_bind_vertex_buffers2_ext as *const (),
        )),
        b"vkCmdPushConstants" if elision => {
            Some((|d| &d.cmd_push_constants, cmd_push_constants as *const ()))
        }
        b"vkCmdPushConstants2" if elision => {
            Some((|d| &d.cmd_push_constants2, cmd_push_constants2 as *const ()))
        }
        b"vkCmdPushConstants2KHR" if elision => Some((
            |d| &d.cmd_push_constants2_khr,
            cmd_push_constants2_khr as *const (),
        )),
        b"vkCmdBindDescriptorSets2" if elision => Some((
            |d| &d.cmd_bind_descriptor_sets2,
            cmd_bind_descriptor_sets2 as *const (),
        )),
        b"vkCmdBindDescriptorSets2KHR" if elision => Some((
            |d| &d.cmd_bind_descriptor_sets2_khr,
            cmd_bind_descriptor_sets2_khr as *const (),
        )),
        b"vkCmdPushDescriptorSet" if elision => Some((
            |d| &d.cmd_push_descriptor_set,
            cmd_push_descriptor_set as *const (),
        )),
        b"vkCmdPushDescriptorSetKHR" if elision => Some((
            |d| &d.cmd_push_descriptor_set_khr,
            cmd_push_descriptor_set_khr as *const (),
        )),
        b"vkCmdPushDescriptorSet2" if elision => Some((
            |d| &d.cmd_push_descriptor_set2,
            cmd_push_descriptor_set2 as *const (),
        )),
        b"vkCmdPushDescriptorSet2KHR" if elision => Some((
            |d| &d.cmd_push_descriptor_set2_khr,
            cmd_push_descriptor_set2_khr as *const (),
        )),
        b"vkCmdPushDescriptorSetWithTemplate" if elision => Some((
            |d| &d.cmd_push_descriptor_set_with_template,
            cmd_push_descriptor_set_with_template as *const (),
        )),
        b"vkCmdPushDescriptorSetWithTemplateKHR" if elision => Some((
            |d| &d.cmd_push_descriptor_set_with_template_khr,
            cmd_push_descriptor_set_with_template_khr as *const (),
        )),
        b"vkCmdPushDescriptorSetWithTemplate2" if elision => Some((
            |d| &d.cmd_push_descriptor_set_with_template2,
            cmd_push_descriptor_set_with_template2 as *const (),
        )),
        b"vkCmdPushDescriptorSetWithTemplate2KHR" if elision => Some((
            |d| &d.cmd_push_descriptor_set_with_template2_khr,
            cmd_push_descriptor_set_with_template2_khr as *const (),
        )),
        b"vkCmdSetDescriptorBufferOffsetsEXT" if elision => Some((
            |d| &d.cmd_set_descriptor_buffer_offsets_ext,
            cmd_set_descriptor_buffer_offsets_ext as *const (),
        )),
        b"vkCmdSetDescriptorBufferOffsets2EXT" if elision => Some((
            |d| &d.cmd_set_descriptor_buffer_offsets2_ext,
            cmd_set_descriptor_buffer_offsets2_ext as *const (),
        )),
        b"vkCmdBindDescriptorBufferEmbeddedSamplersEXT" if elision => Some((
            |d| &d.cmd_bind_descriptor_buffer_embedded_samplers_ext,
            cmd_bind_descriptor_buffer_embedded_samplers_ext as *const (),
        )),
        b"vkCmdBindDescriptorBufferEmbeddedSamplers2EXT" if elision => Some((
            |d| &d.cmd_bind_descriptor_buffer_embedded_samplers2_ext,
            cmd_bind_descriptor_buffer_embedded_samplers2_ext as *const (),
        )),

        // Dynamic state tracking (VK 1.0–1.4 core + EDS1/EDS2)
        b"vkCmdSetLineWidth" if elision => {
            Some((|d| &d.cmd_set_line_width, cmd_set_line_width as *const ()))
        }
        b"vkCmdSetDepthBias" if elision => {
            Some((|d| &d.cmd_set_depth_bias, cmd_set_depth_bias as *const ()))
        }
        b"vkCmdSetDepthBias2EXT" if elision => Some((
            |d| &d.cmd_set_depth_bias2_ext,
            cmd_set_depth_bias2_ext as *const (),
        )),
        b"vkCmdSetBlendConstants" if elision => Some((
            |d| &d.cmd_set_blend_constants,
            cmd_set_blend_constants as *const (),
        )),
        b"vkCmdSetDepthBounds" if elision => {
            Some((|d| &d.cmd_set_depth_bounds, cmd_set_depth_bounds as *const ()))
        }
        b"vkCmdSetStencilCompareMask" if elision => Some((
            |d| &d.cmd_set_stencil_compare_mask,
            cmd_set_stencil_compare_mask as *const (),
        )),
        b"vkCmdSetStencilWriteMask" if elision => Some((
            |d| &d.cmd_set_stencil_write_mask,
            cmd_set_stencil_write_mask as *const (),
        )),
        b"vkCmdSetStencilReference" if elision => Some((
            |d| &d.cmd_set_stencil_reference,
            cmd_set_stencil_reference as *const (),
        )),
        b"vkCmdSetCullMode" if elision => {
            Some((|d| &d.cmd_set_cull_mode, cmd_set_cull_mode as *const ()))
        }
        b"vkCmdSetCullModeEXT" if elision => {
            Some((|d| &d.cmd_set_cull_mode_ext, cmd_set_cull_mode_ext as *const ()))
        }
        b"vkCmdSetFrontFace" if elision => {
            Some((|d| &d.cmd_set_front_face, cmd_set_front_face as *const ()))
        }
        b"vkCmdSetFrontFaceEXT" if elision => {
            Some((|d| &d.cmd_set_front_face_ext, cmd_set_front_face_ext as *const ()))
        }
        b"vkCmdSetPrimitiveTopology" if elision => Some((
            |d| &d.cmd_set_primitive_topology,
            cmd_set_primitive_topology as *const (),
        )),
        b"vkCmdSetPrimitiveTopologyEXT" if elision => Some((
            |d| &d.cmd_set_primitive_topology_ext,
            cmd_set_primitive_topology_ext as *const (),
        )),
        b"vkCmdSetViewportWithCount" if elision => Some((
            |d| &d.cmd_set_viewport_with_count,
            cmd_set_viewport_with_count as *const (),
        )),
        b"vkCmdSetViewportWithCountEXT" if elision => Some((
            |d| &d.cmd_set_viewport_with_count_ext,
            cmd_set_viewport_with_count_ext as *const (),
        )),
        b"vkCmdSetScissorWithCount" if elision => Some((
            |d| &d.cmd_set_scissor_with_count,
            cmd_set_scissor_with_count as *const (),
        )),
        b"vkCmdSetScissorWithCountEXT" if elision => Some((
            |d| &d.cmd_set_scissor_with_count_ext,
            cmd_set_scissor_with_count_ext as *const (),
        )),
        b"vkCmdSetDepthTestEnable" if elision => Some((
            |d| &d.cmd_set_depth_test_enable,
            cmd_set_depth_test_enable as *const (),
        )),
        b"vkCmdSetDepthTestEnableEXT" if elision => Some((
            |d| &d.cmd_set_depth_test_enable_ext,
            cmd_set_depth_test_enable_ext as *const (),
        )),
        b"vkCmdSetDepthWriteEnable" if elision => Some((
            |d| &d.cmd_set_depth_write_enable,
            cmd_set_depth_write_enable as *const (),
        )),
        b"vkCmdSetDepthWriteEnableEXT" if elision => Some((
            |d| &d.cmd_set_depth_write_enable_ext,
            cmd_set_depth_write_enable_ext as *const (),
        )),
        b"vkCmdSetDepthCompareOp" if elision => Some((
            |d| &d.cmd_set_depth_compare_op,
            cmd_set_depth_compare_op as *const (),
        )),
        b"vkCmdSetDepthCompareOpEXT" if elision => Some((
            |d| &d.cmd_set_depth_compare_op_ext,
            cmd_set_depth_compare_op_ext as *const (),
        )),
        b"vkCmdSetDepthBoundsTestEnable" if elision => Some((
            |d| &d.cmd_set_depth_bounds_test_enable,
            cmd_set_depth_bounds_test_enable as *const (),
        )),
        b"vkCmdSetDepthBoundsTestEnableEXT" if elision => Some((
            |d| &d.cmd_set_depth_bounds_test_enable_ext,
            cmd_set_depth_bounds_test_enable_ext as *const (),
        )),
        b"vkCmdSetStencilTestEnable" if elision => Some((
            |d| &d.cmd_set_stencil_test_enable,
            cmd_set_stencil_test_enable as *const (),
        )),
        b"vkCmdSetStencilTestEnableEXT" if elision => Some((
            |d| &d.cmd_set_stencil_test_enable_ext,
            cmd_set_stencil_test_enable_ext as *const (),
        )),
        b"vkCmdSetStencilOp" if elision => {
            Some((|d| &d.cmd_set_stencil_op, cmd_set_stencil_op as *const ()))
        }
        b"vkCmdSetStencilOpEXT" if elision => {
            Some((|d| &d.cmd_set_stencil_op_ext, cmd_set_stencil_op_ext as *const ()))
        }
        b"vkCmdSetRasterizerDiscardEnable" if elision => Some((
            |d| &d.cmd_set_rasterizer_discard_enable,
            cmd_set_rasterizer_discard_enable as *const (),
        )),
        b"vkCmdSetRasterizerDiscardEnableEXT" if elision => Some((
            |d| &d.cmd_set_rasterizer_discard_enable_ext,
            cmd_set_rasterizer_discard_enable_ext as *const (),
        )),
        b"vkCmdSetDepthBiasEnable" if elision => Some((
            |d| &d.cmd_set_depth_bias_enable,
            cmd_set_depth_bias_enable as *const (),
        )),
        b"vkCmdSetDepthBiasEnableEXT" if elision => Some((
            |d| &d.cmd_set_depth_bias_enable_ext,
            cmd_set_depth_bias_enable_ext as *const (),
        )),
        b"vkCmdSetPrimitiveRestartEnable" if elision => Some((
            |d| &d.cmd_set_primitive_restart_enable,
            cmd_set_primitive_restart_enable as *const (),
        )),
        b"vkCmdSetPrimitiveRestartEnableEXT" if elision => Some((
            |d| &d.cmd_set_primitive_restart_enable_ext,
            cmd_set_primitive_restart_enable_ext as *const (),
        )),
        b"vkCmdSetPatchControlPointsEXT" if elision => Some((
            |d| &d.cmd_set_patch_control_points_ext,
            cmd_set_patch_control_points_ext as *const (),
        )),
        b"vkCmdSetLogicOpEXT" if elision => {
            Some((|d| &d.cmd_set_logic_op_ext, cmd_set_logic_op_ext as *const ()))
        }
        b"vkCmdSetLineStipple" if elision => {
            Some((|d| &d.cmd_set_line_stipple, cmd_set_line_stipple as *const ()))
        }
        b"vkCmdSetLineStippleKHR" if elision => Some((
            |d| &d.cmd_set_line_stipple_khr,
            cmd_set_line_stipple_khr as *const (),
        )),
        b"vkCmdSetLineStippleEXT" if elision => Some((
            |d| &d.cmd_set_line_stipple_ext,
            cmd_set_line_stipple_ext as *const (),
        )),

        // Pipeline & layout tracking
        b"vkCreateGraphicsPipelines" if elision => Some((
            |d| &d.create_graphics_pipelines,
            create_graphics_pipelines as *const (),
        )),
        b"vkDestroyPipeline" if elision => {
            Some((|d| &d.destroy_pipeline, destroy_pipeline as *const ()))
        }
        b"vkDestroyPipelineLayout" if elision => Some((
            |d| &d.destroy_pipeline_layout,
            destroy_pipeline_layout as *const (),
        )),

        // Transient MSAA & LAZILY_ALLOCATED memory
        b"vkCreateImage" if transient_active => Some((|d| &d.create_image, create_image as *const ())),
        b"vkDestroyImage" if transient_active => Some((|d| &d.destroy_image, destroy_image as *const ())),
        b"vkCreateImageView" if transient_active => {
            Some((|d| &d.create_image_view, create_image_view as *const ()))
        }
        b"vkGetImageMemoryRequirements" if transient_active => Some((
            |d| &d.get_image_memory_requirements,
            get_image_memory_requirements as *const (),
        )),
        b"vkGetImageMemoryRequirements2" if transient_active => Some((
            |d| &d.get_image_memory_requirements2,
            get_image_memory_requirements2 as *const (),
        )),
        b"vkGetImageMemoryRequirements2KHR" if transient_active => Some((
            |d| &d.get_image_memory_requirements2_khr,
            get_image_memory_requirements2_khr as *const (),
        )),
        b"vkGetDeviceImageMemoryRequirements" if transient_active => Some((
            |d| &d.get_device_image_memory_requirements,
            get_device_image_memory_requirements as *const (),
        )),
        b"vkGetDeviceImageMemoryRequirementsKHR" if transient_active => Some((
            |d| &d.get_device_image_memory_requirements_khr,
            get_device_image_memory_requirements_khr as *const (),
        )),
        b"vkAllocateMemory" if transient_active => {
            Some((|d| &d.allocate_memory, allocate_memory as *const ()))
        }

        // Transfer monitors (only relevant when opt-in strip-transfer creates stripped images)
        b"vkCmdCopyImage" if transient_active => {
            Some((|d| &d.cmd_copy_image, cmd_copy_image as *const ()))
        }
        b"vkCmdCopyImage2" if transient_active => {
            Some((|d| &d.cmd_copy_image2, cmd_copy_image2 as *const ()))
        }
        b"vkCmdCopyImage2KHR" if transient_active => {
            Some((|d| &d.cmd_copy_image2_khr, cmd_copy_image2_khr as *const ()))
        }
        b"vkCmdBlitImage" if transient_active => {
            Some((|d| &d.cmd_blit_image, cmd_blit_image as *const ()))
        }
        b"vkCmdBlitImage2" if transient_active => {
            Some((|d| &d.cmd_blit_image2, cmd_blit_image2 as *const ()))
        }
        b"vkCmdBlitImage2KHR" if transient_active => {
            Some((|d| &d.cmd_blit_image2_khr, cmd_blit_image2_khr as *const ()))
        }
        b"vkCmdResolveImage" if transient_active => {
            Some((|d| &d.cmd_resolve_image, cmd_resolve_image as *const ()))
        }
        b"vkCmdResolveImage2" if transient_active => {
            Some((|d| &d.cmd_resolve_image2, cmd_resolve_image2 as *const ()))
        }
        b"vkCmdResolveImage2KHR" if transient_active => Some((
            |d| &d.cmd_resolve_image2_khr,
            cmd_resolve_image2_khr as *const (),
        )),
        b"vkCmdCopyBufferToImage" if transient_active => Some((
            |d| &d.cmd_copy_buffer_to_image,
            cmd_copy_buffer_to_image as *const (),
        )),
        b"vkCmdCopyBufferToImage2" if transient_active => Some((
            |d| &d.cmd_copy_buffer_to_image2,
            cmd_copy_buffer_to_image2 as *const (),
        )),
        b"vkCmdCopyBufferToImage2KHR" if transient_active => Some((
            |d| &d.cmd_copy_buffer_to_image2_khr,
            cmd_copy_buffer_to_image2_khr as *const (),
        )),
        b"vkCmdCopyImageToBuffer" if transient_active => Some((
            |d| &d.cmd_copy_image_to_buffer,
            cmd_copy_image_to_buffer as *const (),
        )),
        b"vkCmdCopyImageToBuffer2" if transient_active => Some((
            |d| &d.cmd_copy_image_to_buffer2,
            cmd_copy_image_to_buffer2 as *const (),
        )),
        b"vkCmdCopyImageToBuffer2KHR" if transient_active => Some((
            |d| &d.cmd_copy_image_to_buffer2_khr,
            cmd_copy_image_to_buffer2_khr as *const (),
        )),
        b"vkCmdClearColorImage" if transient_active => Some((
            |d| &d.cmd_clear_color_image,
            cmd_clear_color_image as *const (),
        )),
        b"vkCmdClearDepthStencilImage" if transient_active => Some((
            |d| &d.cmd_clear_depth_stencil_image,
            cmd_clear_depth_stencil_image as *const (),
        )),
        _ => None,
    };

    let Some((slot, ours)) = matched else {
        // M5 fail-closed: if the app resolved a non-null unmodeled `vkCmdSet*`,
        // `vkCmdBind*`, `vkCmdPush*`, or `vkCmdExecute*` extension command,
        // disable the matching elision category on this device (or globally for
        // `vkGetInstanceProcAddr`).
        if elision {
            let disable = unmodeled_command_disable_mask(name);
            if disable != 0 {
                if !device.is_null() {
                    let dev = get_or_create_device(device as usize);
                    dev.elision_disabled.fetch_or(disable, Ordering::Release);
                    DEVICES_ELISION_DISABLED_EVER.fetch_or(disable, Ordering::Relaxed);
                } else {
                    GLOBAL_ELISION_DISABLED.fetch_or(disable, Ordering::Release);
                }
            }
        }
        return None;
    };

    if !device.is_null() {
        let dev = get_or_create_device(device as usize);
        slot(&dev.dispatch).store(host as usize, Ordering::Relaxed);
    } else {
        slot(&INSTANCE_DISPATCH).store(host as usize, Ordering::Relaxed);
    }
    Some(ours as *mut c_void)
}

// ------------------------------------------------------------------ lifecycle hooks

extern "C" fn destroy_device(device: *mut c_void, allocator: *const c_void) {
    let key = device as usize;
    let removed = if key != 0 {
        devices_map()
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&key)
    } else {
        None
    };

    let next_fn = if let Some(dev) = removed {
        cmd_table().remove_all_for_device(key);
        dev.pipeline_dyn.clear();
        dev.pool_cmds
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
        dev.transient_format_decisions
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
        let n_transient = {
            let mut map = dev
                .transient_images
                .write()
                .unwrap_or_else(|e| e.into_inner());
            let n = map.len();
            map.clear();
            n
        };
        if n_transient > 0 {
            LIVE_TRANSIENT_IMAGES.fetch_sub(n_transient, Ordering::Relaxed);
        }
        dev.resolve(|d| &d.destroy_device)
    } else {
        INSTANCE_DISPATCH.destroy_device.load(Ordering::Relaxed)
    };

    // SAFETY: resolved from Vulkan for `vkDestroyDevice`.
    if let Some(f) = unsafe { as_fn::<extern "C" fn(*mut c_void, *const c_void)>(next_fn) } {
        f(device, allocator);
    } else {
        warn_missing_proc("vkDestroyDevice");
    }
}

extern "C" fn allocate_command_buffers(
    device: *mut c_void,
    p_allocate_info: *const c_void,
    p_command_buffers: *mut *mut c_void,
) -> i32 {
    let (dev_opt, next_fn) = resolve_for_device(device as usize, |d| &d.allocate_command_buffers);
    // SAFETY: resolved from Vulkan for `vkAllocateCommandBuffers`.
    let Some(f) = (unsafe {
        as_fn::<extern "C" fn(*mut c_void, *const c_void, *mut *mut c_void) -> i32>(next_fn)
    }) else {
        warn_missing_proc("vkAllocateCommandBuffers");
        return VK_ERROR_INITIALIZATION_FAILED;
    };
    let rc = f(device, p_allocate_info, p_command_buffers);
    if rc == VK_SUCCESS && !p_allocate_info.is_null() && !p_command_buffers.is_null() {
        let pool: u64 = read_unaligned_offset(p_allocate_info, 16);
        let count: u32 = read_unaligned_offset(p_allocate_info, 28);
        if count > 0 {
            let dev = dev_opt.unwrap_or_else(|| get_or_create_device(device as usize));
            // SAFETY: `vkAllocateCommandBuffers` succeeded and populated `count` handles.
            let cbs = unsafe { std::slice::from_raw_parts(p_command_buffers, count as usize) };
            for &cb in cbs {
                if !cb.is_null() {
                    cmd_table().insert(cb as usize, dev.clone());
                }
            }
            if pool != 0 {
                let mut pools = dev.pool_cmds.lock().unwrap_or_else(|e| e.into_inner());
                let set = pools.entry(pool).or_default();
                for &cb in cbs {
                    if !cb.is_null() {
                        set.insert(cb as usize);
                    }
                }
            }
        }
    }
    rc
}

extern "C" fn begin_command_buffer(cb: *mut c_void, p_begin_info: *const c_void) -> i32 {
    let (_, next_fn) = with_cb(
        cb,
        |d| &d.begin_command_buffer,
        |_dev, st| {
            STATS.merge_cmd(st.stats.take());
            st.reset_state();
        },
    );
    // SAFETY: resolved from Vulkan for `vkBeginCommandBuffer`.
    let Some(f) = (unsafe { as_fn::<extern "C" fn(*mut c_void, *const c_void) -> i32>(next_fn) })
    else {
        warn_missing_proc("vkBeginCommandBuffer");
        return VK_ERROR_INITIALIZATION_FAILED;
    };
    f(cb, p_begin_info)
}

extern "C" fn end_command_buffer(cb: *mut c_void) -> i32 {
    let (_, next_fn) = with_cb(
        cb,
        |d| &d.end_command_buffer,
        |_dev, st| {
            STATS.merge_cmd(st.stats.take());
            st.reset_state();
        },
    );
    // SAFETY: resolved from Vulkan for `vkEndCommandBuffer`.
    let Some(f) = (unsafe { as_fn::<extern "C" fn(*mut c_void) -> i32>(next_fn) }) else {
        warn_missing_proc("vkEndCommandBuffer");
        return VK_ERROR_INITIALIZATION_FAILED;
    };
    f(cb)
}

extern "C" fn reset_command_buffer(cb: *mut c_void, flags: u32) -> i32 {
    let (_, next_fn) = with_cb(
        cb,
        |d| &d.reset_command_buffer,
        |_dev, st| {
            STATS.merge_cmd(st.stats.take());
            st.reset_state();
        },
    );
    // SAFETY: resolved from Vulkan for `vkResetCommandBuffer`.
    let Some(f) = (unsafe { as_fn::<extern "C" fn(*mut c_void, u32) -> i32>(next_fn) }) else {
        warn_missing_proc("vkResetCommandBuffer");
        return VK_ERROR_INITIALIZATION_FAILED;
    };
    f(cb, flags)
}

extern "C" fn free_command_buffers(
    device: *mut c_void,
    command_pool: u64,
    count: u32,
    p_command_buffers: *const *mut c_void,
) {
    let (dev_opt, next_fn) = resolve_for_device(device as usize, |d| &d.free_command_buffers);
    if count > 0 && !p_command_buffers.is_null() {
        // SAFETY: caller provides `count` handles per `vkFreeCommandBuffers`.
        let cbs = unsafe { std::slice::from_raw_parts(p_command_buffers, count as usize) };
        for &cb in cbs {
            if !cb.is_null() {
                cmd_table().remove(cb as usize);
            }
        }
        if let Some(dev) = dev_opt {
            if command_pool != 0 {
                let mut pools = dev.pool_cmds.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(set) = pools.get_mut(&command_pool) {
                    for &cb in cbs {
                        let key = cb as usize;
                        if key != 0 {
                            set.remove(&key);
                        }
                    }
                }
            }
        }
    }
    // SAFETY: resolved from Vulkan for `vkFreeCommandBuffers`.
    let f = unsafe { as_fn::<extern "C" fn(*mut c_void, u64, u32, *const *mut c_void)>(next_fn) };
    if let Some(f) = f {
        f(device, command_pool, count, p_command_buffers);
    } else {
        warn_missing_proc("vkFreeCommandBuffers");
    }
}

extern "C" fn reset_command_pool(device: *mut c_void, command_pool: u64, flags: u32) -> i32 {
    let (dev_opt, next_fn) = resolve_for_device(device as usize, |d| &d.reset_command_pool);
    if let Some(dev) = dev_opt {
        if command_pool != 0 {
            let cbs: Vec<usize> = {
                let pools = dev.pool_cmds.lock().unwrap_or_else(|e| e.into_inner());
                pools
                    .get(&command_pool)
                    .map(|s| s.iter().copied().collect())
                    .unwrap_or_default()
            };
            for cb_addr in cbs {
                if let Some(node) = cmd_table().get(cb_addr) {
                    node.state.with(|st| {
                        STATS.merge_cmd(st.stats.take());
                        st.reset_state();
                    });
                }
            }
        }
    }
    // SAFETY: resolved from Vulkan for `vkResetCommandPool`.
    let Some(f) = (unsafe { as_fn::<extern "C" fn(*mut c_void, u64, u32) -> i32>(next_fn) }) else {
        warn_missing_proc("vkResetCommandPool");
        return VK_ERROR_INITIALIZATION_FAILED;
    };
    f(device, command_pool, flags)
}

extern "C" fn destroy_command_pool(
    device: *mut c_void,
    command_pool: u64,
    allocator: *const c_void,
) {
    let (dev_opt, next_fn) = resolve_for_device(device as usize, |d| &d.destroy_command_pool);
    if let Some(dev) = dev_opt {
        if command_pool != 0 {
            let cbs = {
                let mut pools = dev.pool_cmds.lock().unwrap_or_else(|e| e.into_inner());
                pools.remove(&command_pool).unwrap_or_default()
            };
            for cb_addr in cbs {
                cmd_table().remove(cb_addr);
            }
        }
    }
    // SAFETY: resolved from Vulkan for `vkDestroyCommandPool`.
    if let Some(f) = unsafe { as_fn::<extern "C" fn(*mut c_void, u64, *const c_void)>(next_fn) } {
        f(device, command_pool, allocator);
    } else {
        warn_missing_proc("vkDestroyCommandPool");
    }
}

// ------------------------------------------------------------------ state-bind elision hooks

extern "C" fn cmd_bind_pipeline(cb: *mut c_void, bind_point: i32, pipeline: u64) {
    let (action, next_fn) = with_cb(
        cb,
        |d| &d.cmd_bind_pipeline,
        |dev, st| {
            let p_epoch = dev.pipeline_epoch.load(Ordering::Acquire);
            let disabled = dev.elision_disabled_mask();
            let allow_elide = match bind_point {
                VK_PIPELINE_BIND_POINT_GRAPHICS => (disabled & DISABLE_GFX_PIPELINE) == 0,
                VK_PIPELINE_BIND_POINT_COMPUTE => (disabled & DISABLE_COMPUTE_PIPELINE) == 0,
                _ => false,
            };
            let dyn_mask = if bind_point == VK_PIPELINE_BIND_POINT_GRAPHICS {
                if let Some(cached) = st.lookup_cached_pipeline_dyn_mask(p_epoch, pipeline) {
                    cached
                } else if dev.has_registered_pipelines.load(Ordering::Acquire) {
                    let mask = dev.pipeline_dyn.get(pipeline);
                    st.cache_pipeline_dyn_mask(p_epoch, pipeline, mask);
                    mask
                } else {
                    0
                }
            } else {
                0
            };
            st.bind_pipeline(p_epoch, bind_point, pipeline, dyn_mask, allow_elide)
        },
    );
    if action == Some(BindAction::Elide) {
        return;
    }
    // SAFETY: resolved from Vulkan for `vkCmdBindPipeline`.
    if let Some(f) = unsafe { as_fn::<extern "C" fn(*mut c_void, i32, u64)>(next_fn) } {
        f(cb, bind_point, pipeline);
    } else {
        warn_missing_proc("vkCmdBindPipeline");
    }
}

extern "C" fn cmd_set_viewport(
    cb: *mut c_void,
    first_viewport: u32,
    viewport_count: u32,
    p_viewports: *const c_void,
) {
    let first_vp = if first_viewport == 0 && viewport_count >= 1 && !p_viewports.is_null() {
        // SAFETY: `p_viewports` holds at least `viewport_count >= 1` 24-byte `VkViewport`s.
        Some(unsafe { std::ptr::read_unaligned(p_viewports as *const [u8; 24]) })
    } else {
        None
    };
    let (action, next_fn) = with_cb(
        cb,
        |d| &d.cmd_set_viewport,
        |dev, st| {
            let allow_elide = (dev.elision_disabled_mask() & DISABLE_VIEWPORT) == 0;
            st.set_viewport(first_viewport, viewport_count, first_vp, allow_elide)
        },
    );
    if action == Some(BindAction::Elide) {
        return;
    }
    // SAFETY: resolved from Vulkan for `vkCmdSetViewport`.
    let f = unsafe { as_fn::<extern "C" fn(*mut c_void, u32, u32, *const c_void)>(next_fn) };
    if let Some(f) = f {
        f(cb, first_viewport, viewport_count, p_viewports);
    } else {
        warn_missing_proc("vkCmdSetViewport");
    }
}

extern "C" fn cmd_set_scissor(
    cb: *mut c_void,
    first_scissor: u32,
    scissor_count: u32,
    p_scissors: *const c_void,
) {
    let first_sc = if first_scissor == 0 && scissor_count >= 1 && !p_scissors.is_null() {
        // SAFETY: `p_scissors` holds at least `scissor_count >= 1` 16-byte `VkRect2D`s.
        Some(unsafe { std::ptr::read_unaligned(p_scissors as *const [u8; 16]) })
    } else {
        None
    };
    let (action, next_fn) = with_cb(
        cb,
        |d| &d.cmd_set_scissor,
        |dev, st| {
            let allow_elide = (dev.elision_disabled_mask() & DISABLE_SCISSOR) == 0;
            st.set_scissor(first_scissor, scissor_count, first_sc, allow_elide)
        },
    );
    if action == Some(BindAction::Elide) {
        return;
    }
    // SAFETY: resolved from Vulkan for `vkCmdSetScissor`.
    let f = unsafe { as_fn::<extern "C" fn(*mut c_void, u32, u32, *const c_void)>(next_fn) };
    if let Some(f) = f {
        f(cb, first_scissor, scissor_count, p_scissors);
    } else {
        warn_missing_proc("vkCmdSetScissor");
    }
}

extern "C" fn cmd_bind_index_buffer(cb: *mut c_void, buffer: u64, offset: u64, index_type: i32) {
    let (action, next_fn) = with_cb(
        cb,
        |d| &d.cmd_bind_index_buffer,
        |dev, st| {
            if (dev.elision_disabled_mask() & DISABLE_IB) != 0 {
                st.on_bind_index_buffer2();
                BindAction::Forward
            } else {
                st.bind_index_buffer(buffer, offset, index_type)
            }
        },
    );
    if action == Some(BindAction::Elide) {
        return;
    }
    // SAFETY: resolved from Vulkan for `vkCmdBindIndexBuffer`.
    if let Some(f) = unsafe { as_fn::<extern "C" fn(*mut c_void, u64, u64, i32)>(next_fn) } {
        f(cb, buffer, offset, index_type);
    } else {
        warn_missing_proc("vkCmdBindIndexBuffer");
    }
}

extern "C" fn cmd_bind_vertex_buffers(
    cb: *mut c_void,
    first_binding: u32,
    binding_count: u32,
    p_buffers: *const u64,
    p_offsets: *const u64,
) {
    let (buffers, offsets): (&[u64], &[u64]) =
        if binding_count == 0 || p_buffers.is_null() || p_offsets.is_null() {
            (&[], &[])
        } else {
            // SAFETY: caller provides `binding_count` entries in both arrays.
            unsafe {
                (
                    std::slice::from_raw_parts(p_buffers, binding_count as usize),
                    std::slice::from_raw_parts(p_offsets, binding_count as usize),
                )
            }
        };
    let (action, next_fn) = with_cb(
        cb,
        |d| &d.cmd_bind_vertex_buffers,
        |dev, st| {
            if (dev.elision_disabled_mask() & DISABLE_VB) != 0 {
                st.on_bind_vertex_buffers2(first_binding, binding_count, false);
                BindAction::Forward
            } else {
                st.bind_vertex_buffers(first_binding, buffers, offsets)
            }
        },
    );
    if action == Some(BindAction::Elide) {
        return;
    }
    // SAFETY: resolved from Vulkan for `vkCmdBindVertexBuffers`.
    if let Some(f) = unsafe {
        as_fn::<extern "C" fn(*mut c_void, u32, u32, *const u64, *const u64)>(next_fn)
    } {
        f(cb, first_binding, binding_count, p_buffers, p_offsets);
    } else {
        warn_missing_proc("vkCmdBindVertexBuffers");
    }
}

extern "C" fn cmd_bind_descriptor_sets(
    cb: *mut c_void,
    bind_point: i32,
    layout: u64,
    first_set: u32,
    descriptor_set_count: u32,
    p_descriptor_sets: *const u64,
    dynamic_offset_count: u32,
    p_dynamic_offsets: *const u32,
) {
    let sets: &[u64] = if descriptor_set_count == 0 || p_descriptor_sets.is_null() {
        &[]
    } else {
        // SAFETY: caller provides `descriptor_set_count` handles.
        unsafe { std::slice::from_raw_parts(p_descriptor_sets, descriptor_set_count as usize) }
    };
    let dyn_offsets: &[u32] = if dynamic_offset_count == 0 || p_dynamic_offsets.is_null() {
        &[]
    } else {
        // SAFETY: caller provides `dynamic_offset_count` offsets.
        unsafe { std::slice::from_raw_parts(p_dynamic_offsets, dynamic_offset_count as usize) }
    };
    let (action, next_fn) = with_cb(
        cb,
        |d| &d.cmd_bind_descriptor_sets,
        |dev, st| {
            if (dev.elision_disabled_mask() & DISABLE_DESC) != 0 {
                st.on_descriptors_invalidated(Some(bind_point));
                BindAction::Forward
            } else {
                let l_epoch = dev.layout_epoch.load(Ordering::Acquire);
                st.bind_descriptor_sets(l_epoch, bind_point, layout, first_set, sets, dyn_offsets)
            }
        },
    );
    if action == Some(BindAction::Elide) {
        return;
    }
    // SAFETY: resolved from Vulkan for `vkCmdBindDescriptorSets`.
    if let Some(f) = unsafe {
        as_fn::<
            extern "C" fn(*mut c_void, i32, u64, u32, u32, *const u64, u32, *const u32),
        >(next_fn)
    } {
        f(
            cb,
            bind_point,
            layout,
            first_set,
            descriptor_set_count,
            p_descriptor_sets,
            dynamic_offset_count,
            p_dynamic_offsets,
        );
    } else {
        warn_missing_proc("vkCmdBindDescriptorSets");
    }
}

// ------------------------------------------------------------------ boundary, invalidation & dyn-state macros

#[inline]
fn reset_cb_state(cb: *mut c_void, slot: impl Fn(&DeviceDispatch) -> &AtomicUsize) -> usize {
    with_cb(cb, slot, |_dev, st| st.reset_state()).1
}

macro_rules! reset_hook {
    ($fn_name:ident, $slot:ident, $vk:literal, ($($arg:ident: $ty:ty),*)) => {
        extern "C" fn $fn_name(cb: *mut c_void $(, $arg: $ty)*) {
            let next_fn = reset_cb_state(cb, |d| &d.$slot);
            // SAFETY: exact C ABI signature for `$vk`.
            if let Some(f) = unsafe { as_fn::<extern "C" fn(*mut c_void $(, $ty)*)>(next_fn) } {
                f(cb $(, $arg)*);
            } else {
                warn_missing_proc($vk);
            }
        }
    };
}

reset_hook!(cmd_begin_render_pass, cmd_begin_render_pass, "vkCmdBeginRenderPass", (info: *const c_void, contents: i32));
reset_hook!(cmd_begin_render_pass2, cmd_begin_render_pass2, "vkCmdBeginRenderPass2", (info: *const c_void, sub: *const c_void));
reset_hook!(cmd_begin_render_pass2_khr, cmd_begin_render_pass2_khr, "vkCmdBeginRenderPass2KHR", (info: *const c_void, sub: *const c_void));
reset_hook!(cmd_next_subpass, cmd_next_subpass, "vkCmdNextSubpass", (contents: i32));
reset_hook!(cmd_next_subpass2, cmd_next_subpass2, "vkCmdNextSubpass2", (a: *const c_void, b: *const c_void));
reset_hook!(cmd_next_subpass2_khr, cmd_next_subpass2_khr, "vkCmdNextSubpass2KHR", (a: *const c_void, b: *const c_void));
reset_hook!(cmd_end_render_pass, cmd_end_render_pass, "vkCmdEndRenderPass", ());
reset_hook!(cmd_end_render_pass2, cmd_end_render_pass2, "vkCmdEndRenderPass2", (info: *const c_void));
reset_hook!(cmd_end_render_pass2_khr, cmd_end_render_pass2_khr, "vkCmdEndRenderPass2KHR", (info: *const c_void));
reset_hook!(cmd_begin_rendering, cmd_begin_rendering, "vkCmdBeginRendering", (info: *const c_void));
reset_hook!(cmd_begin_rendering_khr, cmd_begin_rendering_khr, "vkCmdBeginRenderingKHR", (info: *const c_void));
reset_hook!(cmd_end_rendering, cmd_end_rendering, "vkCmdEndRendering", ());
reset_hook!(cmd_end_rendering_khr, cmd_end_rendering_khr, "vkCmdEndRenderingKHR", ());
reset_hook!(cmd_execute_generated_commands_ext, cmd_execute_generated_commands_ext, "vkCmdExecuteGeneratedCommandsEXT", (pre: u32, info: *const c_void));
reset_hook!(cmd_execute_generated_commands_nv, cmd_execute_generated_commands_nv, "vkCmdExecuteGeneratedCommandsNV", (pre: u32, info: *const c_void));

extern "C" fn cmd_execute_commands(cb: *mut c_void, count: u32, p_cbs: *const *mut c_void) {
    let (_, next_fn) = with_cb(cb, |d| &d.cmd_execute_commands, |_dev, st| {
        st.on_execute_commands(count);
    });
    // SAFETY: resolved from Vulkan for `vkCmdExecuteCommands`.
    let f = unsafe { as_fn::<extern "C" fn(*mut c_void, u32, *const *mut c_void)>(next_fn) };
    if let Some(f) = f {
        f(cb, count, p_cbs);
    } else {
        warn_missing_proc("vkCmdExecuteCommands");
    }
}

extern "C" fn cmd_bind_shaders_ext(
    cb: *mut c_void,
    stage_count: u32,
    p_stages: *const u32,
    p_shaders: *const u64,
) {
    let (_, next_fn) = with_cb(cb, |d| &d.cmd_bind_shaders_ext, |_dev, st| st.on_bind_shaders());
    // SAFETY: resolved from Vulkan for `vkCmdBindShadersEXT`.
    let f = unsafe { as_fn::<extern "C" fn(*mut c_void, u32, *const u32, *const u64)>(next_fn) };
    if let Some(f) = f {
        f(cb, stage_count, p_stages, p_shaders);
    } else {
        warn_missing_proc("vkCmdBindShadersEXT");
    }
}

macro_rules! ib2_hook {
    ($fn_name:ident, $slot:ident, $vk:literal) => {
        extern "C" fn $fn_name(cb: *mut c_void, buf: u64, off: u64, size: u64, ty: i32) {
            let (_, next_fn) = with_cb(cb, |d| &d.$slot, |_dev, st| st.on_bind_index_buffer2());
            // SAFETY: exact C ABI signature for `$vk`.
            if let Some(f) = unsafe { as_fn::<extern "C" fn(*mut c_void, u64, u64, u64, i32)>(next_fn) } {
                f(cb, buf, off, size, ty);
            } else {
                warn_missing_proc($vk);
            }
        }
    };
}
ib2_hook!(cmd_bind_index_buffer2, cmd_bind_index_buffer2, "vkCmdBindIndexBuffer2");
ib2_hook!(cmd_bind_index_buffer2_khr, cmd_bind_index_buffer2_khr, "vkCmdBindIndexBuffer2KHR");

macro_rules! vb2_hook {
    ($fn_name:ident, $slot:ident, $vk:literal) => {
        extern "C" fn $fn_name(
            cb: *mut c_void,
            first: u32,
            cnt: u32,
            bufs: *const u64,
            offs: *const u64,
            sizes: *const u64,
            strides: *const u64,
        ) {
            let (_, next_fn) = with_cb(cb, |d| &d.$slot, |_dev, st| {
                st.on_bind_vertex_buffers2(first, cnt, !strides.is_null());
            });
            // SAFETY: exact C ABI signature for `$vk`.
            if let Some(f) = unsafe {
                as_fn::<extern "C" fn(*mut c_void, u32, u32, *const u64, *const u64, *const u64, *const u64)>(next_fn)
            } {
                f(cb, first, cnt, bufs, offs, sizes, strides);
            } else {
                warn_missing_proc($vk);
            }
        }
    };
}
vb2_hook!(cmd_bind_vertex_buffers2, cmd_bind_vertex_buffers2, "vkCmdBindVertexBuffers2");
vb2_hook!(cmd_bind_vertex_buffers2_ext, cmd_bind_vertex_buffers2_ext, "vkCmdBindVertexBuffers2EXT");

extern "C" fn cmd_push_constants(
    cb: *mut c_void,
    layout: u64,
    stage_flags: u32,
    offset: u32,
    size: u32,
    p_values: *const c_void,
) {
    let (_, next_fn) = with_cb(cb, |d| &d.cmd_push_constants, |dev, st| {
        let l_epoch = dev.layout_epoch.load(Ordering::Acquire);
        st.on_push_constants(l_epoch, layout);
    });
    // SAFETY: resolved from Vulkan for `vkCmdPushConstants`.
    let f = unsafe {
        as_fn::<extern "C" fn(*mut c_void, u64, u32, u32, u32, *const c_void)>(next_fn)
    };
    if let Some(f) = f {
        f(cb, layout, stage_flags, offset, size, p_values);
    } else {
        warn_missing_proc("vkCmdPushConstants");
    }
}

macro_rules! desc_invalidate_ptr_hook {
    ($fn_name:ident, $slot:ident, $vk:literal) => {
        extern "C" fn $fn_name(cb: *mut c_void, info: *const c_void) {
            let (_, next_fn) = with_cb(cb, |d| &d.$slot, |_dev, st| st.on_descriptors_invalidated(None));
            // SAFETY: exact C ABI signature for `$vk`.
            if let Some(f) = unsafe { as_fn::<extern "C" fn(*mut c_void, *const c_void)>(next_fn) } {
                f(cb, info);
            } else {
                warn_missing_proc($vk);
            }
        }
    };
}

desc_invalidate_ptr_hook!(cmd_push_constants2, cmd_push_constants2, "vkCmdPushConstants2");
desc_invalidate_ptr_hook!(cmd_push_constants2_khr, cmd_push_constants2_khr, "vkCmdPushConstants2KHR");
desc_invalidate_ptr_hook!(cmd_bind_descriptor_sets2, cmd_bind_descriptor_sets2, "vkCmdBindDescriptorSets2");
desc_invalidate_ptr_hook!(cmd_bind_descriptor_sets2_khr, cmd_bind_descriptor_sets2_khr, "vkCmdBindDescriptorSets2KHR");
desc_invalidate_ptr_hook!(cmd_push_descriptor_set2, cmd_push_descriptor_set2, "vkCmdPushDescriptorSet2");
desc_invalidate_ptr_hook!(cmd_push_descriptor_set2_khr, cmd_push_descriptor_set2_khr, "vkCmdPushDescriptorSet2KHR");
desc_invalidate_ptr_hook!(cmd_push_descriptor_set_with_template2, cmd_push_descriptor_set_with_template2, "vkCmdPushDescriptorSetWithTemplate2");
desc_invalidate_ptr_hook!(cmd_push_descriptor_set_with_template2_khr, cmd_push_descriptor_set_with_template2_khr, "vkCmdPushDescriptorSetWithTemplate2KHR");
desc_invalidate_ptr_hook!(cmd_set_descriptor_buffer_offsets2_ext, cmd_set_descriptor_buffer_offsets2_ext, "vkCmdSetDescriptorBufferOffsets2EXT");
desc_invalidate_ptr_hook!(cmd_bind_descriptor_buffer_embedded_samplers2_ext, cmd_bind_descriptor_buffer_embedded_samplers2_ext, "vkCmdBindDescriptorBufferEmbeddedSamplers2EXT");

macro_rules! desc_invalidate_bp_hook {
    ($fn_name:ident, $slot:ident, $vk:literal, ($($arg:ident: $ty:ty),*)) => {
        extern "C" fn $fn_name(cb: *mut c_void, bp: i32 $(, $arg: $ty)*) {
            let (_, next_fn) = with_cb(cb, |d| &d.$slot, |_dev, st| st.on_descriptors_invalidated(Some(bp)));
            // SAFETY: exact C ABI signature for `$vk`.
            if let Some(f) = unsafe { as_fn::<extern "C" fn(*mut c_void, i32 $(, $ty)*)>(next_fn) } {
                f(cb, bp $(, $arg)*);
            } else {
                warn_missing_proc($vk);
            }
        }
    };
}
desc_invalidate_bp_hook!(cmd_push_descriptor_set, cmd_push_descriptor_set, "vkCmdPushDescriptorSet", (layout: u64, set: u32, cnt: u32, writes: *const c_void));
desc_invalidate_bp_hook!(cmd_push_descriptor_set_khr, cmd_push_descriptor_set_khr, "vkCmdPushDescriptorSetKHR", (layout: u64, set: u32, cnt: u32, writes: *const c_void));
desc_invalidate_bp_hook!(cmd_set_descriptor_buffer_offsets_ext, cmd_set_descriptor_buffer_offsets_ext, "vkCmdSetDescriptorBufferOffsetsEXT", (layout: u64, first: u32, cnt: u32, idxs: *const u32, offs: *const u64));
desc_invalidate_bp_hook!(cmd_bind_descriptor_buffer_embedded_samplers_ext, cmd_bind_descriptor_buffer_embedded_samplers_ext, "vkCmdBindDescriptorBufferEmbeddedSamplersEXT", (layout: u64, set: u32));

macro_rules! push_tmpl_hook {
    ($fn_name:ident, $slot:ident, $vk:literal) => {
        extern "C" fn $fn_name(cb: *mut c_void, tmpl: u64, layout: u64, set: u32, data: *const c_void) {
            let (_, next_fn) = with_cb(cb, |d| &d.$slot, |_dev, st| st.on_descriptors_invalidated(None));
            // SAFETY: exact C ABI signature for `$vk`.
            if let Some(f) = unsafe { as_fn::<extern "C" fn(*mut c_void, u64, u64, u32, *const c_void)>(next_fn) } {
                f(cb, tmpl, layout, set, data);
            } else {
                warn_missing_proc($vk);
            }
        }
    };
}
push_tmpl_hook!(cmd_push_descriptor_set_with_template, cmd_push_descriptor_set_with_template, "vkCmdPushDescriptorSetWithTemplate");
push_tmpl_hook!(cmd_push_descriptor_set_with_template_khr, cmd_push_descriptor_set_with_template_khr, "vkCmdPushDescriptorSetWithTemplateKHR");

macro_rules! dyn_hook {
    ($fn_name:ident, $slot:ident, $vk:literal, $bit:expr, ($($arg:ident: $ty:ty),*)) => {
        extern "C" fn $fn_name(cb: *mut c_void $(, $arg: $ty)*) {
            let (_, next_fn) = with_cb(cb, |d| &d.$slot, |_dev, st| st.on_dynamic_state_set($bit));
            // SAFETY: exact C ABI signature for `$vk`.
            if let Some(f) = unsafe { as_fn::<extern "C" fn(*mut c_void $(, $ty)*)>(next_fn) } {
                f(cb $(, $arg)*);
            } else {
                warn_missing_proc($vk);
            }
        }
    };
}

dyn_hook!(cmd_set_line_width, cmd_set_line_width, "vkCmdSetLineWidth", DYN_LINE_WIDTH, (w: f32));
dyn_hook!(cmd_set_depth_bias, cmd_set_depth_bias, "vkCmdSetDepthBias", DYN_DEPTH_BIAS, (c: f32, cl: f32, s: f32));
dyn_hook!(cmd_set_depth_bias2_ext, cmd_set_depth_bias2_ext, "vkCmdSetDepthBias2EXT", DYN_DEPTH_BIAS, (info: *const c_void));
dyn_hook!(cmd_set_blend_constants, cmd_set_blend_constants, "vkCmdSetBlendConstants", DYN_BLEND_CONSTANTS, (c: *const f32));
dyn_hook!(cmd_set_depth_bounds, cmd_set_depth_bounds, "vkCmdSetDepthBounds", DYN_DEPTH_BOUNDS, (lo: f32, hi: f32));
dyn_hook!(cmd_set_stencil_compare_mask, cmd_set_stencil_compare_mask, "vkCmdSetStencilCompareMask", DYN_STENCIL_COMPARE_MASK, (f: u32, m: u32));
dyn_hook!(cmd_set_stencil_write_mask, cmd_set_stencil_write_mask, "vkCmdSetStencilWriteMask", DYN_STENCIL_WRITE_MASK, (f: u32, m: u32));
dyn_hook!(cmd_set_stencil_reference, cmd_set_stencil_reference, "vkCmdSetStencilReference", DYN_STENCIL_REFERENCE, (f: u32, r: u32));
dyn_hook!(cmd_set_cull_mode, cmd_set_cull_mode, "vkCmdSetCullMode", DYN_CULL_MODE, (m: u32));
dyn_hook!(cmd_set_cull_mode_ext, cmd_set_cull_mode_ext, "vkCmdSetCullModeEXT", DYN_CULL_MODE, (m: u32));
dyn_hook!(cmd_set_front_face, cmd_set_front_face, "vkCmdSetFrontFace", DYN_FRONT_FACE, (f: i32));
dyn_hook!(cmd_set_front_face_ext, cmd_set_front_face_ext, "vkCmdSetFrontFaceEXT", DYN_FRONT_FACE, (f: i32));
dyn_hook!(cmd_set_primitive_topology, cmd_set_primitive_topology, "vkCmdSetPrimitiveTopology", DYN_PRIMITIVE_TOPOLOGY, (t: i32));
dyn_hook!(cmd_set_primitive_topology_ext, cmd_set_primitive_topology_ext, "vkCmdSetPrimitiveTopologyEXT", DYN_PRIMITIVE_TOPOLOGY, (t: i32));
dyn_hook!(cmd_set_viewport_with_count, cmd_set_viewport_with_count, "vkCmdSetViewportWithCount", DYN_VIEWPORT_WITH_COUNT, (c: u32, p: *const c_void));
dyn_hook!(cmd_set_viewport_with_count_ext, cmd_set_viewport_with_count_ext, "vkCmdSetViewportWithCountEXT", DYN_VIEWPORT_WITH_COUNT, (c: u32, p: *const c_void));
dyn_hook!(cmd_set_scissor_with_count, cmd_set_scissor_with_count, "vkCmdSetScissorWithCount", DYN_SCISSOR_WITH_COUNT, (c: u32, p: *const c_void));
dyn_hook!(cmd_set_scissor_with_count_ext, cmd_set_scissor_with_count_ext, "vkCmdSetScissorWithCountEXT", DYN_SCISSOR_WITH_COUNT, (c: u32, p: *const c_void));
dyn_hook!(cmd_set_depth_test_enable, cmd_set_depth_test_enable, "vkCmdSetDepthTestEnable", DYN_DEPTH_TEST_ENABLE, (e: u32));
dyn_hook!(cmd_set_depth_test_enable_ext, cmd_set_depth_test_enable_ext, "vkCmdSetDepthTestEnableEXT", DYN_DEPTH_TEST_ENABLE, (e: u32));
dyn_hook!(cmd_set_depth_write_enable, cmd_set_depth_write_enable, "vkCmdSetDepthWriteEnable", DYN_DEPTH_WRITE_ENABLE, (e: u32));
dyn_hook!(cmd_set_depth_write_enable_ext, cmd_set_depth_write_enable_ext, "vkCmdSetDepthWriteEnableEXT", DYN_DEPTH_WRITE_ENABLE, (e: u32));
dyn_hook!(cmd_set_depth_compare_op, cmd_set_depth_compare_op, "vkCmdSetDepthCompareOp", DYN_DEPTH_COMPARE_OP, (op: i32));
dyn_hook!(cmd_set_depth_compare_op_ext, cmd_set_depth_compare_op_ext, "vkCmdSetDepthCompareOpEXT", DYN_DEPTH_COMPARE_OP, (op: i32));
dyn_hook!(cmd_set_depth_bounds_test_enable, cmd_set_depth_bounds_test_enable, "vkCmdSetDepthBoundsTestEnable", DYN_DEPTH_BOUNDS_TEST_ENABLE, (e: u32));
dyn_hook!(cmd_set_depth_bounds_test_enable_ext, cmd_set_depth_bounds_test_enable_ext, "vkCmdSetDepthBoundsTestEnableEXT", DYN_DEPTH_BOUNDS_TEST_ENABLE, (e: u32));
dyn_hook!(cmd_set_stencil_test_enable, cmd_set_stencil_test_enable, "vkCmdSetStencilTestEnable", DYN_STENCIL_TEST_ENABLE, (e: u32));
dyn_hook!(cmd_set_stencil_test_enable_ext, cmd_set_stencil_test_enable_ext, "vkCmdSetStencilTestEnableEXT", DYN_STENCIL_TEST_ENABLE, (e: u32));
dyn_hook!(cmd_set_stencil_op, cmd_set_stencil_op, "vkCmdSetStencilOp", DYN_STENCIL_OP, (f: u32, a: i32, b: i32, c: i32, d: i32));
dyn_hook!(cmd_set_stencil_op_ext, cmd_set_stencil_op_ext, "vkCmdSetStencilOpEXT", DYN_STENCIL_OP, (f: u32, a: i32, b: i32, c: i32, d: i32));
dyn_hook!(cmd_set_rasterizer_discard_enable, cmd_set_rasterizer_discard_enable, "vkCmdSetRasterizerDiscardEnable", DYN_RASTERIZER_DISCARD_ENABLE, (e: u32));
dyn_hook!(cmd_set_rasterizer_discard_enable_ext, cmd_set_rasterizer_discard_enable_ext, "vkCmdSetRasterizerDiscardEnableEXT", DYN_RASTERIZER_DISCARD_ENABLE, (e: u32));
dyn_hook!(cmd_set_depth_bias_enable, cmd_set_depth_bias_enable, "vkCmdSetDepthBiasEnable", DYN_DEPTH_BIAS_ENABLE, (e: u32));
dyn_hook!(cmd_set_depth_bias_enable_ext, cmd_set_depth_bias_enable_ext, "vkCmdSetDepthBiasEnableEXT", DYN_DEPTH_BIAS_ENABLE, (e: u32));
dyn_hook!(cmd_set_primitive_restart_enable, cmd_set_primitive_restart_enable, "vkCmdSetPrimitiveRestartEnable", DYN_PRIMITIVE_RESTART_ENABLE, (e: u32));
dyn_hook!(cmd_set_primitive_restart_enable_ext, cmd_set_primitive_restart_enable_ext, "vkCmdSetPrimitiveRestartEnableEXT", DYN_PRIMITIVE_RESTART_ENABLE, (e: u32));
dyn_hook!(cmd_set_patch_control_points_ext, cmd_set_patch_control_points_ext, "vkCmdSetPatchControlPointsEXT", DYN_OTHER, (n: u32));
dyn_hook!(cmd_set_logic_op_ext, cmd_set_logic_op_ext, "vkCmdSetLogicOpEXT", DYN_OTHER, (op: i32));
dyn_hook!(cmd_set_line_stipple, cmd_set_line_stipple, "vkCmdSetLineStipple", DYN_OTHER, (factor: u32, pattern: u16));
dyn_hook!(cmd_set_line_stipple_khr, cmd_set_line_stipple_khr, "vkCmdSetLineStippleKHR", DYN_OTHER, (factor: u32, pattern: u16));
dyn_hook!(cmd_set_line_stipple_ext, cmd_set_line_stipple_ext, "vkCmdSetLineStippleEXT", DYN_OTHER, (factor: u32, pattern: u16));

// ------------------------------------------------------------------ pipeline & layout lifetime

unsafe fn extract_graphics_pipeline_dyn_mask(ci_ptr: *const u8) -> u32 {
    let p_next: *const c_void = read_unaligned_offset(ci_ptr as *const c_void, 8);
    let flags: u32 = read_unaligned_offset(ci_ptr as *const c_void, 16);
    if (flags & VK_PIPELINE_CREATE_LIBRARY_BIT_KHR) != 0 {
        return 0;
    }
    let mut node = p_next;
    let mut depth = 0usize;
    while !node.is_null() {
        depth += 1;
        // Fail closed if the pNext chain is deeper than our scan bound.
        if depth > 16 {
            return 0;
        }
        let s_type: i32 = read_unaligned_offset(node, 0);
        if s_type == VK_STRUCTURE_TYPE_PIPELINE_LIBRARY_CREATE_INFO_KHR {
            return 0;
        }
        node = read_unaligned_offset(node, 8);
    }
    let p_dyn: *const c_void = read_unaligned_offset(ci_ptr as *const c_void, 96);
    if p_dyn.is_null() {
        return 0;
    }
    let dyn_count: u32 = read_unaligned_offset(p_dyn, 20);
    let p_states: *const i32 = read_unaligned_offset(p_dyn, 24);
    if dyn_count == 0 || p_states.is_null() {
        return 0;
    }
    // SAFETY: `p_states` holds `dyn_count` `VkDynamicState` entries.
    let states = unsafe { std::slice::from_raw_parts(p_states, dyn_count as usize) };
    let mut mask = 0u32;
    for &st in states {
        mask |= vk_dynamic_state_bit(st);
    }
    mask
}

extern "C" fn create_graphics_pipelines(
    device: *mut c_void,
    pipeline_cache: u64,
    create_info_count: u32,
    p_create_infos: *const c_void,
    allocator: *const c_void,
    p_pipelines: *mut u64,
) -> i32 {
    let (dev_opt, next_fn) = resolve_for_device(device as usize, |d| &d.create_graphics_pipelines);
    // SAFETY: resolved from Vulkan for `vkCreateGraphicsPipelines`.
    let Some(f) = (unsafe {
        as_fn::<
            extern "C" fn(*mut c_void, u64, u32, *const c_void, *const c_void, *mut u64) -> i32,
        >(next_fn)
    }) else {
        warn_missing_proc("vkCreateGraphicsPipelines");
        return VK_ERROR_INITIALIZATION_FAILED;
    };
    let rc = f(
        device,
        pipeline_cache,
        create_info_count,
        p_create_infos,
        allocator,
        p_pipelines,
    );
    if create_info_count > 0 && !p_create_infos.is_null() && !p_pipelines.is_null() {
        let dev = dev_opt.unwrap_or_else(|| get_or_create_device(device as usize));
        // SAFETY: `p_pipelines` has `create_info_count` entries; failed entries are 0.
        let pipes = unsafe { std::slice::from_raw_parts(p_pipelines, create_info_count as usize) };
        let base = p_create_infos as *const u8;
        let mut inserted = false;
        for (i, &pipe) in pipes.iter().enumerate() {
            if pipe != 0 {
                // SAFETY: `p_create_infos` holds `create_info_count` 144-byte structs.
                let mask = unsafe {
                    extract_graphics_pipeline_dyn_mask(
                        base.add(i * SIZEOF_GRAPHICS_PIPELINE_CREATE_INFO),
                    )
                };
                dev.pipeline_dyn.insert(pipe, mask);
                inserted = true;
            }
        }
        if inserted {
            dev.has_registered_pipelines.store(true, Ordering::Release);
        }
    }
    rc
}

extern "C" fn destroy_pipeline(device: *mut c_void, pipeline: u64, allocator: *const c_void) {
    let (dev_opt, next_fn) = resolve_for_device(device as usize, |d| &d.destroy_pipeline);
    if let Some(dev) = dev_opt {
        if pipeline != 0 {
            dev.pipeline_dyn.remove(pipeline);
            dev.pipeline_epoch.fetch_add(1, Ordering::Release);
        }
    }
    // SAFETY: resolved from Vulkan for `vkDestroyPipeline`.
    if let Some(f) = unsafe { as_fn::<extern "C" fn(*mut c_void, u64, *const c_void)>(next_fn) } {
        f(device, pipeline, allocator);
    } else {
        warn_missing_proc("vkDestroyPipeline");
    }
}

extern "C" fn destroy_pipeline_layout(
    device: *mut c_void,
    pipeline_layout: u64,
    allocator: *const c_void,
) {
    let (dev_opt, next_fn) = resolve_for_device(device as usize, |d| &d.destroy_pipeline_layout);
    if let Some(dev) = dev_opt {
        if pipeline_layout != 0 {
            dev.layout_epoch.fetch_add(1, Ordering::Release);
        }
    }
    // SAFETY: resolved from Vulkan for `vkDestroyPipelineLayout`.
    if let Some(f) = unsafe { as_fn::<extern "C" fn(*mut c_void, u64, *const c_void)>(next_fn) } {
        f(device, pipeline_layout, allocator);
    } else {
        warn_missing_proc("vkDestroyPipelineLayout");
    }
}

// ------------------------------------------------------------------ deterministic transient MSAA + lazy memory

/// One deterministic, cached transient-promotion decision shared identically by
/// `vkGetDeviceImageMemoryRequirements*` and `vkCreateImage` (M2 + M3).
fn decide_transient_promotion(
    dev: &DeviceState,
    info: &VkImageCreateInfo,
) -> Option<TransientPromotion> {
    // M2: Zero-risk no-op whenever the physical device exposes no LAZILY_ALLOCATED type.
    if !dev.has_lazy_memory.load(Ordering::Acquire) {
        return None;
    }
    // Fast structural filter before touching any mutex.
    let key = TransientFormatKey {
        format: info.format,
        samples: info.samples,
        orig_usage: info.usage,
    };
    let strip_allowed = dev.strip_transfer_override.load(Ordering::Relaxed);
    evaluate_transient_promotion(info, strip_allowed)?;

    // Check frozen cached decision for `(format, samples, orig_usage)` so
    // `vkGetDeviceImageMemoryRequirements` and `vkCreateImage` can NEVER diverge.
    let cached = {
        let map = dev
            .transient_format_decisions
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        map.get(&key).copied()
    };

    let decision = match cached {
        Some(opt) => opt,
        None => {
            // Re-check per-device disarm flag for previously unseen format/usage keys.
            let allow_now = strip_allowed && !dev.transfer_strip_disarmed.load(Ordering::Relaxed);
            let computed = if let Some(promo) = evaluate_transient_promotion(info, allow_now) {
                let pd = dev.physical_device.load(Ordering::Acquire) as *mut c_void;
                let probe_ptr = dev.format_probe_fn.load(Ordering::Acquire);
                if pd.is_null() || probe_ptr == 0 {
                    None
                } else {
                    // SAFETY: resolved for `vkGetPhysicalDeviceImageFormatProperties`.
                    let probe: FormatProbeFn = unsafe { as_fn(probe_ptr)? };
                    let mut props = VkImageFormatProperties::default();
                    let rc = probe(
                        pd,
                        info.format,
                        VK_IMAGE_TYPE_2D,
                        VK_IMAGE_TILING_OPTIMAL,
                        promo.new_usage,
                        0,
                        &mut props,
                    );
                    if rc == VK_SUCCESS && props.max_mip_levels >= 1 && props.max_array_layers >= 1
                    {
                        Some(CachedFormatDecision {
                            promo,
                            max_extent: props.max_extent,
                            sample_counts: props.sample_counts,
                        })
                    } else {
                        None
                    }
                }
            } else {
                None
            };
            // Store frozen decision (first writer wins so concurrent queries never diverge).
            let mut map = dev
                .transient_format_decisions
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            *map.entry(key).or_insert(computed)
        }
    }?;

    if (decision.sample_counts & info.samples) == 0
        || info.extent.width == 0
        || info.extent.height == 0
        || info.extent.depth == 0
        || info.extent.width > decision.max_extent.width
        || info.extent.height > decision.max_extent.height
        || info.extent.depth > decision.max_extent.depth
    {
        return None;
    }
    Some(decision.promo)
}

extern "C" fn create_image(
    device: *mut c_void,
    p_create_info: *const VkImageCreateInfo,
    allocator: *const c_void,
    p_image: *mut u64,
) -> i32 {
    let (dev_opt, next_fn) = resolve_for_device(device as usize, |d| &d.create_image);
    // SAFETY: resolved from Vulkan for `vkCreateImage`.
    let Some(f) = (unsafe {
        as_fn::<
            extern "C" fn(*mut c_void, *const VkImageCreateInfo, *const c_void, *mut u64) -> i32,
        >(next_fn)
    }) else {
        warn_missing_proc("vkCreateImage");
        return VK_ERROR_INITIALIZATION_FAILED;
    };

    if !p_create_info.is_null() {
        if let Some(dev) = &dev_opt {
            // SAFETY: non-null `VkImageCreateInfo` passed by caller.
            let info = unsafe { *p_create_info };
            if let Some(promo) = decide_transient_promotion(dev, &info) {
                let mut patched = info;
                patched.usage = promo.new_usage;
                let rc = f(device, &patched, allocator, p_image);
                if rc == VK_SUCCESS && !p_image.is_null() {
                    // SAFETY: `vkCreateImage` succeeded and populated `*p_image`.
                    let image = unsafe { *p_image };
                    if image != 0 {
                        let prev = dev
                            .transient_images
                            .write()
                            .unwrap_or_else(|e| e.into_inner())
                            .insert(
                                image,
                                TransientImageRecord {
                                    orig_usage: info.usage,
                                    stripped_transfer: promo.stripped_transfer,
                                    allowed_type_bits: 0,
                                },
                            );
                        if prev.is_none() {
                            LIVE_TRANSIENT_IMAGES.fetch_add(1, Ordering::Relaxed);
                        }
                        STATS
                            .transient_images_promoted
                            .fetch_add(1, Ordering::Relaxed);
                        if promo.stripped_transfer {
                            STATS
                                .transient_images_stripped_transfer
                                .fetch_add(1, Ordering::Relaxed);
                        }
                    }
                }
                return rc;
            }
        }
    }

    f(device, p_create_info, allocator, p_image)
}

extern "C" fn destroy_image(device: *mut c_void, image: u64, allocator: *const c_void) {
    let (dev_opt, next_fn) = resolve_for_device(device as usize, |d| &d.destroy_image);
    if image != 0 && LIVE_TRANSIENT_IMAGES.load(Ordering::Relaxed) != 0 {
        if let Some(dev) = dev_opt {
            let exists = dev
                .transient_images
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .contains_key(&image);
            if exists {
                let removed = dev
                    .transient_images
                    .write()
                    .unwrap_or_else(|e| e.into_inner())
                    .remove(&image);
                if removed.is_some() {
                    LIVE_TRANSIENT_IMAGES.fetch_sub(1, Ordering::Relaxed);
                }
            }
        }
    }
    // SAFETY: resolved from Vulkan for `vkDestroyImage`.
    if let Some(f) = unsafe { as_fn::<extern "C" fn(*mut c_void, u64, *const c_void)>(next_fn) } {
        f(device, image, allocator);
    } else {
        warn_missing_proc("vkDestroyImage");
    }
}

extern "C" fn create_image_view(
    device: *mut c_void,
    p_create_info: *const c_void,
    allocator: *const c_void,
    p_view: *mut u64,
) -> i32 {
    let (dev_opt, next_fn) = resolve_for_device(device as usize, |d| &d.create_image_view);
    // SAFETY: resolved from Vulkan for `vkCreateImageView`.
    let Some(f) = (unsafe {
        as_fn::<extern "C" fn(*mut c_void, *const c_void, *const c_void, *mut u64) -> i32>(next_fn)
    }) else {
        warn_missing_proc("vkCreateImageView");
        return VK_ERROR_INITIALIZATION_FAILED;
    };

    if LIVE_TRANSIENT_IMAGES.load(Ordering::Relaxed) != 0 && !p_create_info.is_null() {
        let head: VkImageViewCreateInfoHead = read_unaligned_offset(p_create_info, 0);
        if head.image != 0 {
            let rec_opt = dev_opt.as_ref().and_then(|dev| {
                dev.transient_images
                    .read()
                    .unwrap_or_else(|e| e.into_inner())
                    .get(&head.image)
                    .copied()
            });
            if let Some(rec) = rec_opt {
                if !rec.stripped_transfer {
                    // Preserve original view-inherited usage (`orig_usage ⊂ new_usage`,
                    // valid per `VUID-VkImageViewCreateInfo-pNext-02662`) so imageless
                    // framebuffers checking exact usage equality
                    // (`VUID-VkRenderPassBeginInfo-framebuffer-04627`) remain valid
                    // while the underlying `VkImage` keeps `TRANSIENT_ATTACHMENT_BIT`.
                    let supports_ci = dev_opt
                        .as_ref()
                        .is_some_and(|d| d.supports_view_usage_ci.load(Ordering::Acquire));
                    // SAFETY: `head.p_next` is null or a valid Vulkan `pNext` chain.
                    let already_has_usage = unsafe { pnext_has_image_view_usage(head.p_next) };
                    if supports_ci && !already_has_usage {
                        let vu = VkImageViewUsageCreateInfo {
                            s_type: VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO,
                            p_next: head.p_next,
                            usage: rec.orig_usage,
                        };
                        let mut view_copy =
                            VkImageViewCreateInfoRaw(read_unaligned_offset(p_create_info, 0));
                        let vu_ptr = (&vu as *const VkImageViewUsageCreateInfo) as usize;
                        view_copy.0[8..16].copy_from_slice(&vu_ptr.to_ne_bytes());
                        return f(
                            device,
                            (&view_copy as *const VkImageViewCreateInfoRaw) as *const c_void,
                            allocator,
                            p_view,
                        );
                    }
                } else if !head.p_next.is_null() {
                    // SAFETY: `head.p_next` is a valid Vulkan `pNext` chain from caller.
                    match unsafe { inspect_image_view_usage_chain(head.p_next) } {
                        ImageViewUsageAction::SanitizeFirst(sanitized_vu) => {
                            let mut view_copy = VkImageViewCreateInfoRaw(read_unaligned_offset(
                                p_create_info,
                                0,
                            ));
                            let vu_ptr = (&sanitized_vu as *const _) as usize;
                            view_copy.0[8..16].copy_from_slice(&vu_ptr.to_ne_bytes());
                            return f(
                                device,
                                (&view_copy as *const VkImageViewCreateInfoRaw) as *const c_void,
                                allocator,
                                p_view,
                            );
                        }
                        ImageViewUsageAction::NestedWithStrippedBits => {
                            eprintln!(
                                "[android] vulkan-tbdr: WARNING: VkImageViewUsageCreateInfo with \
                                 stripped transfer bits appeared nested behind another pNext struct \
                                 for image 0x{:x}; disable CORDIAL_VK_TBDR_TRANSIENT_STRIP_TRANSFER",
                                head.image
                            );
                        }
                        ImageViewUsageAction::PassThrough => {}
                    }
                }
            }
        }
    }

    f(device, p_create_info, allocator, p_view)
}

fn record_image_allowed_type_bits(dev: &DeviceState, image: u64, bits: u32) {
    if image == 0 || bits == 0 || LIVE_TRANSIENT_IMAGES.load(Ordering::Relaxed) == 0 {
        return;
    }
    // Read lock first so non-transient images (99%+ of calls) never take a write lock.
    {
        let map = dev
            .transient_images
            .read()
            .unwrap_or_else(|e| e.into_inner());
        match map.get(&image) {
            Some(rec) if rec.allowed_type_bits == bits => return,
            None => return,
            Some(_) => {}
        }
    }
    let mut map = dev
        .transient_images
        .write()
        .unwrap_or_else(|e| e.into_inner());
    if let Some(rec) = map.get_mut(&image) {
        rec.allowed_type_bits = bits;
    }
}

extern "C" fn get_image_memory_requirements(
    device: *mut c_void,
    image: u64,
    p_reqs: *mut VkMemoryRequirements,
) {
    let (dev_opt, next_fn) =
        resolve_for_device(device as usize, |d| &d.get_image_memory_requirements);
    // SAFETY: resolved from Vulkan for `vkGetImageMemoryRequirements`.
    let Some(f) =
        (unsafe { as_fn::<extern "C" fn(*mut c_void, u64, *mut VkMemoryRequirements)>(next_fn) })
    else {
        warn_missing_proc("vkGetImageMemoryRequirements");
        return;
    };
    f(device, image, p_reqs);
    if !p_reqs.is_null() {
        if let Some(dev) = dev_opt {
            // SAFETY: driver populated `*p_reqs`.
            let bits = unsafe { (*p_reqs).memory_type_bits };
            record_image_allowed_type_bits(&dev, image, bits);
        }
    }
}

fn get_image_memory_requirements2_impl(
    device: *mut c_void,
    p_info: *const VkImageMemoryRequirementsInfo2,
    p_reqs: *mut VkMemoryRequirements2,
    slot: impl Fn(&DeviceDispatch) -> &AtomicUsize,
    vk_name: &'static str,
) {
    let (dev_opt, next_fn) = resolve_for_device(device as usize, slot);
    // SAFETY: resolved from Vulkan for `vkGetImageMemoryRequirements2*`.
    let Some(f) = (unsafe {
        as_fn::<
            extern "C" fn(
                *mut c_void,
                *const VkImageMemoryRequirementsInfo2,
                *mut VkMemoryRequirements2,
            ),
        >(next_fn)
    }) else {
        warn_missing_proc(vk_name);
        return;
    };
    f(device, p_info, p_reqs);
    if !p_info.is_null() && !p_reqs.is_null() {
        if let Some(dev) = dev_opt {
            // SAFETY: valid structs from caller & populated by driver.
            let image = unsafe { (*p_info).image };
            // SAFETY: `p_reqs` was populated by the host driver call above.
            let bits = unsafe { (*p_reqs).memory_requirements.memory_type_bits };
            record_image_allowed_type_bits(&dev, image, bits);
        }
    }
}

extern "C" fn get_image_memory_requirements2(
    device: *mut c_void,
    p_info: *const VkImageMemoryRequirementsInfo2,
    p_reqs: *mut VkMemoryRequirements2,
) {
    get_image_memory_requirements2_impl(
        device,
        p_info,
        p_reqs,
        |d| &d.get_image_memory_requirements2,
        "vkGetImageMemoryRequirements2",
    );
}

extern "C" fn get_image_memory_requirements2_khr(
    device: *mut c_void,
    p_info: *const VkImageMemoryRequirementsInfo2,
    p_reqs: *mut VkMemoryRequirements2,
) {
    get_image_memory_requirements2_impl(
        device,
        p_info,
        p_reqs,
        |d| &d.get_image_memory_requirements2_khr,
        "vkGetImageMemoryRequirements2KHR",
    );
}

fn get_device_image_memory_requirements_impl(
    device: *mut c_void,
    p_info: *const VkDeviceImageMemoryRequirements,
    p_reqs: *mut VkMemoryRequirements2,
    slot: impl Fn(&DeviceDispatch) -> &AtomicUsize,
    vk_name: &'static str,
) {
    let (dev_opt, next_fn) = resolve_for_device(device as usize, slot);
    // SAFETY: resolved from Vulkan for `vkGetDeviceImageMemoryRequirements*`.
    let Some(f) = (unsafe {
        as_fn::<
            extern "C" fn(
                *mut c_void,
                *const VkDeviceImageMemoryRequirements,
                *mut VkMemoryRequirements2,
            ),
        >(next_fn)
    }) else {
        warn_missing_proc(vk_name);
        return;
    };
    if !p_info.is_null() {
        if let Some(dev) = &dev_opt {
            // SAFETY: caller passed a valid `VkDeviceImageMemoryRequirements`.
            let info = unsafe { *p_info };
            if !info.p_create_info.is_null() {
                // SAFETY: non-null `pCreateInfo`.
                let ci = unsafe { *info.p_create_info };
                if let Some(promo) = decide_transient_promotion(dev, &ci) {
                    let mut patched_ci = ci;
                    patched_ci.usage = promo.new_usage;
                    let mut patched_info = info;
                    patched_info.p_create_info = &patched_ci;
                    f(device, &patched_info, p_reqs);
                    return;
                }
            }
        }
    }
    f(device, p_info, p_reqs);
}

extern "C" fn get_device_image_memory_requirements(
    device: *mut c_void,
    p_info: *const VkDeviceImageMemoryRequirements,
    p_reqs: *mut VkMemoryRequirements2,
) {
    get_device_image_memory_requirements_impl(
        device,
        p_info,
        p_reqs,
        |d| &d.get_device_image_memory_requirements,
        "vkGetDeviceImageMemoryRequirements",
    );
}

extern "C" fn get_device_image_memory_requirements_khr(
    device: *mut c_void,
    p_info: *const VkDeviceImageMemoryRequirements,
    p_reqs: *mut VkMemoryRequirements2,
) {
    get_device_image_memory_requirements_impl(
        device,
        p_info,
        p_reqs,
        |d| &d.get_device_image_memory_requirements_khr,
        "vkGetDeviceImageMemoryRequirementsKHR",
    );
}

fn query_image_memory_type_bits_uncached(
    dev: &DeviceState,
    device: *mut c_void,
    image: u64,
) -> u32 {
    // Minor 1: only use this device's own slot or `vkGetDeviceProcAddr(device, ...)`.
    let mut ptr = dev.dispatch.get_image_memory_requirements.load(Ordering::Relaxed);
    if ptr == 0 {
        ptr = super::vulkan::host_device_proc(device, c"vkGetImageMemoryRequirements") as usize;
    }
    // SAFETY: resolved for `device`'s `vkGetImageMemoryRequirements`.
    let Some(f) =
        (unsafe { as_fn::<extern "C" fn(*mut c_void, u64, *mut VkMemoryRequirements)>(ptr) })
    else {
        return 0;
    };
    let mut reqs = VkMemoryRequirements::default();
    f(device, image, &mut reqs);
    record_image_allowed_type_bits(dev, image, reqs.memory_type_bits);
    reqs.memory_type_bits
}

extern "C" fn allocate_memory(
    device: *mut c_void,
    p_allocate_info: *const VkMemoryAllocateInfo,
    allocator: *const c_void,
    p_memory: *mut u64,
) -> i32 {
    let (dev_opt, next_fn) = resolve_for_device(device as usize, |d| &d.allocate_memory);
    // SAFETY: resolved from Vulkan for `vkAllocateMemory`.
    let Some(f) = (unsafe {
        as_fn::<
            extern "C" fn(*mut c_void, *const VkMemoryAllocateInfo, *const c_void, *mut u64) -> i32,
        >(next_fn)
    }) else {
        warn_missing_proc("vkAllocateMemory");
        return VK_ERROR_INITIALIZATION_FAILED;
    };

    if LIVE_TRANSIENT_IMAGES.load(Ordering::Relaxed) != 0 && !p_allocate_info.is_null() {
        if let Some(dev) = &dev_opt {
            if dev.has_lazy_memory.load(Ordering::Acquire) {
                // SAFETY: caller passed a valid `VkMemoryAllocateInfo`.
                let info = unsafe { *p_allocate_info };
                // SAFETY: `info.p_next` is null or a valid Vulkan `pNext` chain.
                let dedicated = unsafe { extract_dedicated_transient_image(info.p_next) };
                if let Some(dedicated_img) = dedicated {
                    let maybe_bits = {
                        let map = dev
                            .transient_images
                            .read()
                            .unwrap_or_else(|e| e.into_inner());
                        map.get(&dedicated_img).map(|r| r.allowed_type_bits)
                    };
                    if let Some(mut allowed_bits) = maybe_bits {
                        if allowed_bits == 0 {
                            allowed_bits =
                                query_image_memory_type_bits_uncached(dev, device, dedicated_img);
                        }
                        let lazy_idx = dev
                            .mem_catalog
                            .read()
                            .unwrap_or_else(|e| e.into_inner())
                            .select_lazy_memory_type(
                                info.memory_type_index,
                                allowed_bits,
                                info.allocation_size,
                            );
                        if let Some(new_type_idx) = lazy_idx {
                            let mut patched = info;
                            patched.memory_type_index = new_type_idx;
                            let rc = f(device, &patched, allocator, p_memory);
                            if rc == VK_SUCCESS {
                                STATS.lazy_memory_allocs.fetch_add(1, Ordering::Relaxed);
                                STATS
                                    .lazy_memory_bytes
                                    .fetch_add(info.allocation_size, Ordering::Relaxed);
                                return rc;
                            }
                            STATS.lazy_alloc_fallbacks.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                }
            }
        }
    }

    f(device, p_allocate_info, allocator, p_memory)
}

// ------------------------------------------------------------------ transfer-on-transient runtime monitors

fn check_transfer_on_transient(dev: &DeviceState, images: &[u64], cmd_name: &str) {
    let mut tripped_img: Option<u64> = None;
    {
        let map = dev
            .transient_images
            .read()
            .unwrap_or_else(|e| e.into_inner());
        for &img in images {
            if img != 0 {
                if let Some(rec) = map.get(&img) {
                    if rec.stripped_transfer {
                        tripped_img = Some(img);
                        break;
                    }
                }
            }
        }
    }
    // Nit 3 & 4: per-device disarm flag and logging outside the read lock.
    if let Some(img) = tripped_img {
        dev.transfer_strip_disarmed.store(true, Ordering::Release);
        let n = STATS
            .transient_transfer_warnings
            .fetch_add(1, Ordering::Relaxed)
            + 1;
        if n == 1 {
            eprintln!(
                "[android] vulkan-tbdr: WARNING: {cmd_name} referenced MSAA image 0x{img:x} \
                 with stripped transfer bits; disarming transfer stripping for unseen formats on \
                 this device (unset CORDIAL_VK_TBDR_TRANSIENT_STRIP_TRANSFER)"
            );
        }
    }
}

macro_rules! xfer2_pair_hook {
    ($fn_name:ident, $slot:ident, $vk:literal, $o1:expr, $o2:expr) => {
        extern "C" fn $fn_name(cb: *mut c_void, info: *const c_void) {
            let imgs = if !info.is_null() && LIVE_TRANSIENT_IMAGES.load(Ordering::Relaxed) != 0 {
                [read_unaligned_offset::<u64>(info, $o1), read_unaligned_offset::<u64>(info, $o2)]
            } else {
                [0, 0]
            };
            let next_fn = resolve_cb_and_check_transfer(cb, |d| &d.$slot, &imgs, $vk);
            // SAFETY: exact C ABI signature for `$vk`.
            if let Some(f) = unsafe { as_fn::<extern "C" fn(*mut c_void, *const c_void)>(next_fn) } {
                f(cb, info);
            } else {
                warn_missing_proc($vk);
            }
        }
    };
}

macro_rules! xfer2_single_hook {
    ($fn_name:ident, $slot:ident, $vk:literal, $off:expr) => {
        extern "C" fn $fn_name(cb: *mut c_void, info: *const c_void) {
            let img = if !info.is_null() && LIVE_TRANSIENT_IMAGES.load(Ordering::Relaxed) != 0 {
                read_unaligned_offset::<u64>(info, $off)
            } else {
                0
            };
            let next_fn = resolve_cb_and_check_transfer(cb, |d| &d.$slot, &[img], $vk);
            // SAFETY: exact C ABI signature for `$vk`.
            if let Some(f) = unsafe { as_fn::<extern "C" fn(*mut c_void, *const c_void)>(next_fn) } {
                f(cb, info);
            } else {
                warn_missing_proc($vk);
            }
        }
    };
}

xfer2_pair_hook!(cmd_copy_image2, cmd_copy_image2, "vkCmdCopyImage2", 16, 32);
xfer2_pair_hook!(cmd_copy_image2_khr, cmd_copy_image2_khr, "vkCmdCopyImage2KHR", 16, 32);
xfer2_pair_hook!(cmd_blit_image2, cmd_blit_image2, "vkCmdBlitImage2", 16, 32);
xfer2_pair_hook!(cmd_blit_image2_khr, cmd_blit_image2_khr, "vkCmdBlitImage2KHR", 16, 32);
xfer2_pair_hook!(cmd_resolve_image2, cmd_resolve_image2, "vkCmdResolveImage2", 16, 32);
xfer2_pair_hook!(cmd_resolve_image2_khr, cmd_resolve_image2_khr, "vkCmdResolveImage2KHR", 16, 32);
xfer2_single_hook!(cmd_copy_buffer_to_image2, cmd_copy_buffer_to_image2, "vkCmdCopyBufferToImage2", 24);
xfer2_single_hook!(cmd_copy_buffer_to_image2_khr, cmd_copy_buffer_to_image2_khr, "vkCmdCopyBufferToImage2KHR", 24);
xfer2_single_hook!(cmd_copy_image_to_buffer2, cmd_copy_image_to_buffer2, "vkCmdCopyImageToBuffer2", 16);
xfer2_single_hook!(cmd_copy_image_to_buffer2_khr, cmd_copy_image_to_buffer2_khr, "vkCmdCopyImageToBuffer2KHR", 16);

extern "C" fn cmd_copy_image(
    cb: *mut c_void, src: u64, sl: i32, dst: u64, dl: i32, cnt: u32, regs: *const c_void,
) {
    let next_fn = resolve_cb_and_check_transfer(cb, |d| &d.cmd_copy_image, &[src, dst], "vkCmdCopyImage");
    // SAFETY: exact C ABI signature for `vkCmdCopyImage`.
    if let Some(f) = unsafe { as_fn::<extern "C" fn(*mut c_void, u64, i32, u64, i32, u32, *const c_void)>(next_fn) } {
        f(cb, src, sl, dst, dl, cnt, regs);
    } else {
        warn_missing_proc("vkCmdCopyImage");
    }
}

extern "C" fn cmd_blit_image(
    cb: *mut c_void, src: u64, sl: i32, dst: u64, dl: i32, cnt: u32, regs: *const c_void, filter: i32,
) {
    let next_fn = resolve_cb_and_check_transfer(cb, |d| &d.cmd_blit_image, &[src, dst], "vkCmdBlitImage");
    // SAFETY: exact C ABI signature for `vkCmdBlitImage`.
    if let Some(f) = unsafe { as_fn::<extern "C" fn(*mut c_void, u64, i32, u64, i32, u32, *const c_void, i32)>(next_fn) } {
        f(cb, src, sl, dst, dl, cnt, regs, filter);
    } else {
        warn_missing_proc("vkCmdBlitImage");
    }
}

extern "C" fn cmd_resolve_image(
    cb: *mut c_void, src: u64, sl: i32, dst: u64, dl: i32, cnt: u32, regs: *const c_void,
) {
    let next_fn = resolve_cb_and_check_transfer(cb, |d| &d.cmd_resolve_image, &[src, dst], "vkCmdResolveImage");
    // SAFETY: exact C ABI signature for `vkCmdResolveImage`.
    if let Some(f) = unsafe { as_fn::<extern "C" fn(*mut c_void, u64, i32, u64, i32, u32, *const c_void)>(next_fn) } {
        f(cb, src, sl, dst, dl, cnt, regs);
    } else {
        warn_missing_proc("vkCmdResolveImage");
    }
}

extern "C" fn cmd_copy_buffer_to_image(
    cb: *mut c_void, buf: u64, img: u64, layout: i32, cnt: u32, regs: *const c_void,
) {
    let next_fn = resolve_cb_and_check_transfer(cb, |d| &d.cmd_copy_buffer_to_image, &[img], "vkCmdCopyBufferToImage");
    // SAFETY: exact C ABI signature for `vkCmdCopyBufferToImage`.
    if let Some(f) = unsafe { as_fn::<extern "C" fn(*mut c_void, u64, u64, i32, u32, *const c_void)>(next_fn) } {
        f(cb, buf, img, layout, cnt, regs);
    } else {
        warn_missing_proc("vkCmdCopyBufferToImage");
    }
}

extern "C" fn cmd_copy_image_to_buffer(
    cb: *mut c_void, img: u64, layout: i32, buf: u64, cnt: u32, regs: *const c_void,
) {
    let next_fn = resolve_cb_and_check_transfer(cb, |d| &d.cmd_copy_image_to_buffer, &[img], "vkCmdCopyImageToBuffer");
    // SAFETY: exact C ABI signature for `vkCmdCopyImageToBuffer`.
    if let Some(f) = unsafe { as_fn::<extern "C" fn(*mut c_void, u64, i32, u64, u32, *const c_void)>(next_fn) } {
        f(cb, img, layout, buf, cnt, regs);
    } else {
        warn_missing_proc("vkCmdCopyImageToBuffer");
    }
}

extern "C" fn cmd_clear_color_image(
    cb: *mut c_void, img: u64, layout: i32, color: *const c_void, cnt: u32, ranges: *const c_void,
) {
    let next_fn = resolve_cb_and_check_transfer(cb, |d| &d.cmd_clear_color_image, &[img], "vkCmdClearColorImage");
    // SAFETY: exact C ABI signature for `vkCmdClearColorImage`.
    if let Some(f) = unsafe { as_fn::<extern "C" fn(*mut c_void, u64, i32, *const c_void, u32, *const c_void)>(next_fn) } {
        f(cb, img, layout, color, cnt, ranges);
    } else {
        warn_missing_proc("vkCmdClearColorImage");
    }
}

extern "C" fn cmd_clear_depth_stencil_image(
    cb: *mut c_void, img: u64, layout: i32, ds: *const c_void, cnt: u32, ranges: *const c_void,
) {
    let next_fn = resolve_cb_and_check_transfer(cb, |d| &d.cmd_clear_depth_stencil_image, &[img], "vkCmdClearDepthStencilImage");
    // SAFETY: exact C ABI signature for `vkCmdClearDepthStencilImage`.
    if let Some(f) = unsafe { as_fn::<extern "C" fn(*mut c_void, u64, i32, *const c_void, u32, *const c_void)>(next_fn) } {
        f(cb, img, layout, ds, cnt, ranges);
    } else {
        warn_missing_proc("vkCmdClearDepthStencilImage");
    }
}
