//! Per-`VkCommandBuffer` flat state cache for redundant Vulkan state-bind elision.
//!
//! Design goals:
//! - Zero heap allocations on every `vkCmd*` call (all state is fixed-size, flat,
//!   and reset in O(1) by clearing validity bitmasks).
//! - Strict Vulkan specification soundness for pipeline dynamic-state interaction,
//!   pipeline-layout perturbation (`vkCmdBindDescriptorSets` and `vkCmdPushConstants`),
//!   `vkDestroyPipelineLayout` / `vkDestroyPipeline` handle-reuse epochs, secondary
//!   command buffer execution (`vkCmdExecuteCommands`), and VK 1.3/1.4 / extension
//!   state-mutating commands.
//! - Zero global atomic counter writes on hot `vkCmd*` calls: per-command-buffer
//!   counters are plain `u64`s flushed to global atomics at `vkEndCommandBuffer` /
//!   reset / free, and a per-CB 32-entry direct-mapped pipeline dynamic-state cache
//!   eliminates shared `RwLock` traffic on repeated pipeline switches.

/// Maximum vertex buffer bindings tracked in the flat fast path.
pub const MAX_VERTEX_BINDINGS: usize = 16;

/// Maximum descriptor set slots tracked per bind point in the flat fast path.
pub const MAX_DESCRIPTOR_SETS: usize = 8;

/// Maximum dynamic offsets tracked per single-set descriptor bind.
pub const MAX_DYN_OFFSETS_PER_SET: usize = 8;

/// Maximum dynamic offsets tracked per multi-set descriptor bind.
pub const MAX_MULTI_DYN_OFFSETS: usize = 16;

/// Entries in the per-command-buffer direct-mapped graphics pipeline dynamic-state
/// cache (power of two). Eliminates shared `PipelineDynTable` reads on hot
/// pipeline switches inside a frame.
pub const PIPE_DYN_CACHE_ENTRIES: usize = 32;

/// `VkPipelineBindPoint` values tracked by this cache.
pub const VK_PIPELINE_BIND_POINT_GRAPHICS: i32 = 0;
pub const VK_PIPELINE_BIND_POINT_COMPUTE: i32 = 1;

// Dynamic state bitmask constants used to prove that re-binding the identical
// graphics pipeline cannot restore any static pipeline state modified since the
// pipeline was bound.
pub const DYN_VIEWPORT: u32 = 1 << 0;
pub const DYN_SCISSOR: u32 = 1 << 1;
pub const DYN_LINE_WIDTH: u32 = 1 << 2;
pub const DYN_DEPTH_BIAS: u32 = 1 << 3;
pub const DYN_BLEND_CONSTANTS: u32 = 1 << 4;
pub const DYN_DEPTH_BOUNDS: u32 = 1 << 5;
pub const DYN_STENCIL_COMPARE_MASK: u32 = 1 << 6;
pub const DYN_STENCIL_WRITE_MASK: u32 = 1 << 7;
pub const DYN_STENCIL_REFERENCE: u32 = 1 << 8;
pub const DYN_CULL_MODE: u32 = 1 << 9;
pub const DYN_FRONT_FACE: u32 = 1 << 10;
pub const DYN_PRIMITIVE_TOPOLOGY: u32 = 1 << 11;
pub const DYN_VIEWPORT_WITH_COUNT: u32 = 1 << 12;
pub const DYN_SCISSOR_WITH_COUNT: u32 = 1 << 13;
pub const DYN_VERTEX_INPUT_BINDING_STRIDE: u32 = 1 << 14;
pub const DYN_DEPTH_TEST_ENABLE: u32 = 1 << 15;
pub const DYN_DEPTH_WRITE_ENABLE: u32 = 1 << 16;
pub const DYN_DEPTH_COMPARE_OP: u32 = 1 << 17;
pub const DYN_DEPTH_BOUNDS_TEST_ENABLE: u32 = 1 << 18;
pub const DYN_STENCIL_TEST_ENABLE: u32 = 1 << 19;
pub const DYN_STENCIL_OP: u32 = 1 << 20;
pub const DYN_RASTERIZER_DISCARD_ENABLE: u32 = 1 << 21;
pub const DYN_DEPTH_BIAS_ENABLE: u32 = 1 << 22;
pub const DYN_PRIMITIVE_RESTART_ENABLE: u32 = 1 << 23;
/// Catch-all bit for any dynamic state not individually tracked above; never
/// set in a pipeline's `dyn_mask`, so any call setting it conservatively forces
/// the next `vkCmdBindPipeline` to be forwarded.
pub const DYN_OTHER: u32 = 1 << 31;

/// Map a `VkDynamicState` enum value to our compact bitmask.
#[inline]
pub fn vk_dynamic_state_bit(state: i32) -> u32 {
    match state {
        0 => DYN_VIEWPORT,
        1 => DYN_SCISSOR,
        2 => DYN_LINE_WIDTH,
        3 => DYN_DEPTH_BIAS,
        4 => DYN_BLEND_CONSTANTS,
        5 => DYN_DEPTH_BOUNDS,
        6 => DYN_STENCIL_COMPARE_MASK,
        7 => DYN_STENCIL_WRITE_MASK,
        8 => DYN_STENCIL_REFERENCE,
        1_000_267_000 => DYN_CULL_MODE,
        1_000_267_001 => DYN_FRONT_FACE,
        1_000_267_002 => DYN_PRIMITIVE_TOPOLOGY,
        1_000_267_003 => DYN_VIEWPORT_WITH_COUNT,
        1_000_267_004 => DYN_SCISSOR_WITH_COUNT,
        1_000_267_005 => DYN_VERTEX_INPUT_BINDING_STRIDE,
        1_000_267_006 => DYN_DEPTH_TEST_ENABLE,
        1_000_267_007 => DYN_DEPTH_WRITE_ENABLE,
        1_000_267_008 => DYN_DEPTH_COMPARE_OP,
        1_000_267_009 => DYN_DEPTH_BOUNDS_TEST_ENABLE,
        1_000_267_010 => DYN_STENCIL_TEST_ENABLE,
        1_000_267_011 => DYN_STENCIL_OP,
        1_000_377_001 => DYN_RASTERIZER_DISCARD_ENABLE,
        1_000_377_002 => DYN_DEPTH_BIAS_ENABLE,
        1_000_377_004 => DYN_PRIMITIVE_RESTART_ENABLE,
        _ => 0,
    }
}

/// Decision returned by a state-tracking method: forward the call to the host
/// Vulkan driver, or elide it as a proven no-op.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BindAction {
    Forward,
    Elide,
}

/// Local (non-atomic) per-command-buffer elision counters, flushed into global
/// atomics on command buffer end/reset/free.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct CmdStats {
    pub pipeline_calls: u64,
    pub pipeline_elided: u64,
    pub viewport_calls: u64,
    pub viewport_elided: u64,
    pub scissor_calls: u64,
    pub scissor_elided: u64,
    pub index_buf_calls: u64,
    pub index_buf_elided: u64,
    pub vertex_buf_calls: u64,
    pub vertex_buf_elided: u64,
    pub desc_set_calls: u64,
    pub desc_set_elided: u64,
}

impl CmdStats {
    #[inline]
    pub fn take(&mut self) -> Self {
        let out = *self;
        *self = Self::default();
        out
    }
}

#[derive(Clone, Copy)]
struct SetSlot {
    set: u64,
    dyn_count: u8,
    dyn_offsets: [u32; MAX_DYN_OFFSETS_PER_SET],
}

impl Default for SetSlot {
    fn default() -> Self {
        Self {
            set: 0,
            dyn_count: 0,
            dyn_offsets: [0; MAX_DYN_OFFSETS_PER_SET],
        }
    }
}

#[derive(Clone, Copy)]
struct MultiDynCache {
    valid: bool,
    first_set: u8,
    set_count: u8,
    dyn_count: u8,
    sets: [u64; MAX_DESCRIPTOR_SETS],
    dyn_offsets: [u32; MAX_MULTI_DYN_OFFSETS],
}

impl Default for MultiDynCache {
    fn default() -> Self {
        Self {
            valid: false,
            first_set: 0,
            set_count: 0,
            dyn_count: 0,
            sets: [0; MAX_DESCRIPTOR_SETS],
            dyn_offsets: [0; MAX_MULTI_DYN_OFFSETS],
        }
    }
}

/// Descriptor set bindings for a single `VkPipelineBindPoint`.
///
/// Invariant: every slot whose bit is set in `valid_mask`, and `multi_dyn`
/// whenever `multi_dyn.valid` is true, was bound using `active_layout`.
/// Switching to a different `VkPipelineLayout` handle conservatively clears all
/// previously cached slots in O(1), strictly enforcing Vulkan §14.2.2 pipeline
/// layout compatibility / perturbation rules even without inspecting layout
/// definitions.
#[derive(Clone, Copy, Default)]
struct DescriptorBindState {
    active_layout: u64,
    valid_mask: u8,
    slots: [SetSlot; MAX_DESCRIPTOR_SETS],
    multi_dyn: MultiDynCache,
}

impl DescriptorBindState {
    #[inline(always)]
    fn invalidate_all(&mut self) {
        self.valid_mask = 0;
        self.multi_dyn.valid = false;
        self.active_layout = 0;
    }

    #[inline(always)]
    fn invalidate_if_layout_differs(&mut self, layout: u64) {
        if self.active_layout != layout {
            self.valid_mask = 0;
            self.multi_dyn.valid = false;
            self.active_layout = 0;
        }
    }

    #[inline]
    fn bind(
        &mut self,
        layout: u64,
        first_set: u32,
        sets: &[u64],
        dyn_offsets: &[u32],
    ) -> BindAction {
        if layout == 0 || sets.is_empty() {
            // Invalid or empty bind; forward untouched without mutating cache.
            return BindAction::Forward;
        }

        let same_layout = self.active_layout == layout;
        if !same_layout {
            // Per Vulkan §14.2.2, binding with a potentially incompatible
            // pipeline layout may disturb sets outside `first_set..end` and
            // cannot be elided against sets bound with an older layout.
            self.valid_mask = 0;
            self.multi_dyn.valid = false;
            self.active_layout = layout;
        }

        let first = first_set as usize;
        let count = sets.len();
        let end = first.saturating_add(count);

        // Never elide VK_NULL_HANDLE sets (VK_KHR_maintenance6 / GPL edge case),
        // and invalidate the slots they touch.
        let has_null_set = sets.contains(&0);

        // Fast path A: no dynamic offsets — every set in `first..end` is
        // independently known to have 0 dynamic offsets.
        if dyn_offsets.is_empty() {
            if !has_null_set && end <= MAX_DESCRIPTOR_SETS {
                if same_layout {
                    let mut all_match = true;
                    for (i, &set) in sets.iter().enumerate() {
                        let idx = first + i;
                        if (self.valid_mask & (1u8 << idx)) == 0 {
                            all_match = false;
                            break;
                        }
                        let slot = &self.slots[idx];
                        if slot.set != set || slot.dyn_count != 0 {
                            all_match = false;
                            break;
                        }
                    }
                    if all_match {
                        return BindAction::Elide;
                    }
                }
                // Record new bindings; invalidate `multi_dyn` if overlapped.
                self.invalidate_multi_if_overlapping(first, end);
                for (i, &set) in sets.iter().enumerate() {
                    let idx = first + i;
                    self.slots[idx].set = set;
                    self.slots[idx].dyn_count = 0;
                    self.valid_mask |= 1u8 << idx;
                }
                return BindAction::Forward;
            }
            // Out-of-range or contains VK_NULL_HANDLE: invalidate overlapping
            // tracked slots and forward.
            self.invalidate_range(first, end);
            return BindAction::Forward;
        }

        // Fast path B: single set with dynamic offsets — all `dyn_offsets`
        // unambiguously belong to `first`.
        if count == 1 {
            let set = sets[0];
            if !has_null_set
                && first < MAX_DESCRIPTOR_SETS
                && dyn_offsets.len() <= MAX_DYN_OFFSETS_PER_SET
            {
                let bit = 1u8 << first;
                if same_layout && (self.valid_mask & bit) != 0 {
                    let slot = &self.slots[first];
                    if slot.set == set
                        && slot.dyn_count as usize == dyn_offsets.len()
                        && &slot.dyn_offsets[..dyn_offsets.len()] == dyn_offsets
                    {
                        return BindAction::Elide;
                    }
                }
                self.invalidate_multi_if_overlapping(first, first + 1);
                let slot = &mut self.slots[first];
                slot.set = set;
                slot.dyn_count = dyn_offsets.len() as u8;
                slot.dyn_offsets[..dyn_offsets.len()].copy_from_slice(dyn_offsets);
                self.valid_mask |= bit;
                return BindAction::Forward;
            }
            self.invalidate_range(first, end);
            return BindAction::Forward;
        }

        // Fast path C: multiple sets with dynamic offsets. Because we do not
        // track descriptor-set-layout dynamic counts, we cannot split
        // `dyn_offsets` across individual sets; match only an exact repeated
        // multi-set call on the same range and layout.
        if !has_null_set
            && end <= MAX_DESCRIPTOR_SETS
            && dyn_offsets.len() <= MAX_MULTI_DYN_OFFSETS
        {
            if same_layout
                && self.multi_dyn.valid
                && self.multi_dyn.first_set as usize == first
                && self.multi_dyn.set_count as usize == count
                && self.multi_dyn.dyn_count as usize == dyn_offsets.len()
                && &self.multi_dyn.sets[..count] == sets
                && &self.multi_dyn.dyn_offsets[..dyn_offsets.len()] == dyn_offsets
            {
                return BindAction::Elide;
            }
            // Clear individual slots for this range so a subsequent single-set
            // call cannot falsely match against an unsplit multi-set bind.
            self.clear_slots_range(first, end);
            self.multi_dyn.valid = true;
            self.multi_dyn.first_set = first as u8;
            self.multi_dyn.set_count = count as u8;
            self.multi_dyn.dyn_count = dyn_offsets.len() as u8;
            self.multi_dyn.sets[..count].copy_from_slice(sets);
            self.multi_dyn.dyn_offsets[..dyn_offsets.len()].copy_from_slice(dyn_offsets);
            return BindAction::Forward;
        }

        // Exceeds tracked range or dynamic offset limit: invalidate touched
        // range and forward.
        self.invalidate_range(first, end);
        BindAction::Forward
    }

    #[inline(always)]
    fn invalidate_multi_if_overlapping(&mut self, first: usize, end: usize) {
        if self.multi_dyn.valid {
            let m_first = self.multi_dyn.first_set as usize;
            let m_end = m_first + self.multi_dyn.set_count as usize;
            if first < m_end && m_first < end {
                self.multi_dyn.valid = false;
            }
        }
    }

    #[inline(always)]
    fn clear_slots_range(&mut self, first: usize, end: usize) {
        let clamped_end = end.min(MAX_DESCRIPTOR_SETS);
        for idx in first..clamped_end {
            self.valid_mask &= !(1u8 << idx);
        }
    }

    #[inline(always)]
    fn invalidate_range(&mut self, first: usize, end: usize) {
        self.clear_slots_range(first, end);
        self.invalidate_multi_if_overlapping(first, end);
    }
}

/// Flat per-`VkCommandBuffer` state cache.
#[derive(Clone, Copy)]
pub struct CmdBufState {
    graphics_pipeline: u64,
    compute_pipeline: u64,
    graphics_pipeline_dyn_mask: u32,
    dyn_modified_mask: u32,

    viewport0_valid: bool,
    viewport0: [u8; 24],

    scissor0_valid: bool,
    scissor0: [u8; 16],

    index_valid: bool,
    index_type: i32,
    index_buffer: u64,
    index_offset: u64,

    vb_valid_mask: u16,
    vb_buffers: [u64; MAX_VERTEX_BINDINGS],
    vb_offsets: [u64; MAX_VERTEX_BINDINGS],

    seen_pipeline_epoch: u64,
    seen_layout_epoch: u64,
    pipe_cache_keys: [u64; PIPE_DYN_CACHE_ENTRIES],
    pipe_cache_masks: [u32; PIPE_DYN_CACHE_ENTRIES],
    gfx_ds: DescriptorBindState,
    comp_ds: DescriptorBindState,

    pub stats: CmdStats,
}

impl Default for CmdBufState {
    fn default() -> Self {
        Self::new()
    }
}

impl CmdBufState {
    pub fn new() -> Self {
        Self {
            graphics_pipeline: 0,
            compute_pipeline: 0,
            graphics_pipeline_dyn_mask: 0,
            dyn_modified_mask: 0,
            viewport0_valid: false,
            viewport0: [0; 24],
            scissor0_valid: false,
            scissor0: [0; 16],
            index_valid: false,
            index_type: 0,
            index_buffer: 0,
            index_offset: 0,
            vb_valid_mask: 0,
            vb_buffers: [0; MAX_VERTEX_BINDINGS],
            vb_offsets: [0; MAX_VERTEX_BINDINGS],
            seen_pipeline_epoch: 0,
            seen_layout_epoch: 0,
            pipe_cache_keys: [0; PIPE_DYN_CACHE_ENTRIES],
            pipe_cache_masks: [0; PIPE_DYN_CACHE_ENTRIES],
            gfx_ds: DescriptorBindState::default(),
            comp_ds: DescriptorBindState::default(),
            stats: CmdStats::default(),
        }
    }

    #[inline(always)]
    fn pipe_cache_idx(pipeline: u64) -> usize {
        ((pipeline.wrapping_mul(0x9e37_79b9_7f4a_7c15)) >> 59) as usize
            & (PIPE_DYN_CACHE_ENTRIES - 1)
    }

    /// Reset all cached command-buffer state in O(1) without clearing dead
    /// payload bytes. Called on `vkBeginCommandBuffer`, `vkResetCommandBuffer`,
    /// `vkEndCommandBuffer`, `vkResetCommandPool`, and `vkCmdExecuteCommands`.
    #[inline(always)]
    pub fn reset_state(&mut self) {
        self.graphics_pipeline = 0;
        self.compute_pipeline = 0;
        self.graphics_pipeline_dyn_mask = 0;
        self.dyn_modified_mask = 0;
        self.viewport0_valid = false;
        self.scissor0_valid = false;
        self.index_valid = false;
        self.vb_valid_mask = 0;
        self.gfx_ds.invalidate_all();
        self.comp_ds.invalidate_all();
    }

    /// Synchronize with the device's `VkPipelineLayout` destruction epoch so a
    /// destroyed-and-reused `VkPipelineLayout` handle can never alias a prior
    /// layout inside the same command buffer recording.
    #[inline(always)]
    fn sync_layout_epoch(&mut self, layout_epoch: u64) {
        if self.seen_layout_epoch != layout_epoch {
            self.gfx_ds.invalidate_all();
            self.comp_ds.invalidate_all();
            self.seen_layout_epoch = layout_epoch;
        }
    }

    /// Synchronize with the device's `VkPipeline` destruction epoch so a
    /// destroyed-and-reused `VkPipeline` handle can never alias a prior bind
    /// or cached dynamic-state mask.
    #[inline(always)]
    pub fn sync_pipeline_epoch(&mut self, pipeline_epoch: u64) {
        if self.seen_pipeline_epoch != pipeline_epoch {
            self.graphics_pipeline = 0;
            self.compute_pipeline = 0;
            self.graphics_pipeline_dyn_mask = 0;
            self.dyn_modified_mask = 0;
            self.pipe_cache_keys = [0; PIPE_DYN_CACHE_ENTRIES];
            self.seen_pipeline_epoch = pipeline_epoch;
        }
    }

    /// Look up `pipeline`'s dynamic-state bitmask in this command buffer's
    /// thread-exclusive 32-entry cache (no shared locks on hit).
    #[inline(always)]
    pub fn lookup_cached_pipeline_dyn_mask(
        &self,
        pipeline_epoch: u64,
        pipeline: u64,
    ) -> Option<u32> {
        if pipeline == 0 || self.seen_pipeline_epoch != pipeline_epoch {
            return None;
        }
        if self.graphics_pipeline == pipeline {
            return Some(self.graphics_pipeline_dyn_mask);
        }
        let idx = Self::pipe_cache_idx(pipeline);
        if self.pipe_cache_keys[idx] == pipeline {
            Some(self.pipe_cache_masks[idx])
        } else {
            None
        }
    }

    /// Populate this command buffer's thread-exclusive pipeline dynamic-state cache.
    #[inline(always)]
    pub fn cache_pipeline_dyn_mask(&mut self, pipeline_epoch: u64, pipeline: u64, dyn_mask: u32) {
        self.sync_pipeline_epoch(pipeline_epoch);
        if pipeline != 0 {
            let idx = Self::pipe_cache_idx(pipeline);
            self.pipe_cache_keys[idx] = pipeline;
            self.pipe_cache_masks[idx] = dyn_mask;
        }
    }

    /// Track `vkCmdBindPipeline`.
    ///
    /// `pipeline_dyn_mask` is the `DYN_*` bitmask for graphics pipelines
    /// recorded at `vkCreateGraphicsPipelines` (or `0` if unknown / library).
    /// When `allow_elide` is `false` (fail-closed mode after an unmodeled
    /// extension setter was resolved), the call is always forwarded while still
    /// maintaining viewport/scissor static-overwrite invalidation.
    #[inline]
    pub fn bind_pipeline(
        &mut self,
        pipeline_epoch: u64,
        bind_point: i32,
        pipeline: u64,
        pipeline_dyn_mask: u32,
        allow_elide: bool,
    ) -> BindAction {
        self.stats.pipeline_calls += 1;
        self.sync_pipeline_epoch(pipeline_epoch);
        if pipeline == 0 {
            return BindAction::Forward;
        }
        match bind_point {
            VK_PIPELINE_BIND_POINT_GRAPHICS => {
                // Re-binding the exact same graphics pipeline is a no-op if and
                // only if every dynamic state modified since it was bound is
                // declared dynamic by that pipeline (so re-binding cannot
                // restore any static pipeline state).
                if allow_elide
                    && self.graphics_pipeline == pipeline
                    && (self.dyn_modified_mask & !self.graphics_pipeline_dyn_mask) == 0
                {
                    self.stats.pipeline_elided += 1;
                    return BindAction::Elide;
                }
                self.graphics_pipeline = if allow_elide { pipeline } else { 0 };
                self.graphics_pipeline_dyn_mask = pipeline_dyn_mask;
                self.dyn_modified_mask = 0;
                // Binding a graphics pipeline without `VK_DYNAMIC_STATE_VIEWPORT`
                // / `VK_DYNAMIC_STATE_SCISSOR` overwrites (or invalidates) the
                // CB's viewport/scissor state.
                if (pipeline_dyn_mask & DYN_VIEWPORT) == 0 {
                    self.viewport0_valid = false;
                }
                if (pipeline_dyn_mask & DYN_SCISSOR) == 0 {
                    self.scissor0_valid = false;
                }
                BindAction::Forward
            }
            VK_PIPELINE_BIND_POINT_COMPUTE => {
                // Compute pipelines carry no dynamic state in Vulkan.
                if allow_elide && self.compute_pipeline == pipeline {
                    self.stats.pipeline_elided += 1;
                    return BindAction::Elide;
                }
                self.compute_pipeline = if allow_elide { pipeline } else { 0 };
                BindAction::Forward
            }
            _ => BindAction::Forward,
        }
    }

    /// Track `vkCmdSetViewport`. Exact raw-byte comparison for the common
    /// `first == 0 && count == 1` fast path.
    #[inline]
    pub fn set_viewport(
        &mut self,
        first: u32,
        count: u32,
        first_vp_bytes: Option<[u8; 24]>,
        allow_elide: bool,
    ) -> BindAction {
        self.stats.viewport_calls += 1;
        self.dyn_modified_mask |= DYN_VIEWPORT;
        let Some(bytes) = first_vp_bytes else {
            if first == 0 && count > 0 {
                self.viewport0_valid = false;
            }
            return BindAction::Forward;
        };
        if !allow_elide {
            self.viewport0_valid = false;
            return BindAction::Forward;
        }
        if first == 0 && count == 1 {
            if self.viewport0_valid && self.viewport0 == bytes {
                self.stats.viewport_elided += 1;
                return BindAction::Elide;
            }
            self.viewport0 = bytes;
            self.viewport0_valid = true;
            return BindAction::Forward;
        }
        if first == 0 && count > 1 {
            self.viewport0 = bytes;
            self.viewport0_valid = true;
        }
        BindAction::Forward
    }

    /// Track `vkCmdSetScissor`. Exact raw-byte comparison for the common
    /// `first == 0 && count == 1` fast path.
    #[inline]
    pub fn set_scissor(
        &mut self,
        first: u32,
        count: u32,
        first_sc_bytes: Option<[u8; 16]>,
        allow_elide: bool,
    ) -> BindAction {
        self.stats.scissor_calls += 1;
        self.dyn_modified_mask |= DYN_SCISSOR;
        let Some(bytes) = first_sc_bytes else {
            if first == 0 && count > 0 {
                self.scissor0_valid = false;
            }
            return BindAction::Forward;
        };
        if !allow_elide {
            self.scissor0_valid = false;
            return BindAction::Forward;
        }
        if first == 0 && count == 1 {
            if self.scissor0_valid && self.scissor0 == bytes {
                self.stats.scissor_elided += 1;
                return BindAction::Elide;
            }
            self.scissor0 = bytes;
            self.scissor0_valid = true;
            return BindAction::Forward;
        }
        if first == 0 && count > 1 {
            self.scissor0 = bytes;
            self.scissor0_valid = true;
        }
        BindAction::Forward
    }

    /// Record any other `vkCmdSet*` dynamic state call so a subsequent
    /// `vkCmdBindPipeline` cannot be wrongly elided when that state is static.
    #[inline(always)]
    pub fn on_dynamic_state_set(&mut self, dyn_bit: u32) {
        self.dyn_modified_mask |= dyn_bit;
        if (dyn_bit & DYN_VIEWPORT_WITH_COUNT) != 0 {
            self.viewport0_valid = false;
        }
        if (dyn_bit & DYN_SCISSOR_WITH_COUNT) != 0 {
            self.scissor0_valid = false;
        }
    }

    /// Track `vkCmdBindIndexBuffer`.
    #[inline]
    pub fn bind_index_buffer(&mut self, buffer: u64, offset: u64, index_type: i32) -> BindAction {
        self.stats.index_buf_calls += 1;
        if self.index_valid
            && self.index_buffer == buffer
            && self.index_offset == offset
            && self.index_type == index_type
        {
            self.stats.index_buf_elided += 1;
            return BindAction::Elide;
        }
        self.index_valid = true;
        self.index_buffer = buffer;
        self.index_offset = offset;
        self.index_type = index_type;
        BindAction::Forward
    }

    /// Invalidate cached index buffer on `vkCmdBindIndexBuffer2` (which also
    /// sets `size`).
    #[inline(always)]
    pub fn on_bind_index_buffer2(&mut self) {
        self.index_valid = false;
    }

    /// Track `vkCmdBindVertexBuffers`.
    #[inline]
    pub fn bind_vertex_buffers(
        &mut self,
        first_binding: u32,
        buffers: &[u64],
        offsets: &[u64],
    ) -> BindAction {
        self.stats.vertex_buf_calls += 1;
        let count = buffers.len();
        if count == 0 || count != offsets.len() {
            return BindAction::Forward;
        }
        let first = first_binding as usize;
        let end = first.saturating_add(count);
        if end <= MAX_VERTEX_BINDINGS {
            let mut all_match = true;
            for i in 0..count {
                let slot = first + i;
                if (self.vb_valid_mask & (1u16 << slot)) == 0
                    || self.vb_buffers[slot] != buffers[i]
                    || self.vb_offsets[slot] != offsets[i]
                {
                    all_match = false;
                    break;
                }
            }
            if all_match {
                self.stats.vertex_buf_elided += 1;
                return BindAction::Elide;
            }
            for i in 0..count {
                let slot = first + i;
                self.vb_buffers[slot] = buffers[i];
                self.vb_offsets[slot] = offsets[i];
                self.vb_valid_mask |= 1u16 << slot;
            }
            return BindAction::Forward;
        }
        // Partially or fully past MAX_VERTEX_BINDINGS: update tracked prefix
        // and always forward.
        let clamped_end = end.min(MAX_VERTEX_BINDINGS);
        for slot in first..clamped_end {
            let i = slot - first;
            self.vb_buffers[slot] = buffers[i];
            self.vb_offsets[slot] = offsets[i];
            self.vb_valid_mask |= 1u16 << slot;
        }
        BindAction::Forward
    }

    /// Invalidate affected vertex buffer slots on `vkCmdBindVertexBuffers2*`
    /// (which may also set `pSizes` and `pStrides`).
    #[inline]
    pub fn on_bind_vertex_buffers2(&mut self, first_binding: u32, count: u32, has_strides: bool) {
        let first = first_binding as usize;
        let end = first.saturating_add(count as usize).min(MAX_VERTEX_BINDINGS);
        for slot in first..end {
            self.vb_valid_mask &= !(1u16 << slot);
        }
        if has_strides {
            self.dyn_modified_mask |= DYN_VERTEX_INPUT_BINDING_STRIDE;
        }
    }

    /// Track `vkCmdBindDescriptorSets`.
    #[inline]
    pub fn bind_descriptor_sets(
        &mut self,
        layout_epoch: u64,
        bind_point: i32,
        layout: u64,
        first_set: u32,
        sets: &[u64],
        dyn_offsets: &[u32],
    ) -> BindAction {
        self.stats.desc_set_calls += 1;
        self.sync_layout_epoch(layout_epoch);
        let action = match bind_point {
            VK_PIPELINE_BIND_POINT_GRAPHICS => self.gfx_ds.bind(layout, first_set, sets, dyn_offsets),
            VK_PIPELINE_BIND_POINT_COMPUTE => self.comp_ds.bind(layout, first_set, sets, dyn_offsets),
            _ => BindAction::Forward,
        };
        if action == BindAction::Elide {
            self.stats.desc_set_elided += 1;
        }
        action
    }

    /// Track `vkCmdPushConstants`: per Vulkan §14.2.2, pushing constants with a
    /// layout that is not push-constant-compatible with previously bound
    /// descriptor sets disturbs those sets for both bind points.
    #[inline(always)]
    pub fn on_push_constants(&mut self, layout_epoch: u64, layout: u64) {
        self.sync_layout_epoch(layout_epoch);
        self.gfx_ds.invalidate_if_layout_differs(layout);
        self.comp_ds.invalidate_if_layout_differs(layout);
    }

    /// Invalidate descriptor caches for commands that bind/push descriptors via
    /// extension or KHR Maintenance6 paths (`vkCmdBindDescriptorSets2`,
    /// `vkCmdPushDescriptorSet*`, `vkCmdPushConstants2`, descriptor buffers).
    #[inline(always)]
    pub fn on_descriptors_invalidated(&mut self, bind_point: Option<i32>) {
        match bind_point {
            Some(VK_PIPELINE_BIND_POINT_GRAPHICS) => self.gfx_ds.invalidate_all(),
            Some(VK_PIPELINE_BIND_POINT_COMPUTE) => self.comp_ds.invalidate_all(),
            _ => {
                self.gfx_ds.invalidate_all();
                self.comp_ds.invalidate_all();
            }
        }
    }

    /// `VK_EXT_shader_object`: `vkCmdBindShadersEXT` unbinds pipelines.
    #[inline(always)]
    pub fn on_bind_shaders(&mut self) {
        self.graphics_pipeline = 0;
        self.compute_pipeline = 0;
        self.graphics_pipeline_dyn_mask = 0;
        self.dyn_modified_mask = 0;
    }

    /// `vkCmdExecuteCommands`: leaves all primary command buffer state
    /// undefined per Vulkan §6.7.
    #[inline(always)]
    pub fn on_execute_commands(&mut self, count: u32) {
        if count > 0 {
            self.reset_state();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vp(x: f32, y: f32, w: f32, h: f32) -> [u8; 24] {
        let vals = [x, y, w, h, 0.0f32, 1.0f32];
        let mut out = [0u8; 24];
        for (i, v) in vals.iter().enumerate() {
            out[i * 4..(i + 1) * 4].copy_from_slice(&v.to_ne_bytes());
        }
        out
    }

    fn sc(x: i32, y: i32, w: u32, h: u32) -> [u8; 16] {
        let mut out = [0u8; 16];
        out[0..4].copy_from_slice(&x.to_ne_bytes());
        out[4..8].copy_from_slice(&y.to_ne_bytes());
        out[8..12].copy_from_slice(&w.to_ne_bytes());
        out[12..16].copy_from_slice(&h.to_ne_bytes());
        out
    }

    #[test]
    fn pipeline_elision_respects_dynamic_and_static_state() {
        let mut cb = CmdBufState::new();
        let dyn_vp_sc = DYN_VIEWPORT | DYN_SCISSOR;

        // First bind forwards; identical re-bind elides.
        assert_eq!(cb.bind_pipeline(1, VK_PIPELINE_BIND_POINT_GRAPHICS, 10, dyn_vp_sc, true), BindAction::Forward);
        assert_eq!(cb.bind_pipeline(1, VK_PIPELINE_BIND_POINT_GRAPHICS, 10, dyn_vp_sc, true), BindAction::Elide);

        // Modifying viewport/scissor (declared dynamic by pipeline 10) still
        // permits eliding a redundant re-bind of pipeline 10.
        assert_eq!(cb.set_viewport(0, 1, Some(vp(0.0, 0.0, 1920.0, 1080.0)), true), BindAction::Forward);
        assert_eq!(cb.set_scissor(0, 1, Some(sc(0, 0, 1920, 1080)), true), BindAction::Forward);
        assert_eq!(cb.bind_pipeline(1, VK_PIPELINE_BIND_POINT_GRAPHICS, 10, dyn_vp_sc, true), BindAction::Elide);

        // Modifying a STATIC state (blend constants not in dyn_vp_sc) forces
        // the next re-bind of pipeline 10 to forward so the driver restores it.
        cb.on_dynamic_state_set(DYN_BLEND_CONSTANTS);
        assert_eq!(cb.bind_pipeline(1, VK_PIPELINE_BIND_POINT_GRAPHICS, 10, dyn_vp_sc, true), BindAction::Forward);
        assert_eq!(cb.bind_pipeline(1, VK_PIPELINE_BIND_POINT_GRAPHICS, 10, dyn_vp_sc, true), BindAction::Elide);

        // Fail-closed (`allow_elide = false`) always forwards while preserving
        // viewport/scissor invalidation on static pipelines.
        assert_eq!(cb.bind_pipeline(1, VK_PIPELINE_BIND_POINT_GRAPHICS, 10, dyn_vp_sc, false), BindAction::Forward);

        // Pipeline destruction epoch invalidates even identical handle and per-CB cache.
        cb.cache_pipeline_dyn_mask(1, 10, dyn_vp_sc);
        assert_eq!(cb.lookup_cached_pipeline_dyn_mask(1, 10), Some(dyn_vp_sc));
        assert_eq!(cb.lookup_cached_pipeline_dyn_mask(2, 10), None);
        assert_eq!(cb.bind_pipeline(2, VK_PIPELINE_BIND_POINT_GRAPHICS, 10, dyn_vp_sc, true), BindAction::Forward);
        assert_eq!(cb.bind_pipeline(2, VK_PIPELINE_BIND_POINT_GRAPHICS, 10, dyn_vp_sc, true), BindAction::Elide);

        // Switching to a pipeline with static viewport invalidates cached
        // viewport so switching back and re-setting the old viewport forwards.
        assert_eq!(cb.bind_pipeline(2, VK_PIPELINE_BIND_POINT_GRAPHICS, 20, 0, true), BindAction::Forward);
        assert_eq!(cb.bind_pipeline(2, VK_PIPELINE_BIND_POINT_GRAPHICS, 10, dyn_vp_sc, true), BindAction::Forward);
        assert_eq!(cb.set_viewport(0, 1, Some(vp(0.0, 0.0, 1920.0, 1080.0)), true), BindAction::Forward);
        assert_eq!(cb.set_viewport(0, 1, Some(vp(0.0, 0.0, 1920.0, 1080.0)), true), BindAction::Elide);

        // Compute pipeline is independent of graphics pipeline.
        assert_eq!(cb.bind_pipeline(2, VK_PIPELINE_BIND_POINT_COMPUTE, 99, 0, true), BindAction::Forward);
        assert_eq!(cb.bind_pipeline(2, VK_PIPELINE_BIND_POINT_COMPUTE, 99, 0, true), BindAction::Elide);
        assert_eq!(cb.bind_pipeline(2, VK_PIPELINE_BIND_POINT_GRAPHICS, 10, dyn_vp_sc, true), BindAction::Elide);
    }

    #[test]
    fn viewport_and_scissor_exact_byte_match_distinguishes_signed_zero() {
        let mut cb = CmdBufState::new();
        let pos_zero = vp(0.0, 0.0, 100.0, 100.0);
        let neg_zero = vp(-0.0, 0.0, 100.0, 100.0);
        assert_ne!(pos_zero, neg_zero);
        assert_eq!(cb.set_viewport(0, 1, Some(pos_zero), true), BindAction::Forward);
        assert_eq!(cb.set_viewport(0, 1, Some(pos_zero), true), BindAction::Elide);
        assert_eq!(cb.set_viewport(0, 1, Some(neg_zero), true), BindAction::Forward);

        // Multi-viewport call always forwards, updates slot 0.
        assert_eq!(cb.set_viewport(0, 2, Some(pos_zero), true), BindAction::Forward);
        assert_eq!(cb.set_viewport(0, 1, Some(pos_zero), true), BindAction::Elide);

        // ViewportWithCount invalidates viewport0.
        cb.on_dynamic_state_set(DYN_VIEWPORT_WITH_COUNT);
        assert_eq!(cb.set_viewport(0, 1, Some(pos_zero), true), BindAction::Forward);

        // Scissor exact match & change.
        let r1 = sc(0, 0, 1280, 720);
        let r2 = sc(10, 0, 1270, 720);
        assert_eq!(cb.set_scissor(0, 1, Some(r1), true), BindAction::Forward);
        assert_eq!(cb.set_scissor(0, 1, Some(r1), true), BindAction::Elide);
        assert_eq!(cb.set_scissor(0, 1, Some(r2), true), BindAction::Forward);
    }

    #[test]
    fn vertex_and_index_buffer_elision_and_v2_invalidation() {
        let mut cb = CmdBufState::new();
        assert_eq!(cb.bind_index_buffer(100, 0, 0), BindAction::Forward);
        assert_eq!(cb.bind_index_buffer(100, 0, 0), BindAction::Elide);
        assert_eq!(cb.bind_index_buffer(100, 4, 0), BindAction::Forward);
        assert_eq!(cb.bind_index_buffer(100, 4, 1), BindAction::Forward);
        cb.on_bind_index_buffer2();
        assert_eq!(cb.bind_index_buffer(100, 4, 1), BindAction::Forward);

        assert_eq!(cb.bind_vertex_buffers(0, &[1, 2], &[0, 64]), BindAction::Forward);
        assert_eq!(cb.bind_vertex_buffers(0, &[1, 2], &[0, 64]), BindAction::Elide);
        // Subset binding 1 matches!
        assert_eq!(cb.bind_vertex_buffers(1, &[2], &[64]), BindAction::Elide);
        // Changing offset on binding 1 forwards, keeps binding 0 valid.
        assert_eq!(cb.bind_vertex_buffers(1, &[2], &[128]), BindAction::Forward);
        assert_eq!(cb.bind_vertex_buffers(0, &[1], &[0]), BindAction::Elide);
        // BindVertexBuffers2 invalidates only the range it touches.
        cb.on_bind_vertex_buffers2(1, 1, true);
        assert_eq!(cb.bind_vertex_buffers(0, &[1], &[0]), BindAction::Elide);
        assert_eq!(cb.bind_vertex_buffers(1, &[2], &[128]), BindAction::Forward);
    }

    #[test]
    fn descriptor_set_perturbation_dynamic_offsets_and_layout_epoch() {
        let mut cb = CmdBufState::new();
        let epoch = 1u64;

        // Bind sets 0 and 1 with layout A, no dynamic offsets.
        assert_eq!(
            cb.bind_descriptor_sets(epoch, VK_PIPELINE_BIND_POINT_GRAPHICS, 1000, 0, &[11, 12], &[]),
            BindAction::Forward
        );
        assert_eq!(
            cb.bind_descriptor_sets(epoch, VK_PIPELINE_BIND_POINT_GRAPHICS, 1000, 0, &[11, 12], &[]),
            BindAction::Elide
        );
        // Binding subset set 0 with same layout A & 0 dyn offsets elides.
        assert_eq!(
            cb.bind_descriptor_sets(epoch, VK_PIPELINE_BIND_POINT_GRAPHICS, 1000, 0, &[11], &[]),
            BindAction::Elide
        );

        // Perturbation: binding set 1 with a DIFFERENT layout B must forward
        // AND invalidate set 0 (which was bound with layout A).
        assert_eq!(
            cb.bind_descriptor_sets(epoch, VK_PIPELINE_BIND_POINT_GRAPHICS, 2000, 1, &[12], &[]),
            BindAction::Forward
        );
        assert_eq!(
            cb.bind_descriptor_sets(epoch, VK_PIPELINE_BIND_POINT_GRAPHICS, 2000, 1, &[12], &[]),
            BindAction::Elide
        );
        // Re-binding set 0 with layout A must NOT elide because layout B may
        // have disturbed set 0.
        assert_eq!(
            cb.bind_descriptor_sets(epoch, VK_PIPELINE_BIND_POINT_GRAPHICS, 1000, 0, &[11], &[]),
            BindAction::Forward
        );

        // Dynamic offsets on single set: exact match elides, offset change forwards.
        assert_eq!(
            cb.bind_descriptor_sets(epoch, VK_PIPELINE_BIND_POINT_GRAPHICS, 1000, 2, &[22], &[64, 128]),
            BindAction::Forward
        );
        assert_eq!(
            cb.bind_descriptor_sets(epoch, VK_PIPELINE_BIND_POINT_GRAPHICS, 1000, 2, &[22], &[64, 128]),
            BindAction::Elide
        );
        assert_eq!(
            cb.bind_descriptor_sets(epoch, VK_PIPELINE_BIND_POINT_GRAPHICS, 1000, 2, &[22], &[64, 256]),
            BindAction::Forward
        );

        // Multi-set with dynamic offsets: exact repeat elides, single-set
        // subset does NOT falsely elide because split across sets is unknown.
        assert_eq!(
            cb.bind_descriptor_sets(epoch, VK_PIPELINE_BIND_POINT_GRAPHICS, 1000, 0, &[11, 12], &[16, 32]),
            BindAction::Forward
        );
        assert_eq!(
            cb.bind_descriptor_sets(epoch, VK_PIPELINE_BIND_POINT_GRAPHICS, 1000, 0, &[11, 12], &[16, 32]),
            BindAction::Elide
        );
        assert_eq!(
            cb.bind_descriptor_sets(epoch, VK_PIPELINE_BIND_POINT_GRAPHICS, 1000, 0, &[11], &[16]),
            BindAction::Forward
        );
        // And after single-set overwrote set 0, repeating the multi-set call forwards.
        assert_eq!(
            cb.bind_descriptor_sets(epoch, VK_PIPELINE_BIND_POINT_GRAPHICS, 1000, 0, &[11, 12], &[16, 32]),
            BindAction::Forward
        );

        // vkCmdPushConstants with same layout does NOT disturb; different layout DOES.
        cb.on_push_constants(epoch, 1000);
        assert_eq!(
            cb.bind_descriptor_sets(epoch, VK_PIPELINE_BIND_POINT_GRAPHICS, 1000, 0, &[11, 12], &[16, 32]),
            BindAction::Elide
        );
        cb.on_push_constants(epoch, 3000);
        assert_eq!(
            cb.bind_descriptor_sets(epoch, VK_PIPELINE_BIND_POINT_GRAPHICS, 1000, 0, &[11, 12], &[16, 32]),
            BindAction::Forward
        );

        // PipelineLayout destruction epoch bump invalidates even same handle.
        assert_eq!(
            cb.bind_descriptor_sets(epoch + 1, VK_PIPELINE_BIND_POINT_GRAPHICS, 1000, 0, &[11, 12], &[16, 32]),
            BindAction::Forward
        );
    }

    #[test]
    fn execute_commands_invalidates_all_tracked_state() {
        let mut cb = CmdBufState::new();
        let dyn_vp_sc = DYN_VIEWPORT | DYN_SCISSOR;
        assert_eq!(cb.bind_pipeline(1, VK_PIPELINE_BIND_POINT_GRAPHICS, 1, dyn_vp_sc, true), BindAction::Forward);
        assert_eq!(cb.bind_pipeline(1, VK_PIPELINE_BIND_POINT_COMPUTE, 2, 0, true), BindAction::Forward);
        assert_eq!(cb.set_viewport(0, 1, Some(vp(0.0, 0.0, 800.0, 600.0)), true), BindAction::Forward);
        assert_eq!(cb.set_scissor(0, 1, Some(sc(0, 0, 800, 600)), true), BindAction::Forward);
        assert_eq!(cb.bind_index_buffer(3, 0, 0), BindAction::Forward);
        assert_eq!(cb.bind_vertex_buffers(0, &[4], &[0]), BindAction::Forward);
        assert_eq!(
            cb.bind_descriptor_sets(1, VK_PIPELINE_BIND_POINT_GRAPHICS, 5, 0, &[6], &[]),
            BindAction::Forward
        );

        // Zero-count ExecuteCommands is a no-op; non-zero wipes everything.
        cb.on_execute_commands(0);
        assert_eq!(cb.bind_pipeline(1, VK_PIPELINE_BIND_POINT_GRAPHICS, 1, dyn_vp_sc, true), BindAction::Elide);

        cb.on_execute_commands(1);
        assert_eq!(cb.bind_pipeline(1, VK_PIPELINE_BIND_POINT_GRAPHICS, 1, dyn_vp_sc, true), BindAction::Forward);
        assert_eq!(cb.bind_pipeline(1, VK_PIPELINE_BIND_POINT_COMPUTE, 2, 0, true), BindAction::Forward);
        assert_eq!(cb.set_viewport(0, 1, Some(vp(0.0, 0.0, 800.0, 600.0)), true), BindAction::Forward);
        assert_eq!(cb.set_scissor(0, 1, Some(sc(0, 0, 800, 600)), true), BindAction::Forward);
        assert_eq!(cb.bind_index_buffer(3, 0, 0), BindAction::Forward);
        assert_eq!(cb.bind_vertex_buffers(0, &[4], &[0]), BindAction::Forward);
        assert_eq!(
            cb.bind_descriptor_sets(1, VK_PIPELINE_BIND_POINT_GRAPHICS, 5, 0, &[6], &[]),
            BindAction::Forward
        );
    }
}
