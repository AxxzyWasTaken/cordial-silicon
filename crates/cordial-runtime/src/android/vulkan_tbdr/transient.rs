//! TBDR MSAA transient attachment (`VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT`)
//! and `VK_MEMORY_PROPERTY_LAZILY_ALLOCATED_BIT` promotion rules.
//!
//! ## Scope & Driver Gating
//! Across 6 audited Roblox titles (2,567 images), `0` images set
//! `VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT` (`0x40`). All 4x MSAA color
//! (`r10g10b10a2_unorm`, `r8g8b8a8_unorm`) and depth (`z32_float`) render
//! targets total ~139.4 MiB of backing allocation and are created with
//! `samples=4, tiling=OPTIMAL, flags=0, pNext=NULL` and `usage=0x13` or `0x23`.
//!
//! Because `VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT` only saves physical memory
//! residency when the driver actually exposes a
//! `VK_MEMORY_PROPERTY_LAZILY_ALLOCATED_BIT` memory type (e.g., Turnip with
//! `has_lazy_bos`, mobile TBDR drivers, or future `hk` lazy BOs — current `hk`
//! exposes only `HOST_VISIBLE | DEVICE_LOCAL` types so promotion automatically
//! no-ops there with zero risk), ALL promotion is strictly gated on
//! `MemoryTypeCatalog::lazy_mask != 0`.
//!
//! ## VUID Soundness Invariants
//! 1. **Gated on lazy memory support:** When the physical device exposes no
//!    `LAZILY_ALLOCATED` memory type (`lazy_mask == 0`), neither `vkCreateImage`
//!    nor `vkGetDeviceImageMemoryRequirements*` rewrites anything.
//! 2. **Safe default — zero transfer-bit stripping (`CORDIAL_VK_TBDR_TRANSIENT_STRIP_TRANSFER=0`):**
//!    By default, ONLY images whose original `usage` is a non-empty subset of
//!    `{COLOR_ATTACHMENT_BIT, DEPTH_STENCIL_ATTACHMENT_BIT}` (zero transfer,
//!    sampled, storage, or input-attachment bits) are promoted. Because adding
//!    `TRANSIENT_ATTACHMENT_BIT` produces a strict superset of the original
//!    usage without removing any bit, `vkCmdResolveImage`, transfer barriers,
//!    render-pass transfer layouts, and `VkImageViewUsageCreateInfo` remain
//!    100% VUID-valid, while `vkCreateImageView` preserves exact view-inherited
//!    usage (`orig_usage`) on Vulkan 1.1+ devices for imageless framebuffers
//!    (`VUID-VkRenderPassBeginInfo-framebuffer-04627`).
//!    Stripping `TRANSFER_SRC | TRANSFER_DST` to promote `0x13`/`0x23` MSAA
//!    targets (such as Roblox's) requires explicit opt-in via
//!    `CORDIAL_VK_TBDR_TRANSIENT_STRIP_TRANSFER=1`.
//! 3. **Deterministic format-limit probe (no error-probing / no requirement drift):**
//!    Before rewriting `usage`, both `vkCreateImage` and
//!    `vkGetDeviceImageMemoryRequirements*` share ONE cached per-device
//!    `vkGetPhysicalDeviceImageFormatProperties` decision verifying
//!    `sampleCounts` and `maxExtent` for `(format, samples, orig_usage)`.
//! 4. **Strict `VUID-vkMapMemory-memory-00682` & `VUID-vkAllocateMemory-pAllocateInfo-01713`:**
//!    `LAZILY_ALLOCATED` memory redirection in `vkAllocateMemory` ONLY runs
//!    when ALL of the following hold:
//!    - `pAllocateInfo->pNext` contains `VkMemoryDedicatedAllocateInfo` with
//!      `image == promoted_transient_image && buffer == 0` and only whitelisted
//!      `pNext` structs (`VkMemoryDedicatedAllocateInfo`,
//!      `VkMemoryPriorityAllocateInfoEXT`).
//!    - The originally requested memory type is `DEVICE_LOCAL`, NOT already
//!      `LAZILY_ALLOCATED`, NOT `PROTECTED`, and **NOT `HOST_VISIBLE`** (never
//!      turning a mappable allocation into an unmappable one).
//!    - The chosen lazy memory type bit is present in the image's own
//!      `VkMemoryRequirements::memoryTypeBits`, and `allocationSize` fits
//!      within that memory type's `VkMemoryHeap::size`.

use std::ffi::c_void;

// ------------------------------------------------------------------ constants
// Verified against `/usr/include/vulkan/vulkan_core.h` (LP64 ABI, identical on
// x86_64 Linux and aarch64 Android per `guest_vk.rs` layout gate).

pub const VK_IMAGE_TYPE_2D: i32 = 1;
pub const VK_IMAGE_TILING_OPTIMAL: i32 = 0;

pub const VK_IMAGE_USAGE_TRANSFER_SRC_BIT: u32 = 0x0000_0001;
pub const VK_IMAGE_USAGE_TRANSFER_DST_BIT: u32 = 0x0000_0002;
pub const VK_IMAGE_USAGE_SAMPLED_BIT: u32 = 0x0000_0004;
pub const VK_IMAGE_USAGE_STORAGE_BIT: u32 = 0x0000_0008;
pub const VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT: u32 = 0x0000_0010;
pub const VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT: u32 = 0x0000_0020;
pub const VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT: u32 = 0x0000_0040;
pub const VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT: u32 = 0x0000_0080;

pub const ATTACHMENT_USAGE_MASK: u32 =
    VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
pub const TRANSFER_USAGE_MASK: u32 =
    VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
pub const ALLOWED_WITH_STRIP_USAGE_MASK: u32 = ATTACHMENT_USAGE_MASK | TRANSFER_USAGE_MASK;

pub const VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT: u32 = 0x0000_0001;
pub const VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT: u32 = 0x0000_0002;
pub const VK_MEMORY_PROPERTY_LAZILY_ALLOCATED_BIT: u32 = 0x0000_0010;
pub const VK_MEMORY_PROPERTY_PROTECTED_BIT: u32 = 0x0000_0020;

pub const VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO: i32 = 1_000_117_002;
pub const VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_2_CREATE_INFO_KHR: i32 = 1_000_668_003;
pub const VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO: i32 = 1_000_127_001;
pub const VK_STRUCTURE_TYPE_MEMORY_PRIORITY_ALLOCATE_INFO_EXT: i32 = 1_000_238_001;

// ------------------------------------------------------------------ C structs

/// 8-byte-aligned raw storage for `VkPhysicalDeviceMemoryProperties` (520B, align 8).
#[repr(C, align(8))]
#[derive(Clone, Copy)]
pub struct VkPhysicalDeviceMemoryPropertiesRaw(pub [u8; 520]);

impl Default for VkPhysicalDeviceMemoryPropertiesRaw {
    fn default() -> Self {
        Self([0u8; 520])
    }
}

/// 8-byte-aligned raw storage for `VkImageViewCreateInfo` (80B, align 8).
#[repr(C, align(8))]
#[derive(Clone, Copy)]
pub struct VkImageViewCreateInfoRaw(pub [u8; 80]);

#[repr(C)]
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct VkExtent3D {
    pub width: u32,
    pub height: u32,
    pub depth: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct VkImageFormatProperties {
    pub max_extent: VkExtent3D,
    pub max_mip_levels: u32,
    pub max_array_layers: u32,
    pub sample_counts: u32,
    pub max_resource_size: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkImageCreateInfo {
    pub s_type: i32,
    pub p_next: *const c_void,
    pub flags: u32,
    pub image_type: i32,
    pub format: i32,
    pub extent: VkExtent3D,
    pub mip_levels: u32,
    pub array_layers: u32,
    pub samples: u32,
    pub tiling: i32,
    pub usage: u32,
    pub sharing_mode: i32,
    pub queue_family_index_count: u32,
    pub p_queue_family_indices: *const u32,
    pub initial_layout: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkDeviceImageMemoryRequirements {
    pub s_type: i32,
    pub p_next: *const c_void,
    pub p_create_info: *const VkImageCreateInfo,
    pub plane_aspect: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct VkMemoryRequirements {
    pub size: u64,
    pub alignment: u64,
    pub memory_type_bits: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkMemoryRequirements2 {
    pub s_type: i32,
    pub p_next: *mut c_void,
    pub memory_requirements: VkMemoryRequirements,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkImageMemoryRequirementsInfo2 {
    pub s_type: i32,
    pub p_next: *const c_void,
    pub image: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkMemoryAllocateInfo {
    pub s_type: i32,
    pub p_next: *const c_void,
    pub allocation_size: u64,
    pub memory_type_index: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkMemoryDedicatedAllocateInfo {
    pub s_type: i32,
    pub p_next: *const c_void,
    pub image: u64,
    pub buffer: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkImageViewCreateInfoHead {
    pub s_type: i32,
    pub p_next: *const c_void,
    pub flags: u32,
    pub image: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkImageViewUsageCreateInfo {
    pub s_type: i32,
    pub p_next: *const c_void,
    pub usage: u32,
}

// ------------------------------------------------------------------ metadata

/// Metadata recorded for each `VkImage` promoted to `TRANSIENT_ATTACHMENT_BIT`.
#[derive(Clone, Copy, Debug)]
pub struct TransientImageRecord {
    /// Original `VkImageCreateInfo::usage` requested by the caller before promotion.
    pub orig_usage: u32,
    /// True if `TRANSFER_SRC_BIT` and/or `TRANSFER_DST_BIT` were stripped
    /// (only possible when opt-in `CORDIAL_VK_TBDR_TRANSIENT_STRIP_TRANSFER=1`).
    pub stripped_transfer: bool,
    /// Driver-reported `VkMemoryRequirements::memoryTypeBits`, populated on
    /// `vkGetImageMemoryRequirements*` (or queried on demand in `vkAllocateMemory`).
    pub allowed_type_bits: u32,
}

/// Physical device memory type summary used to choose VUID-valid
/// `VK_MEMORY_PROPERTY_LAZILY_ALLOCATED_BIT` memory types.
#[derive(Clone, Debug, Default)]
pub struct MemoryTypeCatalog {
    /// `VkMemoryType::propertyFlags` indexed by `memoryTypeIndex`.
    pub property_flags: Vec<u32>,
    /// `VkMemoryHeap::size` for each `memoryTypeIndex`'s heap (for
    /// `VUID-vkAllocateMemory-pAllocateInfo-01713`).
    pub heap_sizes: Vec<u64>,
    /// Bitmask of memory types with `LAZILY_ALLOCATED` (and neither
    /// `HOST_VISIBLE` nor `PROTECTED`).
    pub lazy_mask: u32,
    /// Bitmask of memory types with `DEVICE_LOCAL | LAZILY_ALLOCATED`.
    pub device_local_lazy_mask: u32,
}

impl MemoryTypeCatalog {
    pub fn from_types_and_heaps(types: &[(u32, u32)], heap_sizes_by_heap: &[u64]) -> Self {
        let mut property_flags = Vec::with_capacity(types.len().min(32));
        let mut heap_sizes = Vec::with_capacity(types.len().min(32));
        let mut lazy_mask = 0u32;
        let mut device_local_lazy_mask = 0u32;

        for (idx, &(f, heap_idx)) in types.iter().enumerate().take(32) {
            property_flags.push(f);
            let h_size = heap_sizes_by_heap.get(heap_idx as usize).copied().unwrap_or(0);
            heap_sizes.push(h_size);

            let bit = 1u32 << idx;
            let is_lazy = (f & VK_MEMORY_PROPERTY_LAZILY_ALLOCATED_BIT) != 0;
            let is_dev = (f & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0;
            let is_host = (f & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0;
            let is_prot = (f & VK_MEMORY_PROPERTY_PROTECTED_BIT) != 0;
            if is_lazy && !is_host && !is_prot && h_size > 0 {
                lazy_mask |= bit;
                if is_dev {
                    device_local_lazy_mask |= bit;
                }
            }
        }
        Self {
            property_flags,
            heap_sizes,
            lazy_mask,
            device_local_lazy_mask,
        }
    }

    /// Parse a 520-byte `VkPhysicalDeviceMemoryProperties` buffer:
    /// `memoryTypeCount@0`, `memoryTypes[32]@4` (8B: `propertyFlags@0, heapIndex@4`),
    /// `memoryHeapCount@260`, `memoryHeaps[16]@264` (16B: `size@0, flags@8`).
    pub fn from_raw_mem_props(raw: &VkPhysicalDeviceMemoryPropertiesRaw) -> Self {
        let b = &raw.0;
        let type_count = u32::from_ne_bytes([b[0], b[1], b[2], b[3]]).min(32) as usize;
        let heap_count = u32::from_ne_bytes([b[260], b[261], b[262], b[263]]).min(16) as usize;

        let mut heaps = Vec::with_capacity(heap_count);
        for h in 0..heap_count {
            let o = 264 + h * 16;
            let size = u64::from_ne_bytes([
                b[o],
                b[o + 1],
                b[o + 2],
                b[o + 3],
                b[o + 4],
                b[o + 5],
                b[o + 6],
                b[o + 7],
            ]);
            heaps.push(size);
        }

        let mut types = Vec::with_capacity(type_count);
        for i in 0..type_count {
            let o = 4 + i * 8;
            let flags = u32::from_ne_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]]);
            let heap_idx = u32::from_ne_bytes([b[o + 4], b[o + 5], b[o + 6], b[o + 7]]);
            types.push((flags, heap_idx));
        }
        Self::from_types_and_heaps(&types, &heaps)
    }

    /// Pick a compatible `LAZILY_ALLOCATED` memory type index for a dedicated
    /// transient MSAA image allocation, or `None` if redirecting would violate
    /// any VUID (`VUID-vkMapMemory-memory-00682`,
    /// `VUID-vkAllocateMemory-pAllocateInfo-01713`, or `memoryTypeBits`).
    pub fn select_lazy_memory_type(
        &self,
        orig_type_index: u32,
        allowed_type_bits: u32,
        allocation_size: u64,
    ) -> Option<u32> {
        if self.lazy_mask == 0 || allowed_type_bits == 0 || allocation_size == 0 {
            return None;
        }
        let orig_flags = *self.property_flags.get(orig_type_index as usize)?;
        // Never redirect if already lazy, not device-local, protected, OR
        // `HOST_VISIBLE` (an allocator requesting `HOST_VISIBLE` is allowed to
        // call `vkMapMemory`, which is illegal on `LAZILY_ALLOCATED` memory).
        if (orig_flags & VK_MEMORY_PROPERTY_LAZILY_ALLOCATED_BIT) != 0
            || (orig_flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) == 0
            || (orig_flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0
            || (orig_flags & VK_MEMORY_PROPERTY_PROTECTED_BIT) != 0
        {
            return None;
        }

        // Try `DEVICE_LOCAL | LAZILY_ALLOCATED` first, then any `LAZILY_ALLOCATED`,
        // requiring both `allowed_type_bits` and `allocation_size <= heap_size`.
        for mask in [
            allowed_type_bits & self.device_local_lazy_mask,
            allowed_type_bits & self.lazy_mask,
        ] {
            let mut m = mask;
            while m != 0 {
                let idx = m.trailing_zeros();
                m &= m - 1;
                let heap_size = self.heap_sizes.get(idx as usize).copied().unwrap_or(0);
                if allocation_size <= heap_size {
                    return Some(idx);
                }
            }
        }
        None
    }
}

// ------------------------------------------------------------------ pure rules

/// Decision produced by [`evaluate_transient_promotion`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TransientPromotion {
    pub new_usage: u32,
    pub stripped_transfer: bool,
}

/// Evaluate whether `info` structurally qualifies for
/// `VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT` promotion while upholding all
/// `VkImageCreateInfo` VUIDs.
///
/// When `allow_strip_transfer` is `false` (the default), ONLY images whose
/// original `usage` has zero transfer bits (`COLOR_ATTACHMENT` /
/// `DEPTH_STENCIL_ATTACHMENT` only) qualify.
#[inline]
pub fn evaluate_transient_promotion(
    info: &VkImageCreateInfo,
    allow_strip_transfer: bool,
) -> Option<TransientPromotion> {
    if info.samples <= 1
        || !info.samples.is_power_of_two()
        || info.image_type != VK_IMAGE_TYPE_2D
        || info.tiling != VK_IMAGE_TILING_OPTIMAL
        || info.mip_levels != 1
        || info.array_layers != 1
        || info.flags != 0
        || info.initial_layout != 0
        || !info.p_next.is_null()
    {
        return None;
    }
    if (info.usage & VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT) != 0 {
        return None;
    }
    if (info.usage & ATTACHMENT_USAGE_MASK) == 0
        || (info.usage & !ALLOWED_WITH_STRIP_USAGE_MASK) != 0
    {
        return None;
    }
    let has_transfer = (info.usage & TRANSFER_USAGE_MASK) != 0;
    if has_transfer && !allow_strip_transfer {
        return None;
    }
    let new_usage = (info.usage & !TRANSFER_USAGE_MASK) | VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT;
    Some(TransientPromotion {
        new_usage,
        stripped_transfer: has_transfer,
    })
}

/// Inspect a `VkMemoryAllocateInfo::pNext` chain and return `Some(image)` if
/// and only if:
/// 1. The chain contains a `VkMemoryDedicatedAllocateInfo` with `image != 0`
///    and `buffer == 0`, AND
/// 2. Every struct in the chain is on the safe whitelist
///    (`VkMemoryDedicatedAllocateInfo`, `VkMemoryPriorityAllocateInfoEXT`),
///    ruling out external/export/import memory and device-address allocations.
///
/// # Safety
/// `p_next` must be null or the head of a valid Vulkan `pNext` chain.
pub unsafe fn extract_dedicated_transient_image(mut p_next: *const c_void) -> Option<u64> {
    let mut dedicated_image: Option<u64> = None;
    let mut depth = 0usize;
    while !p_next.is_null() {
        depth += 1;
        if depth > 16 {
            return None;
        }
        // SAFETY: every Vulkan `pNext` node begins with `sType: i32` at offset 0
        // and `pNext: *const c_void` at offset 8 (LP64 ABI).
        let s_type = unsafe { std::ptr::read_unaligned(p_next as *const i32) };
        match s_type {
            VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO => {
                // SAFETY: `sType` verified as `VkMemoryDedicatedAllocateInfo`.
                let dai = unsafe {
                    std::ptr::read_unaligned(p_next as *const VkMemoryDedicatedAllocateInfo)
                };
                if dai.image == 0 || dai.buffer != 0 {
                    return None;
                }
                dedicated_image = Some(dai.image);
                p_next = dai.p_next;
            }
            VK_STRUCTURE_TYPE_MEMORY_PRIORITY_ALLOCATE_INFO_EXT => {
                // SAFETY: `pNext` lives at byte offset 8 of any Vulkan struct.
                p_next = unsafe {
                    std::ptr::read_unaligned((p_next as *const u8).add(8) as *const *const c_void)
                };
            }
            _ => return None,
        }
    }
    dedicated_image
}

/// Result of inspecting a `VkImageViewCreateInfo::pNext` chain when targeting
/// an image whose transfer bits were stripped under opt-in mode.
#[derive(Clone, Copy)]
pub enum ImageViewUsageAction {
    /// No `VkImageViewUsageCreateInfo` with stripped transfer bits was found.
    PassThrough,
    /// Node 0 in `pNext` is `VkImageViewUsageCreateInfo` with stripped transfer
    /// bits; caller can shallow-copy `VkImageViewCreateInfo` to point to this
    /// sanitized node without mutating caller memory.
    SanitizeFirst(VkImageViewUsageCreateInfo),
    /// `VkImageViewUsageCreateInfo` with stripped transfer bits appeared deeper
    /// in the `pNext` chain (behind unknown extension structs).
    NestedWithStrippedBits,
}

/// Return `true` if `p_next` already contains a `VkImageViewUsageCreateInfo`
/// or `VkImageViewUsage2CreateInfoKHR` (or exceeds 16 nodes, failing safe so we
/// do not inject a duplicate usage struct).
///
/// # Safety
/// `p_next` must be null or the head of a valid Vulkan `pNext` chain.
pub unsafe fn pnext_has_image_view_usage(mut p_next: *const c_void) -> bool {
    let mut depth = 0usize;
    while !p_next.is_null() {
        if depth >= 16 {
            return true;
        }
        // SAFETY: every Vulkan `pNext` node starts with `sType: i32` at offset 0.
        let s_type = unsafe { std::ptr::read_unaligned(p_next as *const i32) };
        if s_type == VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO
            || s_type == VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_2_CREATE_INFO_KHR
        {
            return true;
        }
        // SAFETY: `pNext` lives at byte offset 8 of any Vulkan struct.
        p_next = unsafe {
            std::ptr::read_unaligned((p_next as *const u8).add(8) as *const *const c_void)
        };
        depth += 1;
    }
    false
}

/// Walk `VkImageViewCreateInfo::pNext` up to 16 nodes to check whether a
/// `VkImageViewUsageCreateInfo` carries stripped transfer bits.
///
/// # Safety
/// `p_next` must be null or the head of a valid Vulkan `pNext` chain.
pub unsafe fn inspect_image_view_usage_chain(mut p_next: *const c_void) -> ImageViewUsageAction {
    let mut depth = 0usize;
    while !p_next.is_null() && depth < 16 {
        // SAFETY: every Vulkan `pNext` node begins with `sType: i32` at offset 0
        // and `pNext: *const c_void` at offset 8 (LP64 ABI).
        let s_type = unsafe { std::ptr::read_unaligned(p_next as *const i32) };
        if s_type == VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO {
            // SAFETY: `sType` verified as `VkImageViewUsageCreateInfo`.
            let mut vu =
                unsafe { std::ptr::read_unaligned(p_next as *const VkImageViewUsageCreateInfo) };
            if (vu.usage & TRANSFER_USAGE_MASK) != 0 && (vu.usage & ATTACHMENT_USAGE_MASK) != 0 {
                if depth == 0 {
                    vu.usage =
                        (vu.usage & !TRANSFER_USAGE_MASK) | VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT;
                    return ImageViewUsageAction::SanitizeFirst(vu);
                }
                return ImageViewUsageAction::NestedWithStrippedBits;
            }
            return ImageViewUsageAction::PassThrough;
        }
        // SAFETY: `pNext` lives at byte offset 8 of any Vulkan struct.
        p_next = unsafe {
            std::ptr::read_unaligned((p_next as *const u8).add(8) as *const *const c_void)
        };
        depth += 1;
    }
    ImageViewUsageAction::PassThrough
}

#[cfg(test)]
mod tests {
    use super::*;

    fn msaa4_info(usage: u32) -> VkImageCreateInfo {
        VkImageCreateInfo {
            s_type: 14,
            p_next: std::ptr::null(),
            flags: 0,
            image_type: VK_IMAGE_TYPE_2D,
            format: 64,
            extent: VkExtent3D {
                width: 2658,
                height: 1718,
                depth: 1,
            },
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
    fn vulkan_transient_struct_sizes_and_aligns_match_lp64_abi() {
        assert_eq!(std::mem::size_of::<VkPhysicalDeviceMemoryPropertiesRaw>(), 520);
        assert_eq!(std::mem::align_of::<VkPhysicalDeviceMemoryPropertiesRaw>(), 8);
        assert_eq!(std::mem::size_of::<VkImageViewCreateInfoRaw>(), 80);
        assert_eq!(std::mem::align_of::<VkImageViewCreateInfoRaw>(), 8);
        assert_eq!(std::mem::size_of::<VkImageFormatProperties>(), 32);
        assert_eq!(std::mem::align_of::<VkImageFormatProperties>(), 8);
        assert_eq!(std::mem::size_of::<VkImageCreateInfo>(), 88);
        assert_eq!(std::mem::size_of::<VkDeviceImageMemoryRequirements>(), 32);
        assert_eq!(std::mem::size_of::<VkMemoryRequirements>(), 24);
        assert_eq!(std::mem::size_of::<VkMemoryRequirements2>(), 40);
        assert_eq!(std::mem::size_of::<VkImageMemoryRequirementsInfo2>(), 24);
        assert_eq!(std::mem::size_of::<VkMemoryAllocateInfo>(), 32);
        assert_eq!(std::mem::size_of::<VkMemoryDedicatedAllocateInfo>(), 32);
        assert_eq!(std::mem::size_of::<VkImageViewUsageCreateInfo>(), 24);
    }

    #[test]
    fn default_mode_never_strips_transfer_bits_and_opt_in_handles_roblox_msaa4() {
        // Default (`allow_strip_transfer = false`): usage=0x13 is NOT promoted!
        let color_xfer = msaa4_info(0x13);
        assert!(evaluate_transient_promotion(&color_xfer, false).is_none());

        // Pure attachment (`0x10`, `0x20`) promotes even with transfer stripping OFF.
        let pure_color = msaa4_info(VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT);
        let promo_pure = evaluate_transient_promotion(&pure_color, false)
            .expect("pure MSAA4 color attachment must promote by default");
        assert_eq!(
            promo_pure.new_usage,
            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT
        );
        assert!(!promo_pure.stripped_transfer);

        // Opt-in (`allow_strip_transfer = true`): promotes Roblox MSAA4 color (0x13) & depth (0x23).
        let promo_c = evaluate_transient_promotion(&color_xfer, true).expect("opt-in color MSAA4");
        assert_eq!(
            promo_c.new_usage,
            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT
        );
        assert!(promo_c.stripped_transfer);

        let promo_d = evaluate_transient_promotion(&msaa4_info(0x23), true).expect("opt-in depth");
        assert_eq!(
            promo_d.new_usage,
            VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT
        );
        assert!(promo_d.stripped_transfer);

        // Negative safety cases: must NEVER promote even with opt-in.
        let mut s1 = msaa4_info(0x10);
        s1.samples = 1;
        assert!(evaluate_transient_promotion(&s1, true).is_none());
        assert!(
            evaluate_transient_promotion(&msaa4_info(0x10 | VK_IMAGE_USAGE_SAMPLED_BIT), true)
                .is_none()
        );
        assert!(
            evaluate_transient_promotion(&msaa4_info(0x10 | VK_IMAGE_USAGE_STORAGE_BIT), true)
                .is_none()
        );
        assert!(evaluate_transient_promotion(
            &msaa4_info(0x10 | VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT),
            true
        )
        .is_none());
        assert!(evaluate_transient_promotion(
            &msaa4_info(0x10 | VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT),
            true
        )
        .is_none());
        assert!(evaluate_transient_promotion(&msaa4_info(TRANSFER_USAGE_MASK), true).is_none());

        let mut with_flags = msaa4_info(0x10);
        with_flags.flags = 0x8;
        assert!(evaluate_transient_promotion(&with_flags, true).is_none());
        let mut linear = msaa4_info(0x10);
        linear.tiling = 1;
        assert!(evaluate_transient_promotion(&linear, true).is_none());
        let mut layered = msaa4_info(0x10);
        layered.array_layers = 2;
        assert!(evaluate_transient_promotion(&layered, true).is_none());
        let dummy: i32 = 1;
        let mut with_pnext = msaa4_info(0x10);
        with_pnext.p_next = &dummy as *const i32 as *const c_void;
        assert!(evaluate_transient_promotion(&with_pnext, true).is_none());
    }

    #[test]
    fn lazy_memory_type_selection_never_redirects_host_visible_and_checks_heap_size() {
        let gib = 1024u64 * 1024 * 1024;
        let mib = 1024u64 * 1024;

        // Current `hk`: no lazy type -> lazy_mask == 0 -> never redirects.
        let hk_now = MemoryTypeCatalog::from_types_and_heaps(
            &[
                (VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, 0),
                (VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, 0),
            ],
            &[16 * gib],
        );
        assert_eq!(hk_now.lazy_mask, 0);
        assert_eq!(hk_now.select_lazy_memory_type(0, 0b11, 64 * mib), None);

        // Turnip / future TBDR driver: type 0 = DEVICE_LOCAL, type 1 = HOST_VISIBLE|DEVICE_LOCAL,
        // type 2 = DEVICE_LOCAL|LAZILY_ALLOCATED on heap 1 (256 MiB).
        let tbdr = MemoryTypeCatalog::from_types_and_heaps(
            &[
                (VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0),
                (VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, 0),
                (VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_LAZILY_ALLOCATED_BIT, 1),
            ],
            &[8 * gib, 256 * mib],
        );
        assert_ne!(tbdr.lazy_mask, 0);
        // Non-host-visible DEVICE_LOCAL fits in 256 MiB lazy heap -> redirects to type 2.
        assert_eq!(tbdr.select_lazy_memory_type(0, 0b111, 128 * mib), Some(2));
        // Exceeds lazy heap size (VUID-vkAllocateMemory-pAllocateInfo-01713) -> rejected!
        assert_eq!(tbdr.select_lazy_memory_type(0, 0b111, 512 * mib), None);
        // Not in image's memoryTypeBits -> rejected!
        assert_eq!(tbdr.select_lazy_memory_type(0, 0b011, 128 * mib), None);
        // HOST_VISIBLE request -> NEVER redirected (upholds VUID-vkMapMemory-memory-00682)!
        assert_eq!(tbdr.select_lazy_memory_type(1, 0b111, 128 * mib), None);
    }

    #[test]
    fn raw_mem_props_parser_extracts_types_and_heap_sizes() {
        let mut raw = VkPhysicalDeviceMemoryPropertiesRaw::default();
        // 2 memory types, 2 heaps
        raw.0[0..4].copy_from_slice(&2u32.to_ne_bytes());
        // type 0: DEVICE_LOCAL, heap 0
        raw.0[4..8].copy_from_slice(&VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT.to_ne_bytes());
        raw.0[8..12].copy_from_slice(&0u32.to_ne_bytes());
        // type 1: DEVICE_LOCAL | LAZILY_ALLOCATED, heap 1
        raw.0[12..16].copy_from_slice(
            &(VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_LAZILY_ALLOCATED_BIT)
                .to_ne_bytes(),
        );
        raw.0[16..20].copy_from_slice(&1u32.to_ne_bytes());
        // heap count = 2 at offset 260
        raw.0[260..264].copy_from_slice(&2u32.to_ne_bytes());
        // heap 0 size = 4 GiB at offset 264
        raw.0[264..272].copy_from_slice(&(4u64 << 30).to_ne_bytes());
        // heap 1 size = 512 MiB at offset 280
        raw.0[280..288].copy_from_slice(&(512u64 << 20).to_ne_bytes());

        let cat = MemoryTypeCatalog::from_raw_mem_props(&raw);
        assert_eq!(cat.lazy_mask, 0b10);
        assert_eq!(cat.heap_sizes, vec![4u64 << 30, 512u64 << 20]);
        assert_eq!(cat.select_lazy_memory_type(0, 0b11, 256u64 << 20), Some(1));
        assert_eq!(cat.select_lazy_memory_type(0, 0b11, 600u64 << 20), None);
    }

    #[test]
    fn image_view_usage_chain_detects_first_and_nested_nodes() {
        let vu = VkImageViewUsageCreateInfo {
            s_type: VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO,
            p_next: std::ptr::null(),
            usage: VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
        };
        // Depth 0 -> SanitizeFirst
        // SAFETY: stack local valid `VkImageViewUsageCreateInfo`.
        let depth0 = unsafe { inspect_image_view_usage_chain(&vu as *const _ as *const c_void) };
        match depth0 {
            ImageViewUsageAction::SanitizeFirst(san) => {
                assert_eq!(
                    san.usage,
                    VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT
                );
            }
            _ => panic!("expected SanitizeFirst"),
        }

        // Depth 1 behind another struct -> NestedWithStrippedBits
        #[repr(C)]
        struct OtherNode {
            s_type: i32,
            p_next: *const c_void,
        }
        let other = OtherNode {
            s_type: 1_000_156_001,
            p_next: &vu as *const _ as *const c_void,
        };
        // SAFETY: stack local valid `pNext` chain.
        let depth1 =
            unsafe { inspect_image_view_usage_chain(&other as *const _ as *const c_void) };
        assert!(matches!(depth1, ImageViewUsageAction::NestedWithStrippedBits));
    }

    #[test]
    fn dedicated_pnext_extraction_whitelists_safe_structs_only() {
        let dai = VkMemoryDedicatedAllocateInfo {
            s_type: VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO,
            p_next: std::ptr::null(),
            image: 0xDEAD_BEEF,
            buffer: 0,
        };
        // SAFETY: stack local valid struct.
        let img = unsafe { extract_dedicated_transient_image(&dai as *const _ as *const c_void) };
        assert_eq!(img, Some(0xDEAD_BEEF));

        let dai_buf = VkMemoryDedicatedAllocateInfo { buffer: 42, ..dai };
        // SAFETY: stack local valid struct.
        let buf =
            unsafe { extract_dedicated_transient_image(&dai_buf as *const _ as *const c_void) };
        assert_eq!(buf, None);

        #[repr(C)]
        struct ExportNode {
            s_type: i32,
            p_next: *const c_void,
            handle_types: u32,
        }
        let exp = ExportNode {
            s_type: 1_000_072_002,
            p_next: &dai as *const _ as *const c_void,
            handle_types: 1,
        };
        // SAFETY: stack local valid chain.
        let exp_res =
            unsafe { extract_dedicated_transient_image(&exp as *const _ as *const c_void) };
        assert_eq!(exp_res, None);
    }
}
