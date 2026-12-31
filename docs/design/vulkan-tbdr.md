# Vulkan TBDR & Command-Buffer Interception Layer

`crates/cordial-runtime/src/android/vulkan_tbdr/` adds a pure Vulkan API layer
inside `cordial-runtime`, chained after `vulkan_etc` in `vkGetInstanceProcAddr`
and `vkGetDeviceProcAddr`. Nothing patches or hooks `libroblox.so` (ADR-001).

## Environment variables

| Variable | Default | Effect |
|---|---:|---|
| `CORDIAL_VK_TBDR` | `1` | Master switch for the layer. Setting `0`, `off`, `false`, or `no` disables all sub-features. |
| `CORDIAL_VK_TBDR_TRANSIENT` | `1` | Promotes pure non-sampled MSAA color/depth attachments (`samples > 1`, `tiling == OPTIMAL`, `initialLayout == UNDEFINED`, no `SAMPLED`/`STORAGE`/`TRANSFER` bits) to `VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT` and redirects dedicated non-`HOST_VISIBLE` allocations to a `VK_MEMORY_PROPERTY_LAZILY_ALLOCATED_BIT` memory type when the physical device exposes one. |
| `CORDIAL_VK_TBDR_TRANSIENT_STRIP_TRANSFER` | `0` | Explicit opt-in to also strip `TRANSFER_SRC_BIT \| TRANSFER_DST_BIT` when promoting non-sampled MSAA attachments. A per-device transfer monitor disarms stripping for unseen formats if any copy, blit, resolve, or clear touches a stripped image. |
| `CORDIAL_VK_TBDR_STATE_ELISION` | `0` | Opt-in per-`VkCommandBuffer` redundant bind elision (`vkCmdBindPipeline`, `vkCmdSetViewport`/`vkCmdSetScissor` `(0, 1)`, `vkCmdBindIndexBuffer`, `vkCmdBindVertexBuffers`, `vkCmdBindDescriptorSets`). |
| `CORDIAL_VK_TBDR_STATS` | `0` | Prints a summary line every 300 presents and on process exit, including any per-device or global fail-closed disable bitmask. |

## Defaults and current driver behaviour

- **Zero runtime hook overhead on drivers without lazy memory (such as current Mesa `hk`):**
  `device_created` queries `vkGetPhysicalDeviceMemoryProperties` once when a
  `VkDevice` is created. When `lazy_mask == 0` and
  `CORDIAL_VK_TBDR_STATE_ELISION=0`, `vkGetDeviceProcAddr` skips hooking all
  image, memory, command-buffer, and transfer commands for that device; only
  `vkDestroyDevice` stays hooked to release the `DeviceState` entry.
- **Why `CORDIAL_VK_TBDR_STATE_ELISION` defaults to `0`:**
  Mesa `hk` and the Mesa Vulkan runtime already early-out identical graphics
  pipeline, viewport, scissor, vertex-buffer, and descriptor-set binds, and the
  layer runs after guest-to-host dispatch. Enable it only for controlled A/B/B/A
  CPU-time measurements on target hardware. Note that `hk` checks `update_seq`
  on same-set descriptor rebinds, which can hide an application bug where a
  non-`UPDATE_AFTER_BIND` set is updated and rebound; check descriptor freshness
  first if visual corruption appears during A/B testing (`INFERRED` until tested
  on live Roblox frames).
- **Per-device isolation and fail-closed safety:**
  Each `VkDevice` owns its own dispatch table, pipeline/layout epochs, format
  probe cache, and transient-image registry, cleaned up in `vkDestroyDevice`.
  Resolving an unmodeled dynamic-state or binding extension command disables
  only the affected elision category on that device (or globally for
  `vkGetInstanceProcAddr`) and surfaces the mask in `format_summary()`.

## Intentionally skipped transforms

- **`MAIN_3D_MSAA4` `STORE -> DONT_CARE` and `local_read` pass merging:**
  Live M4 Max traces across six Roblox titles show Roblox already emits
  `STORE_OP_DONT_CARE` on MSAA4 color and depth attachments, and bloom samples
  the half-res resolved HDR image before `FINAL_UI_COMP` (`0.0 MiB/frame` gain).
- **SPIR-V `NoContraction` stripping:**
  Audited NIR shader dumps contained zero user fragment `NoContraction` ops,
  while compute `exact` ops guard compensated arithmetic.
