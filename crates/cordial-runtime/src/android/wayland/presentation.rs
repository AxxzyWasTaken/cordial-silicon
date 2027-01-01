//! Direct-scanout presentation hints: `wp_content_type_manager_v1`,
//! `wp_tearing_control_manager_v1`, and full-surface canvas opaque regions.

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, Ordering};

use super::libs::WlClient;
use super::protocol::{
    CONTENT_TYPE_DESTROY, CONTENT_TYPE_GAME, CONTENT_TYPE_INTERFACE, CONTENT_TYPE_MANAGER_DESTROY,
    CONTENT_TYPE_MANAGER_GET_SURFACE_CONTENT_TYPE, CONTENT_TYPE_MANAGER_INTERFACE, CONTENT_TYPE_SET_CONTENT_TYPE,
    TEARING_CONTROL_HINT_ASYNC, TEARING_CONTROL_HINT_VSYNC, TEARING_CONTROL_INTERFACE,
    TEARING_CONTROL_MANAGER_GET_TEARING_CONTROL, TEARING_CONTROL_SET_PRESENTATION_HINT, WL_COMPOSITOR_CREATE_REGION,
    WL_MARSHAL_FLAG_DESTROY, WL_REGION_ADD, WL_REGION_DESTROY, WL_REGISTRY_BIND, WL_SURFACE_COMMIT,
    WL_SURFACE_SET_OPAQUE_REGION, WlInterface,
};
use super::WaylandWindow;

/// Whether the active Vulkan swapchain was created with `VK_PRESENT_MODE_IMMEDIATE_KHR`.
/// Updated by `vulkan::swapchain` on successful `vkCreateSwapchainKHR` and
/// synchronised onto `wp_tearing_control_v1` by the Wayland pump thread.
static SWAPCHAIN_IMMEDIATE: AtomicBool = AtomicBool::new(false);

/// Inform the Wayland backend whether the active Vulkan swapchain is using
/// `VK_PRESENT_MODE_IMMEDIATE_KHR`, so `wp_tearing_control_v1` is requested
/// only when tearing is actually active (never during default MAILBOX / FIFO / VRR).
pub(in crate::android) fn set_swapchain_immediate(immediate: bool) {
    SWAPCHAIN_IMMEDIATE.store(immediate, Ordering::Release);
}

fn parse_tearing_env(raw: Option<&str>) -> Option<bool> {
    match raw.map(str::trim).map(str::to_ascii_lowercase).as_deref() {
        Some("1" | "on" | "true" | "yes" | "async") => Some(true),
        Some("0" | "off" | "false" | "no" | "vsync") => Some(false),
        _ => None,
    }
}

/// Whether Cordial should request `wp_tearing_control_v1.hint.async` on the
/// toplevel surface. Off by default unless the active swapchain is `IMMEDIATE`
/// or `CORDIAL_ALLOW_TEARING=1|on|true|yes|async` explicitly enables it.
fn should_request_async_tearing(swapchain_immediate: bool, allow_tearing_override: Option<bool>) -> bool {
    allow_tearing_override.unwrap_or(swapchain_immediate)
}

fn allow_tearing_override() -> Option<bool> {
    parse_tearing_env(std::env::var("CORDIAL_ALLOW_TEARING").ok().as_deref())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ContentTypePolicy {
    Auto,
    Off,
    Force,
}

fn parse_content_type_policy(raw: Option<&str>) -> ContentTypePolicy {
    match raw.map(str::trim).map(str::to_ascii_lowercase).as_deref() {
        Some("off" | "0" | "false" | "no") => ContentTypePolicy::Off,
        Some("force" | "1" | "on" | "true" | "yes") => ContentTypePolicy::Force,
        _ => ContentTypePolicy::Auto,
    }
}

pub(super) fn content_type_policy() -> ContentTypePolicy {
    parse_content_type_policy(std::env::var("CORDIAL_CONTENT_TYPE").ok().as_deref())
}

/// Whether Cordial should attach `wp_content_type_v1(GAME)` to GTK's toplevel
/// `parent_surface`.
///
/// On Hyprland, user `windowrule = content ...` rules attach an internal
/// `wp_content_type_v1` object when the xdg_toplevel maps; attaching after map
/// would trigger a fatal `already_constructed` protocol error if such a rule
/// exists. Pre-map attachment is always safe because Hyprland's rule engine
/// reuses an existing content-type object on the surface.
pub(super) fn should_attach_parent_content_type(
    policy: ContentTypePolicy,
    pre_map: bool,
    is_hyprland: bool,
) -> bool {
    match policy {
        ContentTypePolicy::Off => false,
        ContentTypePolicy::Force => true,
        ContentTypePolicy::Auto => pre_map || !is_hyprland,
    }
}

/// Human-readable startup summary for `wp_content_type_v1` presentation hints,
/// distinguishing compositor absence from env opt-out, Hyprland post-map
/// skipping, and bind failure.
pub(super) fn describe_content_type_status(
    policy: ContentTypePolicy,
    compositor_advertises_usable: bool,
    parent_attached: bool,
    parent_pre_map: bool,
    parent_skipped_post_map_hyprland: bool,
    canvas_attached: bool,
) -> &'static str {
    if policy == ContentTypePolicy::Off {
        return "disabled (CORDIAL_CONTENT_TYPE=off)";
    }
    if !compositor_advertises_usable {
        return "unavailable (compositor did not advertise usable wp_content_type_manager_v1)";
    }
    match (parent_attached, parent_pre_map, canvas_attached) {
        (true, true, true) => "game (toplevel pre-map + canvas)",
        (true, false, true) => "game (toplevel post-map + canvas)",
        (true, true, false) => "game (toplevel pre-map only)",
        (true, false, false) => "game (toplevel post-map only)",
        (false, _, true) if parent_skipped_post_map_hyprland => {
            "game (canvas only; toplevel skipped post-map on Hyprland)"
        }
        (false, _, true) => "game (canvas only)",
        (false, _, false) => "failed to bind wp_content_type_v1",
    }
}

/// Bind `wp_content_type_manager_v1`, attach `wp_content_type_v1(GAME)` to
/// `surface`, and immediately destroy the temporary manager factory proxy
/// (leaving the created `wp_content_type_v1` object alive per protocol spec).
pub(super) unsafe fn attach_game_content_type(
    wl: &WlClient,
    registry: *mut c_void,
    global: (u32, u32),
    surface: *mut c_void,
) -> *mut c_void {
    let (name, ver) = global;
    if ver == 0 {
        return std::ptr::null_mut();
    }
    let version = 1u32.min(ver);
    // SAFETY: caller guarantees `registry` and `surface` are live proxies on
    // this Wayland connection and `global` was advertised on `registry`.
    unsafe {
        let mgr = (wl.marshal_flags)(
            registry,
            WL_REGISTRY_BIND,
            &CONTENT_TYPE_MANAGER_INTERFACE as *const WlInterface,
            version,
            0,
            name,
            c"wp_content_type_manager_v1".as_ptr(),
            version,
            std::ptr::null_mut::<c_void>(),
        );
        if mgr.is_null() {
            return std::ptr::null_mut();
        }
        let ct = (wl.marshal_flags)(
            mgr,
            CONTENT_TYPE_MANAGER_GET_SURFACE_CONTENT_TYPE,
            &CONTENT_TYPE_INTERFACE,
            1,
            0,
            std::ptr::null_mut::<c_void>(),
            surface,
        );
        if !ct.is_null() {
            (wl.marshal_flags)(ct, CONTENT_TYPE_SET_CONTENT_TYPE, std::ptr::null(), 1, 0, CONTENT_TYPE_GAME);
        }
        (wl.marshal_flags)(
            mgr,
            CONTENT_TYPE_MANAGER_DESTROY,
            std::ptr::null(),
            1,
            WL_MARSHAL_FLAG_DESTROY,
        );
        ct
    }
}

/// Destroy a stale `wp_content_type_v1` proxy (e.g. if GTK replaced its
/// toplevel `wl_surface` between pre-map realize and post-map).
pub(super) unsafe fn destroy_content_type_proxy(wl: &WlClient, proxy: *mut c_void) {
    if proxy.is_null() {
        return;
    }
    // SAFETY: caller guarantees `proxy` is a live `wp_content_type_v1` on `wl`.
    unsafe {
        (wl.marshal_flags)(proxy, CONTENT_TYPE_DESTROY, std::ptr::null(), 1, WL_MARSHAL_FLAG_DESTROY);
    }
}

/// Logical surface-local opaque rectangle covering the entire canvas surface,
/// or `None` for degenerate non-positive dimensions.
pub(super) fn canvas_opaque_rect(w: i32, h: i32) -> Option<(i32, i32, i32, i32)> {
    (w > 0 && h > 0).then_some((0, 0, w, h))
}

/// Apply an exact full-surface opaque region in logical coordinates to
/// `surface`, destroying the temporary `wl_region` proxy immediately so no
/// Wayland object leaks across resizes.
///
/// Does NOT commit `surface`: callers on startup commit before handing the
/// surface to the engine, and callers during resize let the engine's own
/// Vulkan/EGL present commit latch the region without racing Mesa's explicit
/// sync state.
pub(super) unsafe fn set_surface_opaque_region(
    wl: &WlClient,
    compositor: *mut c_void,
    surface: *mut c_void,
    w: i32,
    h: i32,
) -> bool {
    let Some((x, y, rw, rh)) = canvas_opaque_rect(w, h) else {
        return false;
    };
    // SAFETY: caller guarantees `compositor` and `surface` are live Wayland
    // proxies on the connection owning `wl`, and this function runs on the
    // single Wayland pump thread. `wl_region` is destroyed with
    // `WL_MARSHAL_FLAG_DESTROY` immediately after `set_opaque_region` copies
    // its state into `surface`'s pending state.
    unsafe {
        let region = (wl.marshal_flags)(
            compositor,
            WL_COMPOSITOR_CREATE_REGION,
            wl.region_interface,
            1,
            0,
            std::ptr::null_mut::<c_void>(),
        );
        if region.is_null() {
            return false;
        }
        (wl.marshal_flags)(region, WL_REGION_ADD, std::ptr::null(), 1, 0, x, y, rw, rh);
        (wl.marshal_flags)(surface, WL_SURFACE_SET_OPAQUE_REGION, std::ptr::null(), 1, 0, region);
        (wl.marshal_flags)(region, WL_REGION_DESTROY, std::ptr::null(), 1, WL_MARSHAL_FLAG_DESTROY);
    }
    true
}

impl WaylandWindow {
    /// Update `wl_surface.set_opaque_region` on the canvas subsurface to match
    /// its logical extent `(0, 0, w, h)`.
    ///
    /// Cached on `(w, h)` so steady-state pumps emit zero Wayland requests.
    /// Does not commit `self.surface`: on resize, `apply_resize` or
    /// `fit_canvas` latches the updated opaque region cleanly without racing
    /// Mesa's explicit sync state.
    pub(super) fn set_canvas_opaque_region(&self, w: i32, h: i32) {
        if canvas_opaque_rect(w, h).is_none() {
            return;
        }
        let mut cached = self.canvas_opaque_size.lock().unwrap_or_else(|e| e.into_inner());
        if *cached == Some((w, h)) {
            return;
        }
        // SAFETY: `self.compositor` and `self.surface` are live proxies for
        // the process lifetime, and this runs on the single pump thread.
        if unsafe { set_surface_opaque_region(&self.wl, self.compositor, self.surface, w, h) } {
            *cached = Some((w, h));
        }
    }

    /// Synchronise `wp_tearing_control_v1` on `parent_surface` with the active
    /// swapchain's present mode and `CORDIAL_ALLOW_TEARING`.
    ///
    /// Lazily creates the protocol object only if async tearing is ever
    /// requested, so default MAILBOX / FIFO / VRR sessions incur zero tearing
    /// protocol state. If tearing is later turned off, sends `vsync` explicitly
    /// so compositors clear their tearing hint.
    pub(super) fn sync_tearing_control(&self) {
        if self.tearing_control_manager.is_null() {
            return;
        }
        let wants_async =
            should_request_async_tearing(SWAPCHAIN_IMMEDIATE.load(Ordering::Acquire), allow_tearing_override());
        let current_async = self.tearing_hint_async.load(Ordering::Acquire);
        if wants_async == current_async {
            return;
        }
        let mut slot = self.parent_tearing_control.lock().unwrap_or_else(|e| e.into_inner());
        if slot.is_null() {
            if !wants_async {
                return;
            }
            // SAFETY: `tearing_control_manager` and `parent_surface` are live
            // proxies on this connection; `get_tearing_control` has signature
            // "no". GTK4 does not use `wp_tearing_control_v1`, and Mesa only
            // touches `self.surface`, so attaching to `parent_surface` cannot
            // raise `tearing_control_exists`.
            let tc = unsafe {
                (self.wl.marshal_flags)(
                    self.tearing_control_manager,
                    TEARING_CONTROL_MANAGER_GET_TEARING_CONTROL,
                    &TEARING_CONTROL_INTERFACE,
                    1,
                    0,
                    std::ptr::null_mut::<c_void>(),
                    self.parent_surface,
                )
            };
            if tc.is_null() {
                return;
            }
            *slot = tc;
        }
        let hint = if wants_async { TEARING_CONTROL_HINT_ASYNC } else { TEARING_CONTROL_HINT_VSYNC };
        // SAFETY: `*slot` is a live `wp_tearing_control_v1` proxy,
        // `set_presentation_hint` has signature "u", and `parent_surface` is
        // committed on the GTK thread between frames.
        unsafe {
            (self.wl.marshal_flags)(*slot, TEARING_CONTROL_SET_PRESENTATION_HINT, std::ptr::null(), 1, 0, hint);
            (self.wl.marshal_flags)(self.parent_surface, WL_SURFACE_COMMIT, std::ptr::null(), 1, 0);
        }
        self.tearing_hint_async.store(wants_async, Ordering::Release);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::android::wayland::protocol::{
        CONTENT_TYPE_INTERFACE, CONTENT_TYPE_MANAGER_INTERFACE, TEARING_CONTROL_INTERFACE,
        TEARING_CONTROL_MANAGER_INTERFACE,
    };
    use std::ffi::CStr;

    #[test]
    fn presentation_protocol_tables_match_wayland_scanner() {
        // SAFETY: every table is a static wire definition with NUL-terminated
        // C strings verified against `wayland-scanner private-code`.
        unsafe {
            assert_eq!(CStr::from_ptr(CONTENT_TYPE_MANAGER_INTERFACE.name), c"wp_content_type_manager_v1");
            assert_eq!(CONTENT_TYPE_MANAGER_INTERFACE.version, 1);
            assert_eq!(CONTENT_TYPE_MANAGER_INTERFACE.method_count, 2);
            assert_eq!(CONTENT_TYPE_MANAGER_INTERFACE.event_count, 0);

            assert_eq!(CStr::from_ptr(CONTENT_TYPE_INTERFACE.name), c"wp_content_type_v1");
            assert_eq!(CONTENT_TYPE_INTERFACE.version, 1);
            assert_eq!(CONTENT_TYPE_INTERFACE.method_count, 2);
            assert_eq!(CONTENT_TYPE_INTERFACE.event_count, 0);

            assert_eq!(CStr::from_ptr(TEARING_CONTROL_MANAGER_INTERFACE.name), c"wp_tearing_control_manager_v1");
            assert_eq!(TEARING_CONTROL_MANAGER_INTERFACE.version, 1);
            assert_eq!(TEARING_CONTROL_MANAGER_INTERFACE.method_count, 2);
            assert_eq!(TEARING_CONTROL_MANAGER_INTERFACE.event_count, 0);

            assert_eq!(CStr::from_ptr(TEARING_CONTROL_INTERFACE.name), c"wp_tearing_control_v1");
            assert_eq!(TEARING_CONTROL_INTERFACE.version, 1);
            assert_eq!(TEARING_CONTROL_INTERFACE.method_count, 2);
            assert_eq!(TEARING_CONTROL_INTERFACE.event_count, 0);
        }
    }

    #[test]
    fn content_type_policy_avoids_hyprland_post_map_unless_forced() {
        assert_eq!(parse_content_type_policy(None), ContentTypePolicy::Auto);
        assert_eq!(parse_content_type_policy(Some("")), ContentTypePolicy::Auto);
        assert_eq!(parse_content_type_policy(Some("off")), ContentTypePolicy::Off);
        assert_eq!(parse_content_type_policy(Some("0")), ContentTypePolicy::Off);
        assert_eq!(parse_content_type_policy(Some("force")), ContentTypePolicy::Force);

        // Pre-map attachment on Hyprland is safe (rules reuse existing object).
        assert!(should_attach_parent_content_type(ContentTypePolicy::Auto, true, true));
        // Post-map attachment on Hyprland is skipped in Auto to avoid fatal
        // `already_constructed` when a user `content` window rule exists.
        assert!(!should_attach_parent_content_type(ContentTypePolicy::Auto, false, true));
        // Non-Hyprland compositors attach safely in both pre-map and post-map.
        assert!(should_attach_parent_content_type(ContentTypePolicy::Auto, false, false));
        // Explicit `off` / `force` overrides.
        assert!(!should_attach_parent_content_type(ContentTypePolicy::Off, true, false));
        assert!(should_attach_parent_content_type(ContentTypePolicy::Force, false, true));
    }

    #[test]
    fn content_type_status_reports_compositor_absence_and_attachment_modes() {
        assert_eq!(
            describe_content_type_status(ContentTypePolicy::Off, true, false, false, false, false),
            "disabled (CORDIAL_CONTENT_TYPE=off)"
        );
        assert_eq!(
            describe_content_type_status(ContentTypePolicy::Auto, false, false, false, false, false),
            "unavailable (compositor did not advertise usable wp_content_type_manager_v1)"
        );
        assert_eq!(
            describe_content_type_status(ContentTypePolicy::Auto, true, true, true, false, true),
            "game (toplevel pre-map + canvas)"
        );
        assert_eq!(
            describe_content_type_status(ContentTypePolicy::Auto, true, true, false, false, true),
            "game (toplevel post-map + canvas)"
        );
        assert_eq!(
            describe_content_type_status(ContentTypePolicy::Auto, true, true, true, false, false),
            "game (toplevel pre-map only)"
        );
        assert_eq!(
            describe_content_type_status(ContentTypePolicy::Auto, true, true, false, false, false),
            "game (toplevel post-map only)"
        );
        assert_eq!(
            describe_content_type_status(ContentTypePolicy::Auto, true, false, false, true, true),
            "game (canvas only; toplevel skipped post-map on Hyprland)"
        );
        assert_eq!(
            describe_content_type_status(ContentTypePolicy::Force, true, false, false, false, true),
            "game (canvas only)"
        );
        assert_eq!(
            describe_content_type_status(ContentTypePolicy::Auto, true, false, false, false, false),
            "failed to bind wp_content_type_v1"
        );
    }

    #[test]
    fn canvas_opaque_rect_covers_full_logical_surface_and_rejects_degenerate_sizes() {
        // HiDPI 3456x2234 at scale 2 is 1728x1117 logical surface coordinates.
        assert_eq!(canvas_opaque_rect(1728, 1117), Some((0, 0, 1728, 1117)));
        assert_eq!(canvas_opaque_rect(1280, 720), Some((0, 0, 1280, 720)));
        assert_eq!(canvas_opaque_rect(0, 720), None);
        assert_eq!(canvas_opaque_rect(1280, 0), None);
        assert_eq!(canvas_opaque_rect(-1, 720), None);
        assert_eq!(canvas_opaque_rect(1280, -1), None);
    }

    #[test]
    fn tearing_hint_is_off_for_vrr_mailbox_default_and_on_only_for_immediate_or_opt_in() {
        // Default VRR / MAILBOX / FIFO must never request async tearing.
        assert_eq!(parse_tearing_env(None), None);
        assert_eq!(parse_tearing_env(Some("")), None);
        assert!(!should_request_async_tearing(false, parse_tearing_env(None)));
        assert!(!should_request_async_tearing(false, parse_tearing_env(Some(""))));
        // IMMEDIATE enables async tearing by default.
        assert!(should_request_async_tearing(true, parse_tearing_env(None)));
        // Explicit user opt-in enables async tearing even if swapchain isn't IMMEDIATE yet.
        assert!(should_request_async_tearing(false, parse_tearing_env(Some("1"))));
        assert!(should_request_async_tearing(false, parse_tearing_env(Some("on"))));
        assert!(should_request_async_tearing(false, parse_tearing_env(Some("true"))));
        // Explicit opt-out disables async tearing even on IMMEDIATE.
        assert!(!should_request_async_tearing(true, parse_tearing_env(Some("0"))));
        assert!(!should_request_async_tearing(true, parse_tearing_env(Some("off"))));
        assert!(!should_request_async_tearing(true, parse_tearing_env(Some("false"))));
    }
}
