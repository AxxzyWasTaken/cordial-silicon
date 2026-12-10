//! The startup splash: a small window with the icon and a progress bar, up
//! from after asset extraction until the game window maps.
//!
//! **Why it exists.** Everything `cordial-run` does before the engine asks
//! for its window -- resolving the engine's imports, linking `libroblox.so`,
//! `JNI_OnLoad`, the client-settings fetch -- happened with nothing on screen,
//! so a launch from the desktop entry looked like a click that did nothing for
//! a second or two.
//!
//! **The bar moves between steps, not during one.** GTK lives on the main
//! thread (see `host_window`'s note on why it cannot have one of its own),
//! and the main thread is the one doing the loading, so nothing repaints while
//! a step runs. [`step`] repaints by iterating the main context itself before
//! the next step starts. A step that blocks -- the settings fetch on a slow
//! network -- shows as the bar holding at that step's label, which is at least
//! the truth about where the time is going.
//!
//! **Wayland only.** On X11 GTK is not brought up until the text editor needs
//! it, with its own backend and renderer settings (`x11_editor`), and starting
//! it earlier for a splash would decide those for it.
//!
//! **Two things have to happen before the splash can exist, and both are
//! about it being the first GTK toplevel in the process.** GTK chooses its
//! renderer once, from `GSK_RENDERER`, when the first surface is realised, so
//! [`crate::gtk_renderer::settle`] runs first -- otherwise the splash would
//! fix the renderer the probe exists to choose (issue #53). And `gtk_init`
//! calls `setlocale(LC_ALL, "")`, which used to happen only when the game
//! window opened and now would happen before `libroblox.so` is even linked;
//! the locale is put back to what it was here and [`apply_deferred_locale`]
//! applies GTK's at the point it used to happen, so the engine's static
//! initialisers and `JNI_OnLoad` run under the same locale as before.
//!
//! `CORDIAL_SPLASH=off` skips it, which is also the control for any claim
//! that it changed how long a launch takes.

use gtk::prelude::*;
use libadwaita as adw;
use libadwaita::gtk;

/// Turns the splash off. Read once, when [`show`] is called.
pub const ENV: &str = "CORDIAL_SPLASH";

struct Splash {
    window: adw::Window,
    bar: gtk::ProgressBar,
    status: gtk::Label,
}

thread_local! {
    static SPLASH: std::cell::RefCell<Option<Splash>> = const { std::cell::RefCell::new(None) };
    static DEFERRED_LOCALE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether the environment asks for no splash.
pub fn disabled_by(value: Option<&str>) -> bool {
    matches!(
        value.map(|v| v.trim().to_ascii_lowercase()).as_deref(),
        Some("off" | "0" | "false" | "no")
    )
}

/// Show the splash, if it is wanted and GTK can come up. Never an error: a
/// splash that cannot open is a launch without a splash, not a failed launch.
///
/// Call on the thread that will later open the game window, after
/// [`crate::gtk_renderer::begin`].
pub fn show() {
    if disabled_by(std::env::var(ENV).ok().as_deref()) {
        return;
    }
    crate::gtk_renderer::settle();
    let before = current_locale();
    if let Err(e) = crate::host_window::init_wayland() {
        println!("  splash: skipped, no display ({e})");
        return;
    }
    if let Some(locale) = before {
        restore_locale(&locale);
        DEFERRED_LOCALE.with(|d| d.set(true));
    }
    let splash = build();
    splash.window.present();
    SPLASH.with(|s| *s.borrow_mut() = Some(splash));
    pump();
}

/// Move the bar to `fraction` (0 to 1) and say what is being done now.
/// Does nothing when there is no splash.
pub fn step(fraction: f64, what: &str) {
    let shown = SPLASH.with(|s| {
        let s = s.borrow();
        let Some(splash) = s.as_ref() else {
            return false;
        };
        splash.bar.set_fraction(fraction.clamp(0.0, 1.0));
        splash.status.set_label(what);
        true
    });
    if shown {
        pump();
    }
}

/// Close the splash. Called once the game window has mapped, so the desktop
/// is never left with nothing showing between the two.
pub fn finish() {
    if let Some(splash) = SPLASH.with(|s| s.borrow_mut().take()) {
        splash.bar.set_fraction(1.0);
        splash.window.close();
        pump();
    }
}

/// Apply the locale `gtk_init` would have set, if [`show`] held it back.
/// Called where GTK used to be initialised, before the game window opens.
pub fn apply_deferred_locale() {
    if DEFERRED_LOCALE.with(|d| d.replace(false)) {
        // SAFETY: on the main thread, at a point where GTK itself would have
        // made this exact call before the splash existed.
        unsafe { libc::setlocale(libc::LC_ALL, c"".as_ptr()) };
    }
}

fn current_locale() -> Option<std::ffi::CString> {
    // SAFETY: a query, with a null locale. The returned string is owned by
    // libc and may be overwritten by the next call, so it is copied at once.
    let p = unsafe { libc::setlocale(libc::LC_ALL, std::ptr::null()) };
    if p.is_null() {
        return None;
    }
    // SAFETY: non-null, and libc's locale strings are NUL-terminated.
    Some(unsafe { std::ffi::CStr::from_ptr(p) }.to_owned())
}

fn restore_locale(locale: &std::ffi::CStr) {
    // SAFETY: on the thread that just ran `gtk_init`, before anything else
    // has read the locale it set.
    unsafe { libc::setlocale(libc::LC_ALL, locale.as_ptr()) };
}

/// Let GTK draw what [`step`] changed. Bounded by both a count and a time,
/// because this is called on the launch's critical path and must never turn
/// into waiting.
fn pump() {
    let ctx = gtk::glib::MainContext::default();
    let until = std::time::Instant::now() + std::time::Duration::from_millis(16);
    for _ in 0..32 {
        if !ctx.iteration(false) || std::time::Instant::now() > until {
            break;
        }
    }
}

/// The icon from the theme when it is installed there, and otherwise from the
/// copy compiled into this binary. A hand-run `cordial-run` or uninstalled
/// build has no icon in the theme, and GTK's stand-in for a missing one is a
/// broken-image glyph in the middle of the splash.
fn icon() -> gtk::Image {
    const CORDIAL_SVG: &[u8] = include_bytes!(
        "../../../packaging/icons/hicolor/scalable/apps/io.github.AxxzyWasTaken.CordialSilicon.svg"
    );
    const FROSTBITE_SVG: &[u8] = include_bytes!(
        "../../../packaging/icons/hicolor/scalable/apps/io.github.AxxzyWasTaken.CordialSilicon.Frostbite.svg"
    );
    let brand = crate::branding::current();
    let icon_name = brand.icon();
    let installed = gtk::gdk::Display::default()
        .is_some_and(|d| gtk::IconTheme::for_display(&d).has_icon(icon_name));
    if installed {
        return gtk::Image::from_icon_name(icon_name);
    }
    let svg = match brand {
        crate::branding::Brand::Cordial => CORDIAL_SVG,
        crate::branding::Brand::Frostbite => FROSTBITE_SVG,
    };
    match gtk::gdk::Texture::from_bytes(&gtk::glib::Bytes::from_static(svg)) {
        Ok(texture) => gtk::Image::from_paintable(Some(&texture)),
        Err(e) => {
            println!("  splash: no icon ({e})");
            gtk::Image::new()
        }
    }
}

/// A compact card: the icon beside the name, version and current step, and a
/// thin bar along the bottom.
fn build() -> Splash {
    let brand = crate::branding::current();
    let icon = icon();
    icon.set_pixel_size(44);
    icon.set_valign(gtk::Align::Center);

    let name = gtk::Label::new(Some(brand.name()));
    name.add_css_class("cordial-splash-name");
    let version = gtk::Label::new(Some(&crate::version::full()));
    version.add_css_class("cordial-splash-version");
    version.set_ellipsize(gtk::pango::EllipsizeMode::End);
    let heading = gtk::Box::new(gtk::Orientation::Horizontal, 8);
    heading.append(&name);
    heading.append(&version);

    let status = gtk::Label::new(Some("Starting"));
    status.add_css_class("cordial-splash-status");
    status.set_ellipsize(gtk::pango::EllipsizeMode::End);
    status.set_xalign(0.0);

    let text = gtk::Box::new(gtk::Orientation::Vertical, 2);
    text.set_valign(gtk::Align::Center);
    text.set_hexpand(true);
    text.append(&heading);
    text.append(&status);

    let row = gtk::Box::new(gtk::Orientation::Horizontal, 14);
    row.append(&icon);
    row.append(&text);

    let bar = gtk::ProgressBar::new();
    bar.add_css_class("cordial-splash-bar");
    bar.set_hexpand(true);

    let card = gtk::Box::new(gtk::Orientation::Vertical, 14);
    card.append(&row);
    card.append(&bar);
    card.add_css_class("cordial-splash-card");

    let window = adw::Window::builder()
        .title(brand.name())
        .default_width(340)
        .resizable(false)
        .decorated(false)
        .content(&card)
        .build();
    window.add_css_class("cordial-splash");

    let css = gtk::CssProvider::new();
    css.load_from_string(SHEET);
    gtk::style_context_add_provider_for_display(
        &WidgetExt::display(&window),
        &css,
        gtk::STYLE_PROVIDER_PRIORITY_APPLICATION,
    );
    Splash {
        window,
        bar,
        status,
    }
}

/// The splash's own sheet, built on libadwaita's semantic colour variables so
/// it follows the desktop's light and dark theme automatically.
const SHEET: &str =
    // The window itself is transparent and the card inside it is rounded: an
    // undecorated window loses libadwaita's own rounding, and a rounded window
    // background leaves square corners behind it.
    ".cordial-splash { background: none; } \
     .cordial-splash-card { \
         background-color: @window_bg_color; \
         color: @window_fg_color; \
         border-radius: 10px; \
         padding: 16px 18px 16px; \
         box-shadow: inset 0 0 0 1px alpha(@window_fg_color, 0.14); \
     } \
     .cordial-splash-name { font-size: 15px; font-weight: 600; } \
     .cordial-splash-version { font-size: 12px; opacity: 0.6; } \
     .cordial-splash-status { font-size: 13px; opacity: 0.75; } \
     .cordial-splash-bar trough, .cordial-splash-bar progress { \
         min-height: 3px; \
         border-radius: 2px; \
     } \
     .cordial-splash-bar trough { background-color: alpha(@window_fg_color, 0.15); } \
     .cordial-splash-bar progress { background-color: @accent_bg_color; }";

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_an_explicit_off_skips_the_splash() {
        for off in ["off", "0", "false", "no", " OFF "] {
            assert!(disabled_by(Some(off)), "{off:?} should turn it off");
        }
        for on in [None, Some(""), Some("on"), Some("1"), Some("of")] {
            assert!(!disabled_by(on), "{on:?} should leave it on");
        }
    }

    #[test]
    fn sheet_uses_system_palette_tokens() {
        assert!(SHEET.contains("@window_bg_color"));
        assert!(SHEET.contains("@accent_bg_color"));
    }
}
