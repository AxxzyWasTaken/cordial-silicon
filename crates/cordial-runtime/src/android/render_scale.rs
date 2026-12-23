//! Native Wayland render scaling (`CORDIAL_RENDER_SCALE` + MAKO auto-detection).
//!
//! On a HiDPI Wayland display (`scale=2`), Cordial normally renders at full
//! physical pixels (`cw * scale x ch * scale`) with `wl_surface.set_buffer_scale`.
//! When an external Vulkan spatial upscaler such as MAKO (`LS1` / `MAKO Scaler`)
//! is active at factor `f` (e.g. `1.3` / `1.5` / `2.0`), rendering at full
//! physical pixels causes the upscaler to supersample above native resolution
//! and overflow the subsurface's logical size.
//!
//! Setting a render scale `r < 1.0` (explicitly via `CORDIAL_RENDER_SCALE` or
//! automatically as `1.0 / f` from MAKO's configuration) tells the engine to
//! render at `round_even(cw * host_scale * r) x round_even(ch * host_scale * r)`
//! while `wp_viewport.set_destination(cw, ch)` keeps the Wayland subsurface
//! pinned to exact logical `(cw, ch)` with `buffer_scale = 1`. When `r == 1.0`,
//! nothing in the presentation path changes.

use std::path::{Path, PathBuf};

/// Minimum accepted render scale (inclusive).
pub const MIN_RENDER_SCALE: f32 = 0.25;
/// Maximum accepted render scale (inclusive; `1.0` means native, unscaled).
pub const MAX_RENDER_SCALE: f32 = 1.0;
/// Minimum MAKO `scaling_factor` considered active for auto-scaling.
pub const MIN_MAKO_SCALING_FACTOR: f32 = 1.05;
/// Maximum MAKO `scaling_factor` accepted for auto-scaling.
pub const MAX_MAKO_SCALING_FACTOR: f32 = 2.0;
/// MAKO's built-in default `scaling_factor` when `MAKO_SCALING_FACTOR` is omitted.
pub const DEFAULT_MAKO_SCALING_FACTOR: f32 = 1.5;

const IDENTITY_EPS: f32 = 1e-6;

/// Resolved render-scale decision for a Wayland canvas.
#[derive(Debug, Clone, PartialEq)]
pub struct RenderScaleConfig {
    /// Multiplier applied to the host's native pixel dimensions (`0.25..=1.0`).
    pub scale: f32,
    /// Human-readable provenance for startup logging (empty when `scale == 1.0`).
    pub source: String,
}

impl RenderScaleConfig {
    /// Native 1:1 rendering (no `wp_viewport`, standard `set_buffer_scale`).
    pub fn identity() -> Self {
        Self { scale: 1.0, source: String::new() }
    }

    /// True when the engine should render below native pixel resolution and rely
    /// on `wp_viewport.set_destination` to hold the subsurface's logical size.
    pub fn is_active(&self) -> bool {
        self.scale < MAX_RENDER_SCALE - IDENTITY_EPS
    }
}

/// Resolve the render scale from the current process environment and MAKO config.
/// Cached once per process so startup pre-seeding (`load.rs`) and Wayland canvas
/// creation (`wayland.rs`) always observe the exact same config and read
/// `conf.toml` at most once.
pub fn resolve() -> &'static RenderScaleConfig {
    static RESOLVED: std::sync::OnceLock<RenderScaleConfig> = std::sync::OnceLock::new();
    RESOLVED.get_or_init(|| {
        let exe = std::env::current_exe().ok();
        resolve_with(
            |key| std::env::var(key).ok(),
            exe.as_deref(),
            |path| std::fs::read_to_string(path).ok(),
        )
    })
}

/// Pure resolver parameterized over env lookup, executable path, and file reads
/// so every branch is deterministically unit-testable without mutating process env.
pub(crate) fn resolve_with<E, R>(
    env: E,
    exe_path: Option<&Path>,
    read_file: R,
) -> RenderScaleConfig
where
    E: Fn(&str) -> Option<String>,
    R: Fn(&Path) -> Option<String>,
{
    if let Some(raw) = env("CORDIAL_RENDER_SCALE") {
        let trimmed = raw.trim();
        if !trimmed.is_empty() && !trimmed.eq_ignore_ascii_case("auto") {
            if trimmed.eq_ignore_ascii_case("off") {
                return RenderScaleConfig::identity();
            }
            match trimmed.parse::<f32>() {
                Ok(v) if v.is_finite() && (v - MAX_RENDER_SCALE).abs() <= IDENTITY_EPS => {
                    return RenderScaleConfig::identity();
                }
                Ok(v) if v.is_finite() && (MIN_RENDER_SCALE..=MAX_RENDER_SCALE).contains(&v) => {
                    return RenderScaleConfig {
                        scale: v,
                        source: format!("CORDIAL_RENDER_SCALE={trimmed}"),
                    };
                }
                _ => {
                    eprintln!(
                        "[android] wayland: CORDIAL_RENDER_SCALE={trimmed} is not \"auto\", \"off\", \
                         or a scale in {MIN_RENDER_SCALE}..={MAX_RENDER_SCALE}; using 1.0"
                    );
                    return RenderScaleConfig::identity();
                }
            }
        }
    }

    resolve_mako(&env, exe_path, &read_file)
}

fn resolve_mako<E, R>(env: &E, exe_path: Option<&Path>, read_file: &R) -> RenderScaleConfig
where
    E: Fn(&str) -> Option<String>,
    R: Fn(&Path) -> Option<String>,
{
    if env("DISABLE_MAKO").as_deref() == Some("1")
        || env("DISABLE_MAKO_SPATIAL_SCALING").as_deref() == Some("1")
    {
        return RenderScaleConfig::identity();
    }

    // `MAKO_ENV` switches MAKO into environment-only configuration; any present
    // value enables that mode in MAKO, so we do not fall through to `conf.toml`.
    if env("MAKO_ENV").is_some() {
        let enabled = env("MAKO_SCALING_ENABLED").is_some_and(|v| v.trim() != "0");
        if !enabled {
            return RenderScaleConfig::identity();
        }
        if env("MAKO_SCALING_METHOD")
            .is_some_and(|m| m.trim().eq_ignore_ascii_case("native"))
        {
            return RenderScaleConfig::identity();
        }
        let factor = match env("MAKO_SCALING_FACTOR") {
            Some(raw) if !raw.trim().is_empty() => match raw.trim().parse::<f32>() {
                Ok(f) => f,
                Err(_) => return RenderScaleConfig::identity(),
            },
            _ => DEFAULT_MAKO_SCALING_FACTOR,
        };
        if factor.is_finite() && (MIN_MAKO_SCALING_FACTOR..=MAX_MAKO_SCALING_FACTOR).contains(&factor) {
            return RenderScaleConfig {
                scale: 1.0 / factor,
                source: format!("MAKO_ENV (scaling_factor={factor})"),
            };
        }
        return RenderScaleConfig::identity();
    }

    let Some(contents) = mako_config_candidates(env)
        .into_iter()
        .find_map(|path| read_file(&path))
    else {
        return RenderScaleConfig::identity();
    };

    let profiles = parse_mako_profiles(&contents);
    let profile_override = env("MAKO_PROFILE").filter(|v| !v.is_empty());
    let matched = if let Some(target) = profile_override.as_deref() {
        profiles.iter().find(|p| p.name.as_deref() == Some(target))
    } else {
        profiles.iter().find(|p| profile_matches_process(p, exe_path))
    };

    let Some(profile) = matched else {
        return RenderScaleConfig::identity();
    };
    if !profile.scaling_enabled {
        return RenderScaleConfig::identity();
    }
    if profile
        .scaling_method
        .as_deref()
        .is_some_and(|m| m.eq_ignore_ascii_case("native"))
    {
        return RenderScaleConfig::identity();
    }
    let factor = profile.scaling_factor;
    if factor.is_finite() && (MIN_MAKO_SCALING_FACTOR..=MAX_MAKO_SCALING_FACTOR).contains(&factor) {
        RenderScaleConfig {
            scale: 1.0 / factor,
            source: format!("mako-render/conf.toml (scaling_factor={factor})"),
        }
    } else {
        RenderScaleConfig::identity()
    }
}

fn mako_config_candidates<E: Fn(&str) -> Option<String>>(env: &E) -> Vec<PathBuf> {
    if let Some(p) = env("MAKO_CONFIG").filter(|v| !v.is_empty()) {
        return vec![PathBuf::from(p)];
    }
    let mut paths = Vec::with_capacity(3);
    let mut push_unique = |path: PathBuf| {
        if !paths.contains(&path) {
            paths.push(path);
        }
    };
    if let Some(xdg) = env("XDG_CONFIG_HOME").filter(|v| !v.is_empty()) {
        push_unique(PathBuf::from(xdg).join("mako-render").join("conf.toml"));
    }
    if let Some(home) = env("HOME").filter(|v| !v.is_empty()) {
        push_unique(
            PathBuf::from(home)
                .join(".config")
                .join("mako-render")
                .join("conf.toml"),
        );
    }
    push_unique(PathBuf::from("/etc/mako-render/conf.toml"));
    paths
}

#[derive(Debug, Clone)]
struct MakoProfile {
    name: Option<String>,
    active_in: Vec<String>,
    scaling_enabled: bool,
    scaling_method: Option<String>,
    scaling_factor: f32,
}

impl Default for MakoProfile {
    fn default() -> Self {
        Self {
            name: None,
            active_in: Vec::new(),
            scaling_enabled: false,
            scaling_method: None,
            scaling_factor: DEFAULT_MAKO_SCALING_FACTOR,
        }
    }
}

fn profile_matches_process(profile: &MakoProfile, exe_path: Option<&Path>) -> bool {
    let exe_str = exe_path.and_then(|p| p.to_str());
    let exe_basename = exe_path.and_then(|p| p.file_name()).and_then(|n| n.to_str());

    profile.active_in.iter().any(|entry| {
        if entry.is_empty() {
            return false;
        }
        if entry == "cordial-run" {
            return true;
        }
        if let Some(base) = exe_basename {
            if entry == base {
                return true;
            }
        }
        if let Some(full) = exe_str {
            if full == entry {
                return true;
            }
            if entry.contains('/') {
                if full.ends_with(entry) {
                    let prefix_len = full.len() - entry.len();
                    if prefix_len == 0 || full.as_bytes()[prefix_len - 1] == b'/' {
                        return true;
                    }
                }
            } else if full.ends_with(entry) {
                let prefix_len = full.len() - entry.len();
                if prefix_len > 0 && full.as_bytes()[prefix_len - 1] == b'/' {
                    return true;
                }
            }
        }
        false
    })
}

/// Strip a `# ...` TOML comment outside of single- and double-quoted strings.
fn strip_toml_comment(line: &str) -> &str {
    let bytes = line.as_bytes();
    let mut in_double = false;
    let mut in_single = false;
    let mut escaped = false;
    for (i, &b) in bytes.iter().enumerate() {
        if in_double {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_double = false;
            }
        } else if in_single {
            if b == b'\'' {
                in_single = false;
            }
        } else {
            match b {
                b'"' => in_double = true,
                b'\'' => in_single = true,
                b'#' => return &line[..i],
                _ => {}
            }
        }
    }
    line
}

/// Parse a single TOML basic (`"..."`) or literal (`'...'`) string value.
fn parse_toml_string(s: &str) -> Option<String> {
    let s = s.trim();
    if let Some(inner) = s.strip_prefix('\'').and_then(|v| v.strip_suffix('\'')) {
        return Some(inner.to_string());
    }
    let inner = s.strip_prefix('"').and_then(|v| v.strip_suffix('"'))?;
    let mut out = String::with_capacity(inner.len());
    let mut chars = inner.chars();
    while let Some(c) = chars.next() {
        if c == '\\' {
            match chars.next()? {
                '"' => out.push('"'),
                '\\' => out.push('\\'),
                'n' => out.push('\n'),
                'r' => out.push('\r'),
                't' => out.push('\t'),
                other => out.push(other),
            }
        } else {
            out.push(c);
        }
    }
    Some(out)
}

/// Extract all quoted strings from a TOML string array body (inside `[...]`).
fn parse_toml_string_array(raw: &str) -> Vec<String> {
    let mut out = Vec::new();
    let bytes = raw.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'"' => {
                let start = i;
                i += 1;
                let mut escaped = false;
                while i < bytes.len() {
                    if escaped {
                        escaped = false;
                    } else if bytes[i] == b'\\' {
                        escaped = true;
                    } else if bytes[i] == b'"' {
                        i += 1;
                        break;
                    }
                    i += 1;
                }
                if let Some(s) = parse_toml_string(&raw[start..i]) {
                    out.push(s);
                }
            }
            b'\'' => {
                let start = i;
                i += 1;
                while i < bytes.len() {
                    if bytes[i] == b'\'' {
                        i += 1;
                        break;
                    }
                    i += 1;
                }
                if let Some(s) = parse_toml_string(&raw[start..i]) {
                    out.push(s);
                }
            }
            _ => i += 1,
        }
    }
    out
}

/// True if `s` contains an unquoted `]` closing bracket.
fn has_unquoted_close_bracket(s: &str) -> bool {
    let bytes = s.as_bytes();
    let mut in_double = false;
    let mut in_single = false;
    let mut escaped = false;
    for &b in bytes {
        if in_double {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_double = false;
            }
        } else if in_single {
            if b == b'\'' {
                in_single = false;
            }
        } else {
            match b {
                b'"' => in_double = true,
                b'\'' => in_single = true,
                b']' => return true,
                _ => {}
            }
        }
    }
    false
}

/// Parse `[[profile]]` tables from a MAKO `conf.toml` document.
///
/// Sub-tables such as `[profile.handheld]` and `[profile.docked]` are ignored
/// so power-source overrides do not overwrite the base `[[profile]]` fields.
fn parse_mako_profiles(contents: &str) -> Vec<MakoProfile> {
    let mut profiles: Vec<MakoProfile> = Vec::new();
    let mut in_base_profile = false;
    let mut pending_active_in: Option<String> = None;

    for raw_line in contents.lines() {
        let line = strip_toml_comment(raw_line).trim();
        if line.is_empty() {
            continue;
        }

        if let Some(buf) = pending_active_in.as_mut() {
            buf.push(' ');
            buf.push_str(line);
            if has_unquoted_close_bracket(line) {
                if let Some(profile) = profiles.last_mut() {
                    profile.active_in = parse_toml_string_array(buf);
                }
                pending_active_in = None;
            }
            continue;
        }

        if line.starts_with("[[") && line.ends_with("]]") {
            let header = line[2..line.len() - 2].trim();
            if header == "profile" {
                profiles.push(MakoProfile::default());
                in_base_profile = true;
            } else {
                in_base_profile = false;
            }
            continue;
        }

        if line.starts_with('[') && line.ends_with(']') {
            // `[global]`, `[profile.handheld]`, `[profile.docked]`, etc.
            in_base_profile = false;
            continue;
        }

        if !in_base_profile {
            continue;
        }

        let Some((key, val)) = line.split_once('=') else {
            continue;
        };
        let key = key.trim();
        let val = val.trim();
        let Some(profile) = profiles.last_mut() else {
            continue;
        };

        match key {
            "name" => {
                if let Some(s) = parse_toml_string(val) {
                    profile.name = Some(s);
                }
            }
            "active_in" => {
                if val.starts_with('[') {
                    if has_unquoted_close_bracket(val) {
                        profile.active_in = parse_toml_string_array(val);
                    } else {
                        pending_active_in = Some(val.to_string());
                    }
                } else if let Some(s) = parse_toml_string(val) {
                    profile.active_in = vec![s];
                }
            }
            "scaling_enabled" => {
                if val == "true" {
                    profile.scaling_enabled = true;
                } else if val == "false" {
                    profile.scaling_enabled = false;
                }
            }
            "scaling_method" => {
                if let Some(s) = parse_toml_string(val) {
                    profile.scaling_method = Some(s);
                }
            }
            "scaling_factor" => {
                if let Ok(f) = val.parse::<f32>() {
                    profile.scaling_factor = f;
                }
            }
            _ => {}
        }
    }

    profiles
}

/// Round a positive pixel dimension to the nearest even integer, at least 2.
pub fn round_even(v: f32) -> i32 {
    if !v.is_finite() || v <= 2.0 {
        return 2;
    }
    (((v / 2.0).round() as i32) * 2).max(2)
}

/// Compute engine render buffer dimensions `(width, height)` for a logical
/// surface of `logical_w x logical_h`, host output scale `host_scale`, and
/// `render_scale`.
///
/// When `render_scale == 1.0`, returns `(logical_w * host_scale, logical_h * host_scale)`
/// identically to the unscaled path without rounding odd logical heights.
pub fn scaled_extent(logical_w: i32, logical_h: i32, host_scale: i32, render_scale: f32) -> (i32, i32) {
    let host_scale = host_scale.max(1);
    if render_scale >= MAX_RENDER_SCALE - IDENTITY_EPS {
        return (logical_w * host_scale, logical_h * host_scale);
    }
    let eff = effective_scale(host_scale, render_scale);
    (
        round_even(logical_w as f32 * eff),
        round_even(logical_h as f32 * eff),
    )
}

/// Effective engine pixels per logical surface pixel (`host_scale * render_scale`).
pub fn effective_scale(host_scale: i32, render_scale: f32) -> f32 {
    host_scale.max(1) as f32 * render_scale
}

/// Per-axis conversion factors from Wayland logical surface coordinates to the
/// engine's input space (`engine_pixels / reported_density`).
///
/// Using the actual `(buffer_w / logical_w, buffer_h / logical_h)` ratios keeps
/// pointer hits, hover, touch, and text-box overlays exact across the entire
/// canvas even when `round_even` rounds a dimension by +/-1 pixel.
pub fn input_scales(
    logical_w: i32,
    logical_h: i32,
    buffer_w: i32,
    buffer_h: i32,
    reported_density: f32,
) -> (f32, f32) {
    if reported_density <= 0.0 || !reported_density.is_finite() {
        return (1.0, 1.0);
    }
    let sx = if logical_w > 0 && buffer_w > 0 {
        (buffer_w as f32 / logical_w as f32) / reported_density
    } else {
        1.0
    };
    let sy = if logical_h > 0 && buffer_h > 0 {
        (buffer_h as f32 / logical_h as f32) / reported_density
    } else {
        1.0
    };
    (sx, sy)
}

/// Convert logical Wayland surface coordinates into the engine's input space.
pub fn surface_to_engine(x: f32, y: f32, scales: (f32, f32)) -> (f32, f32) {
    (x * scales.0, y * scales.1)
}

/// Convert engine input coordinates back into logical Wayland surface coordinates.
pub fn engine_to_surface(x: f32, y: f32, scales: (f32, f32)) -> (f32, f32) {
    (x / scales.0, y / scales.1)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn resolve_test(
        vars: &[(&str, &str)],
        exe: Option<&str>,
        files: &[(&str, &str)],
    ) -> RenderScaleConfig {
        let env_map: HashMap<&str, &str> = vars.iter().copied().collect();
        let file_map: HashMap<&str, &str> = files.iter().copied().collect();
        resolve_with(
            |k| env_map.get(k).map(|v| (*v).to_string()),
            exe.map(Path::new),
            |p| p.to_str().and_then(|s| file_map.get(s)).map(|v| (*v).to_string()),
        )
    }

    #[test]
    fn explicit_env_float_overrides_and_disables() {
        let c = resolve_test(&[("CORDIAL_RENDER_SCALE", "0.5")], None, &[]);
        assert!(c.is_active());
        assert!((c.scale - 0.5).abs() < 1e-6);
        assert_eq!(c.source, "CORDIAL_RENDER_SCALE=0.5");

        let c = resolve_test(&[("CORDIAL_RENDER_SCALE", "0.67")], None, &[]);
        assert!(c.is_active());
        assert!((c.scale - 0.67).abs() < 1e-6);

        let c = resolve_test(&[("CORDIAL_RENDER_SCALE", "0.77")], None, &[]);
        assert!(c.is_active());
        assert!((c.scale - 0.77).abs() < 1e-6);

        let c = resolve_test(&[("CORDIAL_RENDER_SCALE", "0.25")], None, &[]);
        assert!(c.is_active());
        assert!((c.scale - 0.25).abs() < 1e-6);

        // "off", "1", "1.0" disable auto-scaling even if MAKO config is active.
        let mako_toml = r#"
[[profile]]
name = "Roblox"
active_in = ["cordial-run"]
scaling_enabled = true
scaling_factor = 1.5
"#;
        for val in ["off", "OFF", "1", "1.0", "1.00"] {
            let c = resolve_test(
                &[("CORDIAL_RENDER_SCALE", val), ("MAKO_CONFIG", "/tmp/conf.toml")],
                Some("/usr/bin/cordial-run"),
                &[("/tmp/conf.toml", mako_toml)],
            );
            assert!(!c.is_active(), "expected {val:?} to disable render scaling");
            assert_eq!(c.scale, 1.0);
        }
    }

    #[test]
    fn invalid_and_out_of_range_env_values_rejected_to_identity() {
        let mako_toml = r#"
[[profile]]
name = "Roblox"
active_in = ["cordial-run"]
scaling_enabled = true
scaling_factor = 1.5
"#;
        for bad in ["0.24", "0.0", "-0.5", "1.01", "2.0", "NaN", "inf", "banana"] {
            let c = resolve_test(
                &[("CORDIAL_RENDER_SCALE", bad), ("MAKO_CONFIG", "/tmp/conf.toml")],
                Some("/usr/bin/cordial-run"),
                &[("/tmp/conf.toml", mako_toml)],
            );
            assert!(!c.is_active(), "bad value {bad:?} must not activate scaling");
            assert_eq!(c.scale, 1.0);
        }
    }

    #[test]
    fn auto_detects_mako_conf_toml_for_cordial_run() {
        let toml = r#"
version = 2

[global]
allow_fp16 = true

[[profile]]
name = "Other Game"
active_in = ["OtherGame.exe"]
scaling_enabled = true
scaling_factor = 2.0

[[profile]]
name = "Roblox"
active_in = [
    # match the native runtime binary
    "cordial-run",
]
scaling_enabled = true
scaling_method = "ls1"
scaling_factor = 1.3 # 1.3x LS1

[profile.handheld]
scaling_enabled = false
scaling_factor = 2.0
"#;
        let c = resolve_test(
            &[("XDG_CONFIG_HOME", "/home/u/.config")],
            Some("/app/bin/cordial-run"),
            &[("/home/u/.config/mako-render/conf.toml", toml)],
        );
        assert!(c.is_active());
        assert!((c.scale - (1.0 / 1.3)).abs() < 1e-6);
        assert!(c.source.contains("mako-render/conf.toml"));
        assert!(c.source.contains("1.3"));

        // Explicit CORDIAL_RENDER_SCALE=auto also triggers MAKO detection.
        let c_auto = resolve_test(
            &[
                ("CORDIAL_RENDER_SCALE", "auto"),
                ("HOME", "/home/u"),
            ],
            Some("/app/bin/cordial-run"),
            &[("/home/u/.config/mako-render/conf.toml", toml)],
        );
        assert!((c_auto.scale - (1.0 / 1.3)).abs() < 1e-6);

        // Flatpak sets XDG_CONFIG_HOME to ~/.var/app/<id>/config while
        // --filesystem=xdg-config/mako-render:ro exposes ~/.config/mako-render.
        let c_flatpak = resolve_test(
            &[
                (
                    "XDG_CONFIG_HOME",
                    "/home/u/.var/app/io.github.AxxzyWasTaken.CordialSilicon/config",
                ),
                ("HOME", "/home/u"),
            ],
            Some("/app/bin/cordial-run"),
            &[("/home/u/.config/mako-render/conf.toml", toml)],
        );
        assert!(c_flatpak.is_active());
        assert!((c_flatpak.scale - (1.0 / 1.3)).abs() < 1e-6);

        // Explicit MAKO_CONFIG must not fall back to HOME/.config if missing.
        let c_explicit_missing = resolve_test(
            &[
                ("MAKO_CONFIG", "/does/not/exist.toml"),
                ("HOME", "/home/u"),
            ],
            Some("/app/bin/cordial-run"),
            &[("/home/u/.config/mako-render/conf.toml", toml)],
        );
        assert!(!c_explicit_missing.is_active());
    }

    #[test]
    fn mako_conf_respects_scaling_disabled_native_method_and_non_matching_profile() {
        let disabled = r#"
[[profile]]
name = "Roblox"
active_in = ["cordial-run"]
scaling_enabled = false
scaling_factor = 1.5
"#;
        let c = resolve_test(
            &[("MAKO_CONFIG", "/c.toml")],
            Some("/usr/bin/cordial-run"),
            &[("/c.toml", disabled)],
        );
        assert!(!c.is_active());

        let native_method = r#"
[[profile]]
name = "Roblox"
active_in = ["cordial-run"]
scaling_enabled = true
scaling_method = "native"
scaling_factor = 1.5
"#;
        let c = resolve_test(
            &[("MAKO_CONFIG", "/c.toml")],
            Some("/usr/bin/cordial-run"),
            &[("/c.toml", native_method)],
        );
        assert!(!c.is_active());

        let other_game = r#"
[[profile]]
name = "CS2"
active_in = ["cs2"]
scaling_enabled = true
scaling_factor = 1.5
"#;
        let c = resolve_test(
            &[("MAKO_CONFIG", "/c.toml")],
            Some("/usr/bin/cordial-run"),
            &[("/c.toml", other_game)],
        );
        assert!(!c.is_active());

        // Factor below 1.05 or above 2.0 is ignored.
        let factor_too_low = r#"
[[profile]]
name = "Roblox"
active_in = "cordial-run"
scaling_enabled = true
scaling_factor = 1.0
"#;
        let c = resolve_test(
            &[("MAKO_CONFIG", "/c.toml")],
            Some("/usr/bin/cordial-run"),
            &[("/c.toml", factor_too_low)],
        );
        assert!(!c.is_active());
    }

    #[test]
    fn disable_mako_skips_auto_detection() {
        let toml = r#"
[[profile]]
name = "Roblox"
active_in = ["cordial-run"]
scaling_enabled = true
scaling_factor = 1.5
"#;
        let c = resolve_test(
            &[("DISABLE_MAKO", "1"), ("MAKO_CONFIG", "/c.toml")],
            Some("/usr/bin/cordial-run"),
            &[("/c.toml", toml)],
        );
        assert!(!c.is_active());

        let c = resolve_test(
            &[
                ("DISABLE_MAKO", "1"),
                ("MAKO_ENV", "1"),
                ("MAKO_SCALING_ENABLED", "1"),
                ("MAKO_SCALING_FACTOR", "1.5"),
            ],
            Some("/usr/bin/cordial-run"),
            &[],
        );
        assert!(!c.is_active());

        let c = resolve_test(
            &[("DISABLE_MAKO_SPATIAL_SCALING", "1"), ("MAKO_CONFIG", "/c.toml")],
            Some("/usr/bin/cordial-run"),
            &[("/c.toml", toml)],
        );
        assert!(!c.is_active());
    }

    #[test]
    fn mako_env_honored_and_takes_precedence_over_conf_toml() {
        let toml = r#"
[[profile]]
name = "Roblox"
active_in = ["cordial-run"]
scaling_enabled = true
scaling_factor = 2.0
"#;
        // MAKO_ENV=1 + scaling enabled + factor 1.5 -> 1/1.5
        let c = resolve_test(
            &[
                ("MAKO_ENV", "1"),
                ("MAKO_SCALING_ENABLED", "1"),
                ("MAKO_SCALING_FACTOR", "1.5"),
                ("MAKO_CONFIG", "/c.toml"),
            ],
            Some("/usr/bin/cordial-run"),
            &[("/c.toml", toml)],
        );
        assert!(c.is_active());
        assert!((c.scale - (1.0 / 1.5)).abs() < 1e-6);
        assert!(c.source.contains("MAKO_ENV"));

        // MAKO_ENV=1 without MAKO_SCALING_ENABLED=1 stays 1.0 (does not fall back to conf.toml)
        let c = resolve_test(
            &[("MAKO_ENV", "1"), ("MAKO_CONFIG", "/c.toml")],
            Some("/usr/bin/cordial-run"),
            &[("/c.toml", toml)],
        );
        assert!(!c.is_active());
    }

    #[test]
    fn custom_exe_basename_and_mako_profile_override_match() {
        let toml = r#"
[[profile]]
name = "CustomProfile"
active_in = ['my-cordial-bin']
scaling_enabled = true
scaling_factor = 1.5
"#;
        let c = resolve_test(
            &[("MAKO_CONFIG", "/c.toml")],
            Some("/opt/cordial/my-cordial-bin"),
            &[("/c.toml", toml)],
        );
        assert!(c.is_active());
        assert!((c.scale - (1.0 / 1.5)).abs() < 1e-6);

        let c_override = resolve_test(
            &[("MAKO_CONFIG", "/c.toml"), ("MAKO_PROFILE", "CustomProfile")],
            Some("/usr/bin/unrelated-name"),
            &[("/c.toml", toml)],
        );
        assert!(c_override.is_active());
        assert!((c_override.scale - (1.0 / 1.5)).abs() < 1e-6);
    }

    #[test]
    fn even_rounded_extents_and_pointer_mapping_across_scales() {
        // M4 Max Retina fullscreen: logical 1728x1117 at host_scale=2 (native 3456x2234).
        let (lw, lh, host_scale) = (1728, 1117, 2);

        // 1.0: exact identity, no rounding of odd dimensions.
        assert_eq!(scaled_extent(lw, lh, host_scale, 1.0), (3456, 2234));
        assert_eq!(scaled_extent(lw, lh, 1, 1.0), (1728, 1117));

        // 0.77 (~1.3x), 0.67 (~1.5x), 0.50 (2.0x): even dimensions >= 2.
        let cases: &[(f32, (i32, i32))] = &[
            (1.0, (3456, 2234)),
            (1.0 / 1.3, (2658, 1718)),
            (0.77, (2662, 1720)),
            (1.0 / 1.5, (2304, 1490)),
            (0.67, (2316, 1496)),
            (0.50, (1728, 1118)),
        ];
        for &(r, expected_buf) in cases {
            let (bw, bh) = scaled_extent(lw, lh, host_scale, r);
            assert_eq!((bw, bh), expected_buf, "unexpected extent for render_scale={r}");
            assert_eq!(bw % 2, 0);
            assert_eq!(bh % 2, 0);

            let eff = effective_scale(host_scale, r);

            // Default density == effective_scale: full canvas maps [0..lw] -> [0..bw/eff]
            let scales = input_scales(lw, lh, bw, bh, eff);
            let (ex, ey) = surface_to_engine(lw as f32, lh as f32, scales);
            assert!((ex - (bw as f32 / eff)).abs() < 1e-3, "r={r}: ex={ex}");
            assert!((ey - (bh as f32 / eff)).abs() < 1e-3, "r={r}: ey={ey}");

            // Center and arbitrary point round-trip cleanly.
            let (cx, cy) = surface_to_engine(864.0, 558.5, scales);
            let (rx, ry) = engine_to_surface(cx, cy, scales);
            assert!((rx - 864.0).abs() < 1e-3);
            assert!((ry - 558.5).abs() < 1e-3);

            // Overridden CORDIAL_DENSITY=1.0: pointer at bottom-right maps to exact engine pixels (bw, bh).
            let scales_d1 = input_scales(lw, lh, bw, bh, 1.0);
            let (px, py) = surface_to_engine(lw as f32, lh as f32, scales_d1);
            assert!((px - bw as f32).abs() < 1e-3, "r={r}: px={px} vs bw={bw}");
            assert!((py - bh as f32).abs() < 1e-3, "r={r}: py={py} vs bh={bh}");
        }

        // Tiny surface never drops below 2x2.
        assert_eq!(scaled_extent(1, 1, 1, 0.25), (2, 2));
    }
}
