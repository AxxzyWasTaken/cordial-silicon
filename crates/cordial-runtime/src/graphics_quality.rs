//! The Settings → Graphics quality row, as a FastFlag layer.
//!
//! Ported from the Stacked fork, where it began as `CORDIAL_QUALITY` for a
//! launcher starting several clients at different qualities. Here it is also a
//! Settings row, live and saved in `shell.json` the way the frame rate limit is:
//! the shell passes `CORDIAL_QUALITY` at launch and `graphics_quality` over
//! `settings.set` afterwards. The layer sits above plugins and below the user's
//! own `flags.json` (see `flags::collect`), so a flag the user set by hand still
//! wins.
//!
//! **What has been measured, and where.** In the Stacked fork, on the
//! signed-out landing page with `FLogFRM=7`: without
//! `DFIntDebugFRMQualityLevelOverride` the engine's FRM controller logs
//! `FastBackoff, reducing quality` and steps 21 to 19 within seconds while
//! chasing a 165 Hz frame-rate target, and with it set the controller logs no
//! step at all (three runs with it, two controls). Here, on an M4 Max, the
//! override at 21 in a profile's `flags.json` was delivered to a running client
//! by `flag_reapply` and the game then held 120 fps; that shows delivery, not a
//! picture. **Whether any level changes what a 3D game looks like is
//! `INFERRED`**, as is everything about the MSAA and texture overrides. Every
//! name below is in `libroblox.so`; a name the engine does not know is accepted
//! and ignored, which is how `RenderShadowIntensity`, `DisablePostFx` and
//! `RenderGrassDetailStrands` sat in Stacked's first version of this table
//! doing nothing.
//!
//! **Max also turns dynamic resolution off, and that half is `INFERRED`.** The
//! symptom Stacked chased was a 3D scene drawn soft at a native 1920x1080
//! swapchain. The engine's `DRS init:` log line reads `canUseHighDPIFullFB=true`
//! only when automatic DRS is rolled out to the client, and Roblox rolls it out
//! per account through an experiment assignment (`IxpSettings.json`). That
//! assignment beats the settings document: `DFIntAutomaticDRSHundredthPercent`
//! = 10000 turned the line on for a client with no assignment, and = 0 did not
//! turn it off for one that had it, five runs of five. So Max sets the switches
//! downstream of it as well, and none of those shows in any log line a
//! signed-out client produces.
//!
//! **None of these names is in Roblox's own settings document** (the inventory
//! in `docs/traces/client-settings-flag-names.txt`), so the engine's
//! two-minute refresh does not revert them and does not reset them either. The
//! first half means a pinned level holds; the second is why [`change_note`]
//! exists.

use std::collections::BTreeMap;

use crate::flags::{Layer, Source};

/// The environment variable the shell (or another launcher) sets: `low`,
/// `medium`, `high` or `max`. Absent, or `high`, sets nothing.
pub const QUALITY_ENV: &str = "CORDIAL_QUALITY";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Quality {
    /// The cheapest frame the engine will draw: lowest render quality, no
    /// anti-aliasing, smallest textures, no grass.
    Low,
    /// A middle render quality with no anti-aliasing and reduced textures.
    Medium,
    /// The engine's own choice. Sets nothing.
    #[default]
    High,
    /// The top render quality, 4x anti-aliasing, full textures and no
    /// dynamic resolution scaling.
    Max,
}

impl Quality {
    pub fn parse(text: &str) -> Option<Quality> {
        match text.trim().to_ascii_lowercase().as_str() {
            "low" => Some(Quality::Low),
            "medium" => Some(Quality::Medium),
            "" | "high" => Some(Quality::High),
            "max" => Some(Quality::Max),
            _ => None,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Quality::Low => "low",
            Quality::Medium => "medium",
            Quality::High => "high",
            Quality::Max => "max",
        }
    }
}

/// The flags a quality asks for. Pure, so the table can be tested.
pub fn quality_flags(quality: Quality) -> Vec<(&'static str, &'static str)> {
    match quality {
        Quality::Low => vec![
            ("DFIntDebugFRMQualityLevelOverride", "1"),
            ("FIntDebugForceMSAASamples", "0"),
            ("DFFlagTextureQualityOverrideEnabled", "True"),
            ("DFIntTextureQualityOverride", "0"),
            ("FIntFRMMinGrassDistance", "0"),
            ("FIntFRMMaxGrassDistance", "0"),
        ],
        Quality::Medium => vec![
            ("DFIntDebugFRMQualityLevelOverride", "8"),
            ("FIntDebugForceMSAASamples", "0"),
            ("DFFlagTextureQualityOverrideEnabled", "True"),
            ("DFIntTextureQualityOverride", "1"),
        ],
        Quality::High => Vec::new(),
        Quality::Max => vec![
            ("DFIntDebugFRMQualityLevelOverride", "21"),
            ("FIntDebugForceMSAASamples", "4"),
            ("DFFlagTextureQualityOverrideEnabled", "True"),
            ("DFIntTextureQualityOverride", "3"),
            // The rollout itself, for a client Roblox has not enrolled by
            // experiment, so a later server-side rollout cannot start scaling a
            // client the user asked to draw at its best. `DFInt` is measured (in
            // Stacked): the server document's `FIntAutomaticDRSHundredthPercent`
            // is a dead name on this build and moved nothing, the `DFInt`
            // spelling did.
            ("DFIntAutomaticDRSHundredthPercent", "0"),
            // `INFERRED`, all three. `DFFlag` for `AutomaticDRS` is read off the
            // `DFFlagAutomaticDRS_IXP` key Roblox's own document carries;
            // `DebugDisableDRS` is in the binary under a prefix nothing here has
            // shown, so both spellings go in and the wrong one is ignored.
            ("DFFlagAutomaticDRS", "False"),
            ("FFlagDebugDisableDRS", "True"),
            ("DFFlagDebugDisableDRS", "True"),
        ],
    }
}

/// What the shell's `settings.set` last asked for, if it has asked (ADR-044).
/// Beats the environment, which is only what the client was launched with.
static LIVE_QUALITY: std::sync::Mutex<Option<Quality>> = std::sync::Mutex::new(None);

/// Records a live choice and returns whether it differs from the one in force
/// before it, which is the caller's cue to re-apply. `None` clears it, which
/// the tests use and nothing else does.
pub fn set_live_quality(choice: Option<Quality>) -> bool {
    let before = quality();
    *LIVE_QUALITY.lock().unwrap_or_else(|e| e.into_inner()) = choice;
    quality() != before
}

/// Which quality is in force: a live change first, then [`QUALITY_ENV`]. An
/// unparseable value is said and treated as `high`, like an unknown
/// performance mode, rather than ignored in silence.
pub fn quality() -> Quality {
    if let Some(q) = *LIVE_QUALITY.lock().unwrap_or_else(|e| e.into_inner()) {
        return q;
    }
    let Ok(text) = std::env::var(QUALITY_ENV) else {
        return Quality::High;
    };
    Quality::parse(&text).unwrap_or_else(|| {
        println!(
            "  flags: {QUALITY_ENV}={text:?} is not a graphics quality; leaving the engine's \
             own. Known: low, medium, high, max"
        );
        Quality::High
    })
}

/// The layer [`quality`] contributes, empty on `high`.
pub fn layer() -> Layer {
    let q = quality();
    let values: BTreeMap<String, String> =
        quality_flags(q).into_iter().map(|(k, v)| (k.to_owned(), v.to_owned())).collect();
    if !values.is_empty() {
        println!("  flags: graphics quality {} sets {} flag(s)", q.label(), values.len());
    }
    Layer { source: Source::GraphicsQuality, values }
}

/// What a live change from `before` to `after` cannot do at once, for the
/// `settings.set` reply, or `None` when the whole change applies now.
///
/// Two flags in a change can miss the running game. An `FFlag`/`FInt` is read
/// once at engine startup (`fastflags.md`, "When a change takes effect"), so
/// MSAA, grass distance and `FFlagDebugDisableDRS` follow at the next launch.
/// And a `DF*` flag the new level stops setting is not reset: the engine keeps
/// a flag the document stops carrying (ADR-051, measured for the frame rate),
/// and Roblox's refresh only restores keys its own document has, which none of
/// these is. So going back to High from a pinned level leaves the engine at the
/// last pinned values until the client restarts, not until its next refresh as
/// the frame rate limit does. `INFERRED` from those two facts; the restart
/// itself has not been watched.
pub fn change_note(before: Quality, after: Quality) -> Option<String> {
    let old: BTreeMap<_, _> = quality_flags(before).into_iter().collect();
    let new: BTreeMap<_, _> = quality_flags(after).into_iter().collect();
    let startup = |k: &str| k.starts_with("FFlag") || k.starts_with("FInt");
    let mut later: Vec<&str> = old
        .keys()
        .chain(new.keys())
        .copied()
        .filter(|k| old.get(k) != new.get(k))
        .filter(|k| startup(k) || !new.contains_key(k))
        .collect();
    later.sort_unstable();
    later.dedup();
    (!later.is_empty()).then(|| {
        format!(
            "not in force until the client restarts: {}. Startup flags are read once, and the \
             engine does not unset a flag Roblox's settings never carry",
            later.join(", ")
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const ALL: [Quality; 4] = [Quality::Low, Quality::Medium, Quality::High, Quality::Max];

    #[test]
    fn high_and_absent_leave_the_engine_alone() {
        assert!(quality_flags(Quality::High).is_empty());
        assert_eq!(Quality::parse(""), Some(Quality::High));
        assert_eq!(Quality::default(), Quality::High);
    }

    #[test]
    fn every_level_parses_by_its_own_name_and_nothing_else_does() {
        for q in ALL {
            assert_eq!(Quality::parse(&q.label().to_uppercase()), Some(q));
        }
        assert_eq!(Quality::parse("ultra"), None);
    }

    /// The words `cordial_protocol::GraphicsQuality::as_env` produces, which
    /// the shell sends at launch and live. That crate is a dependency here, so
    /// unlike the frame rate this half can check the other side directly.
    #[test]
    fn the_shells_words_are_the_runtimes_words() {
        for choice in cordial_protocol::GraphicsQuality::ALL {
            let q = Quality::parse(choice.as_str()).expect("every row parses");
            assert_eq!(q.label(), choice.as_str());
        }
    }

    #[test]
    fn the_levels_order_the_render_quality() {
        let level = |q| {
            quality_flags(q)
                .into_iter()
                .find(|(k, _)| *k == "DFIntDebugFRMQualityLevelOverride")
                .map(|(_, v)| v.parse::<u32>().unwrap())
        };
        assert!(level(Quality::Low) < level(Quality::Medium));
        assert!(level(Quality::Medium) < level(Quality::Max));
        assert_eq!(level(Quality::High), None, "high pins nothing");
    }

    #[test]
    fn only_max_turns_dynamic_resolution_off() {
        let has = |q, key: &str, value: &str| quality_flags(q).into_iter().any(|(k, v)| k == key && v == value);
        assert!(has(Quality::Max, "DFFlagDebugDisableDRS", "True"));
        assert!(has(Quality::Max, "DFIntAutomaticDRSHundredthPercent", "0"));
        for q in [Quality::Low, Quality::Medium] {
            assert!(!quality_flags(q).into_iter().any(|(k, _)| k.contains("DRS")));
        }
    }

    /// Names checked against `libroblox.so` 2.742 (in Stacked) and absent from
    /// it. The engine accepts and ignores an unknown name, so nothing else would
    /// ever say one of these had crept back in.
    #[test]
    fn no_level_carries_a_name_the_engine_does_not_have() {
        let dead = [
            "FIntRenderShadowIntensity",
            "FFlagDisablePostFx",
            "FIntRenderGrassDetailStrands",
            "FIntAutomaticDRSHundredthPercent",
        ];
        for q in ALL {
            for (k, _) in quality_flags(q) {
                assert!(!dead.contains(&k), "{k} is not in the engine");
            }
        }
    }

    #[test]
    fn no_level_sets_a_flag_twice() {
        for q in ALL {
            let flags = quality_flags(q);
            let keys: std::collections::BTreeSet<_> = flags.iter().map(|(k, _)| *k).collect();
            assert_eq!(keys.len(), flags.len(), "{q:?}");
        }
    }

    #[test]
    fn every_value_has_the_shape_its_prefix_wants() {
        for q in ALL {
            for (k, v) in quality_flags(q) {
                if k.starts_with("FFlag") || k.starts_with("DFFlag") {
                    assert!(v == "True" || v == "False", "{k}={v}");
                } else {
                    assert!(v.parse::<i64>().is_ok(), "{k}={v}");
                }
            }
        }
    }

    #[test]
    fn the_note_names_what_waits_for_a_restart_and_only_that() {
        // No change, no caveat.
        assert_eq!(change_note(Quality::Low, Quality::Low), None);
        // Medium to Max: MSAA 0 to 4 and the DRS startup flag wait; the DF
        // render level and textures do not.
        let note = change_note(Quality::Medium, Quality::Max).expect("MSAA changes");
        assert!(note.contains("restarts: FFlagDebugDisableDRS, FIntDebugForceMSAASamples."), "{note}");
        assert!(!note.contains("DFIntDebugFRMQualityLevelOverride"), "{note}");
        // Back to High: every flag is dropped, and none is reset in-session.
        let note = change_note(Quality::Max, Quality::High).expect("pinned values stay");
        assert!(note.contains("DFIntDebugFRMQualityLevelOverride"), "{note}");
        assert!(note.contains("DFFlagAutomaticDRS"), "{note}");
        // From High nothing is dropped; only the startup flags wait.
        let note = change_note(Quality::High, Quality::Medium).expect("MSAA is a startup flag");
        assert!(note.contains("restarts: FIntDebugForceMSAASamples."), "{note}");
    }

    #[test]
    fn a_live_choice_beats_the_environment_and_reports_whether_it_changed_anything() {
        let _g = crate::flags::tests::ENV.lock().unwrap_or_else(|e| e.into_inner());
        unsafe { std::env::set_var(QUALITY_ENV, "medium") };
        assert!(!set_live_quality(None), "clearing nothing changes nothing");
        assert_eq!(quality(), Quality::Medium);
        assert!(set_live_quality(Some(Quality::Max)), "medium to max is a change");
        assert_eq!(layer().values["DFIntDebugFRMQualityLevelOverride"], "21");
        assert!(!set_live_quality(Some(Quality::Max)), "the same choice again is not");
        assert!(set_live_quality(Some(Quality::High)));
        assert!(layer().values.is_empty(), "high beats the environment's medium and sets nothing");
        set_live_quality(None);
        unsafe { std::env::set_var(QUALITY_ENV, "ultra") };
        assert_eq!(quality(), Quality::High, "an unknown word is the engine's own choice");
        unsafe { std::env::remove_var(QUALITY_ENV) };
    }
}
