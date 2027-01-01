<p align="center">
  <img src="packaging/banner.svg" alt="" width="200">
</p>

# Cordial Silicon

A fork of [Cordial](https://github.com/luohoa97/cordial) by luohoa97, tuned for
Apple Silicon Macs running Linux (Asahi-style setups). Everything below the
"Cordial Silicon" section is upstream's README and still applies.
GPL-3.0-or-later, like upstream.

## What Cordial Silicon changes

- **Its own app ID**, `io.github.AxxzyWasTaken.CordialSilicon`, so it installs
  beside upstream Cordial instead of replacing it.
- **HiDPI on Wayland.** The game renders at the output's scale (every pixel of
  a Retina panel) instead of being stretched from half size, with the
  interface kept at its normal size. `CORDIAL_BUFFER_SCALE=1` turns it off.
- **Hyprland 0.57+ native pointer lock.** Constrains the canvas subsurface on
  Hyprland (instead of the old Hyprland <= 0.56 toplevel workaround) so
  shift-lock and right-click camera drags stay locked and never slam into
  screen edges. `CORDIAL_POINTER_LOCK_SURFACE=toplevel` restores the old
  behaviour on Hyprland <= 0.56.
- **vkBasalt and MangoHud built in.** Flathub only ships those Vulkan layers
  for x86_64, so on an Apple Silicon Mac Cordial's vkBasalt and MangoHUD
  switches had nothing to load. Both are built into the Flatpak here.
- **Defaults picked for a MacBook:**
  - Graphics: Vulkan.
  - Frame pacing: FIFO with a new **117 fps** frame rate limit, the default.
    Just under a 120 Hz ProMotion panel's top, variable refresh shows every
    frame for the same time instead of FIFO juddering at the ceiling.
  - 4x MSAA forced on (`FIntDebugForceMSAASamples=4`). Apple GPUs resolve MSAA
    in tile memory, so it costs little.
  - vkBasalt on, sharpening only (CAS 0.4). SMAA on top of MSAA would blur the
    picture again.
  - Close on leave and carrying the launch ticket on.

Issues with these changes belong here, not upstream. Anything that also
happens in upstream Cordial belongs [upstream](https://github.com/luohoa97/cordial/issues).

---

<h1 align="center">Cordial</h1>

<p align="center">An open-source Roblox launcher for Linux.</p>

<p align="center">
  <a href="#install"><b>Install</b></a> ·
  <a href="https://cordial.mintlify.app"><b>Documentation</b></a> ·
  <a href="https://discord.gg/qJzU3Xfr9b"><b>Discord</b></a> ·
  <a href="https://github.com/luohoa97/cordial/releases"><b>Releases</b></a>
</p>

<p align="center">
  <img src="docs/media/launcher.avif" width="800"
       alt="The Cordial launcher, with Play, Join and a row of recently played games">
</p>

Pick what Play starts in **Settings → Version → Game runtime**:

- **Cordial (android)**, the default, runs Roblox's official Android build
  natively on x86-64 and ARM64. No emulator, container or virtual machine.
- **Cordial (rosemary)** runs Roblox's macOS client through
  [our Rosemary fork](https://github.com/luohoa97/rosemary). Experimental and
  x86-64 only.

> [!NOTE]
> Cordial is unofficial and not supported by Roblox. As with any third-party
> client, there is some risk of a ban.

<p align="center">
  <img src="docs/media/doors.avif" width="400" alt="Playing DOORS in Cordial">
  <img src="docs/media/vr.avif" width="400" alt="Playing TUNNELER in VR with Cordial">
  <br>DOORS, and TUNNELER in VR
</p>

## Install

**Flatpak** is recommended. It brings the libraries Cordial is tested with, which
avoids most problems reported with the other packages.

```bash
flatpak install https://luohoa97.github.io/cordial/cordial.flatpakref
```

Or download [that file](https://luohoa97.github.io/cordial/cordial.flatpakref) and open it with your software centre.

| Other ways | |
|---|---|
| Arch (x86-64) | `cordial-bin`, `cordial` or `cordial-git` from the AUR |
| Debian, Ubuntu | `.deb` from the [releases page](https://github.com/luohoa97/cordial/releases/latest), or the apt repository |
| Fedora 44 and 45 | `.rpm` from the [releases page](https://github.com/luohoa97/cordial/releases/latest), or the dnf repository |
| Any distribution | AppImage from the [releases page](https://github.com/luohoa97/cordial/releases/latest) |
| Docker, Podman | [Headless image](docs/container.md), for running a game with no screen |
| NixOS, or from source | [Nix flake](docs/install.md#nix), [build steps](docs/install.md#from-source) |

The [install guide](docs/install.md) covers each one, nightly builds and checking
signatures.

Cordial contains no Roblox code. On first run, press **Download Roblox**: Cordial
fetches the build, checks that Roblox signed it and keeps its own copy.

## Features

- **Find and join games** from the launcher: [search, paste a link, or jump back in](docs/join-box.md).
- **Several accounts**, each in its own [profile](docs/settings.md#profiles), open [side by side](docs/partydeck.md) if you like.
- **[FastFlags](docs/fastflags.md)**, including lists from Bloxstrap, Fishstrap and Sober.
- **[Plugins](docs/plugins-overview.md)** such as [Discord status](docs/rich-presence.md). They run sandboxed and get only the permissions you allow.
- **[Change how Roblox looks](docs/asset-overrides.md)** with your own cursor, fonts or interface images.
- **[Controllers](docs/controllers.md)**, voice chat, and text input with your input method.
- **[MangoHud](docs/mangohud.md)**, **[vkBasalt shaders](docs/shaders.md)** and [launch wrappers](docs/launch-wrapper.md).
- **[VR](docs/vr.md)**, experimental, with Roblox from your own Meta Quest.

Some of these do not work on Cordial (rosemary) yet.

<p align="center">
  <img src="docs/media/launcher-search.avif" width="600"
       alt="Searching for Natural Disaster Survival in the Cordial launcher">
</p>

## Status

Cordial is experimental but playable. Known problems in 0.37.8:

- Roblox can still crash while starting. Please report it with your logs.
- VR has only been played by a few users, and not on every headset ([Playing in VR](docs/vr.md)).
- The "press and hold" check at sign-in may not respond, or may say "please try again" after a full hold, on any graphics card. Use Quick Sign-in.

The [status page](docs/status.md) has the full list. NVIDIA has only been tested by
a few users ([what to know](docs/nvidia.md)).

**Something wrong?** Run `cordial --doctor`, or open **Report a Problem** in the
main menu. Both [check your system](docs/doctor.md) and say what to fix.

**Privacy.** Cordial sends [one anonymous message a day](docs/usage-count.md) to count its users.
You can turn it off at the bottom of **Settings → General**, and turn on
[crash and performance reports](docs/log-reports.md) there to help find bugs. It also gets
[a list of broken Roblox builds](docs/install.md#builds-that-do-not-work-yet) from GitHub.

## How it works

Cordial (android) loads Roblox's unmodified Android library with a port of
Android's own linker, and answers the calls it makes to Android itself. Cordial
(rosemary) loads the macOS client and translates its Metal graphics to Vulkan.
The [architecture page](docs/architecture.md) has the details.

Cordial is **not a cheat, exploit or script executor**. It has no way to run code
in Roblox or change its memory, and [never will](docs/adr/ADR-001-in-process-hooking.md).

## Contributing

Report bugs and ideas on [GitHub](https://github.com/luohoa97/cordial/issues/new/choose),
and ask for help on [Discord](https://discord.gg/qJzU3Xfr9b). To write code, start
with [CONTRIBUTING.md](CONTRIBUTING.md), the [roadmap](docs/ROADMAP.md) and the
[good first issues](https://github.com/luohoa97/cordial/labels/good%20first%20issue).
Report security problems [privately](https://github.com/luohoa97/cordial/security/advisories/new).

[@LimesKey](https://github.com/LimesKey) maintains Cordial.
[@luohoa97](https://github.com/luohoa97) created it and is
[no longer involved](MAINTAINERS.md).

Much of the code is written with Claude Code. Design decisions, including the
reversed ones, are recorded in [`docs/adr/`](docs/adr).

## Licence and credits

[GPL-3.0-or-later](LICENSE), except [`cordial-protocol`](crates/cordial-protocol),
which is MIT or Apache-2.0. Other projects' code is listed in
[THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md).

Thanks to [Sober](https://sober.vinegarhq.org/), which showed that Roblox's Android
client can run natively on Linux, and to [mocktail](https://github.com/komaruworld/mocktail), whose open code Cordial has
learned from and builds on.
