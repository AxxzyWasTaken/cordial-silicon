<p align="center">
  <img src="packaging/banner.svg" alt="" width="200">
</p>

# Cordial Silicon

Roblox on Apple Silicon Macs running Linux, with the settings already chosen for
a MacBook. This is a fork of [Cordial](https://github.com/luohoa97/cordial) by
luohoa97, kept in sync with it. Everything below the line is upstream's README
and still applies. GPL-3.0-or-later, like upstream.

## What you get

- **Made for the M-series CPU.** The busiest game threads stay on the
  performance cores, and Roblox's scripts are compiled to native ARM64 code.
- **No 4K-page workaround.** Roblox loads directly on the 16K-page kernels
  that Apple Silicon uses.
- **Smooth edges, sharp picture.** 4x MSAA and light sharpening are on from the
  first launch.
- **A Graphics quality switch.** Low, Medium, High or Max, and most of it changes
  while you play.
- **Ready for fullscreen on Wayland.** The game asks the compositor for the
  direct path to the screen.
- **Sound that survives a switch.** Changing from speakers to Bluetooth
  headphones no longer hands Roblox bigger audio blocks than it planned for.
- **vkBasalt and MangoHud included.** Flathub has them only for x86-64, so the
  Flatpak here builds both in.
- **Installs beside upstream Cordial**, as `io.github.AxxzyWasTaken.CordialSilicon`.

### Defaults

| Setting | Cordial Silicon | Change it in |
|---|---|---|
| Renderer | Vulkan | Settings → Graphics |
| Frame pacing | FIFO: no tearing, saves power | Settings → Graphics |
| Frame rate | Automatic, follows your display | Settings → Graphics |
| Graphics quality | High, which leaves Roblox in charge | Settings → Graphics |
| Anti-aliasing | 4x MSAA (`FIntDebugForceMSAASamples=4`) | Settings → FastFlags |
| Shaders (vkBasalt) | On, sharpening only (CAS 0.4) | Settings → Graphics |
| MangoHUD overlay | Off | Settings → Graphics |
| Quit when you leave a game | On | Settings → General |

**On a 120 Hz screen with variable refresh rate**, set **Frame rate** to the entry
marked "for VRR" (116). It keeps the game just inside the screen's range.

### Install

There are no ready-made packages of this fork yet, and the install table further
down gets you upstream Cordial. To build and install the Flatpak:

```bash
git clone --recursive https://github.com/AxxzyWasTaken/cordial-silicon
cd cordial-silicon
packaging/build-flatpak.sh --install
```

## Under the hood

None of this patches or hooks Roblox's engine. It is all in the loader, the
Android layer and the calls that Roblox makes into them.

<details>
<summary><b>CPU and memory</b>: performance cores, native scripts, 16K pages</summary>

- **Performance-core pinning.** Cordial reads the core layout from sysfs and pins
  Roblox's `Main` thread, the Vulkan render thread and its `RBX Worker` threads.
  The worker count leaves room for the first two, so a chip with 10 performance
  cores pins up to 8 workers. Audio and helper threads may use every core. It does nothing with
  fewer than three performance cores, or when all cores are equal.
- **Native Luau.** `FFlagLuauCodegen` and `FFlagDebugLuauCodegenAll` are on for
  ARM64. Your own FastFlags override both.
- **16K-page loader.** Roblox's library is mapped straight from its file at the
  kernel's page size, where it used to be copied into writable, executable
  memory. Its code is mapped read-only and aligned to 2 MiB. A library that
  cannot be mapped this way still gets the copy.
- **Locks without a detour.** On ARM64, mutexes and condition variables live
  inside Android's own structures as futexes, with no heap allocation. Thread-local
  storage calls go directly to glibc.
- **Huge pages.** Large memory arenas (32 MiB to 1 GiB) ask for transparent huge
  pages, and Roblox's allocator keeps freed memory for 5 seconds before it
  returns it.
- **Reported memory.** Roblox is told that the device has 32 GB, where upstream
  says 8 GB. The number is fixed and does not follow your Mac.

</details>

<details>
<summary><b>Graphics</b>: tile memory, swapchain, quality levels</summary>

- **MSAA on a tile-based GPU.** Apple GPUs resolve MSAA in tile memory, so 4x
  costs little. The Low and Medium quality levels turn it off.
- **Transient MSAA memory (no effect on Apple GPUs yet).** This layer can keep
  MSAA images out of main memory. It needs a driver with lazily allocated memory,
  which Mesa's Apple driver does not offer yet. Roblox's own MSAA images also need
  the opt-in `CORDIAL_VK_TBDR_TRANSIENT_STRIP_TRANSFER=1`.
- **State elision (opt-in).** Skips repeated pipeline, viewport and buffer binds.
  It is off because Mesa already does this and no gain has been measured.
- **Swapchain.** Asks for at least 3 images with MAILBOX and 4 with IMMEDIATE,
  within the driver's limits, and for an opaque surface where there is one.
- **Graphics quality.** Low, Medium and Max hold Roblox's quality level at 1, 8
  and 21. Max also asks for 4x MSAA, full textures and no dynamic resolution.
  MSAA and grass change at the next launch, and so does going back to High. That a
  level visibly changes a given game is `INFERRED`.

More: [the TBDR layer](docs/design/vulkan-tbdr.md),
[FastFlags](docs/fastflags.md#graphics-quality).

</details>

<details>
<summary><b>Wayland and Hyprland</b>: direct scanout, tearing, keyboard</summary>

- **Direct scanout hints.** The game surface is marked opaque and as game content
  (`wp_content_type_v1`). Whether it is scanned out directly is up to the
  compositor. Hyprland 0.57.2 hides the content-type protocol from Flatpaks, so
  that hint does nothing there.
- **Swapchain refresh in fullscreen.** When the compositor offers a better buffer
  format, Mesa reports it in a place where Roblox cannot use it. Cordial passes it
  on once, after 150 ms, so that Roblox can rebuild its swapchain. That this leads
  to direct scanout is `INFERRED`, not yet confirmed on hardware.
- **Tearing only on request.** `wp_tearing_control_v1` is used only when **Frame
  pacing** is set to Immediate, or with `CORDIAL_ALLOW_TEARING=1`.
- **Typing on Hyprland.** Text boxes still get your keys when Hyprland gives
  keyboard focus to the game surface, as it can after a fullscreen switch.
- **Compositors without dmabuf.** With **Renderer** on Automatic, the game uses
  OpenGL ES and its window is drawn with cairo. The default, Vulkan, is kept as
  you chose it.
- **HiDPI and pointer lock.** The game renders every pixel of a Retina screen, and
  the camera lock finds the right surface on Hyprland 0.56 and 0.57 by itself.
  Upstream Cordial has both as well.

</details>

<details>
<summary><b>Sound</b>: PipeWire</summary>

Roblox sizes its audio buffers once, from the first PipeWire cycle. Cordial keeps
reporting that size for the whole stream and splits larger cycles into pieces that
fit, for example after a switch to Bluetooth.

</details>

<details>
<summary><b>Environment variables</b></summary>

You should not need these. They are for testing and for tracking down a problem.
Settings does not accept `CORDIAL_*` names, so pass them when you start Cordial:

```bash
flatpak run --env=CORDIAL_PCORE_AFFINITY=0 io.github.AxxzyWasTaken.CordialSilicon
```

| Variable | Default | What it does |
|---|---|---|
| `CORDIAL_PCORE_AFFINITY` | on | `0` stops pinning threads to performance cores |
| `CORDIAL_PERFORMANCE` | unset | `throughput` sizes Roblox's worker pools to the performance cores; `latency` is the lighter preset |
| `CORDIAL_THP_ARENAS` | on | `0` stops asking for huge pages |
| `CORDIAL_ALLOW_THP_DISABLE` | off | `1` lets Roblox turn huge pages off for the whole process |
| `MIMALLOC_ALLOW_LARGE_OS_PAGES` | `2` | Roblox's allocator: transparent huge pages only |
| `MIMALLOC_PURGE_DELAY` | `5000` | Milliseconds before freed memory is returned |
| `MIMALLOC_EAGER_COMMIT` | `1` | Commit memory up front |
| `CORDIAL_QUALITY` | unset | `low`, `medium`, `high` or `max`, for a client started by hand |
| `CORDIAL_RENDER_SCALE` | display scale | `1` turns HiDPI off; `75%` renders at a share of the display's scale |
| `CORDIAL_VK_TBDR` | on | `0` turns off the whole TBDR layer |
| `CORDIAL_VK_TBDR_TRANSIENT` | on | `0` turns off transient MSAA memory |
| `CORDIAL_VK_TBDR_TRANSIENT_STRIP_TRANSFER` | off | `1` includes MSAA images that also allow copies |
| `CORDIAL_VK_TBDR_STATE_ELISION` | off | `1` skips repeated binds |
| `CORDIAL_VK_TBDR_STATS` | off | `1` prints the layer's counters every 300 frames and at exit |
| `CORDIAL_SUBOPTIMAL_REBUILD` | on | `0` never passes the rebuild hint on; `escalate` forces a rebuild if the hint is ignored |
| `CORDIAL_CONTENT_TYPE` | `auto` | `off` sends no game-content hint; `force` also sends it late on Hyprland |
| `CORDIAL_ALLOW_TEARING` | follows Frame pacing | `1` always asks for tearing, `0` never does |
| `CORDIAL_POINTER_LOCK_SURFACE` | automatic | `toplevel` or `canvas` fixes which surface holds the camera lock |

</details>

Problems with anything in this section are this fork's, so please do not report
them upstream. If the same thing happens in upstream Cordial, it belongs
[there](https://github.com/luohoa97/cordial/issues).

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
