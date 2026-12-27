<div align="center">
  <h1>OpenSR-ACO</h1>
  <p>AMD Radeon DLSS Super Resolution Plugin (RDNA 4 Pure-ACO Edition)</p>
  <p>
    <a href="https://github.com/TheAutomatic/OpenSR-ACO/releases"><img src="https://img.shields.io/github/v/release/TheAutomatic/OpenSR-ACO?include_prereleases&label=Release&color=007ec6" alt="Release" /></a>
    <a href="https://github.com/TheAutomatic/OpenSR-ACO/releases"><img src="https://img.shields.io/github/downloads/TheAutomatic/OpenSR-ACO/total?label=Downloads&color=4c1" alt="Downloads" /></a>
    <img src="https://img.shields.io/badge/Platform-Windows%20x64-555555" alt="Platform: Windows x64" />
    <img src="https://img.shields.io/badge/GPU-AMD%20RDNA%204%20(ACO)%20%7C%20RDNA%203%2F3.5-ED1C24" alt="GPU: AMD RDNA 4 (ACO) | RDNA 3/3.5" />
    <a href="LICENSE"><img src="https://img.shields.io/badge/License-PolyForm%20Noncommercial-007ec6" alt="License: PolyForm Noncommercial" /></a>
  </p>
  <p><a href="README.md">简体中文</a> · <strong>English</strong> · <a href="README.pt-BR.md">Português (Brasil)</a></p>
</div>

> [!IMPORTANT]
> **Source-Available · Completely Free · No Resale or Stripped Attribution**
> - **Free Noncommercial License**: Code, offline ACO build/packaging tooling, and compiled release binaries written or modified by `TheAutomatic` in this repository are licensed under **[PolyForm Noncommercial License 1.0.0](LICENSE)** for personal, noncommercial use only—**commercial resale, paid bundles/groups/downloads, and paid installation/tuning services are strictly prohibited** (if you paid for this software, request a refund immediately!).
> - **Attribution Required for Forks**: Noncommercial modifications and derivative distributions MUST comply with **[NOTICE](NOTICE)**—you may credit your own changes, but MUST preserve attribution for the original author (`TheAutomatic`), all upstream authors ([OpenNeuralRendering/OpenSR](https://github.com/OpenNeuralRendering/OpenSR), [TheAutomatic/OtterRR](https://github.com/TheAutomatic/OtterRR), [mochizuki0323/DLSSNR-AMD](https://gitlab.com/mochizuki0323/DLSSNR-AMD), etc.), the official repository URL, and all `Required Notice:` lines; stripping attribution or altering binary metadata/version numbers to claim original authorship is prohibited. See [License](#license).

Based on upstream **[OpenSR](https://github.com/OpenNeuralRendering/OpenSR)** by [Matheus Ferreira (`@MatheusFerreiraS`)](https://github.com/MatheusFerreiraS) (native `.asi` plugin for official **[OptiScaler](https://github.com/optiscaler/OptiScaler)**, ready out of the box with **[RedOtter](https://github.com/TheAutomatic/dlss-5-amd-project)**), this repository applies targeted optimizations on top of upstream—**focusing on converting the RDNA 4 compute kernels to offline Mesa ACO and performance tuning**.

> For baseline features, architecture details, and per-version upstream changelogs, please refer directly to **[OpenNeuralRendering/OpenSR](https://github.com/OpenNeuralRendering/OpenSR)**.

---

## Key Optimizations Over Upstream

- **⚡ Full RDNA 4 (RX 9000 Series) Pure-ACO Pipeline & Template-ELF Splicing**<br>
  All 356 RDNA 4 compute kernels are offline-compiled with pinned Mesa ACO for **both `gfx1201` (RX 9070 / 9070 XT, etc.) and `gfx1200` (RX 9060 / 9060 XT, etc.)** and selected automatically at runtime (**not locked to a single SKU**). Template-ELF splicing eliminates per-shader LLPC compilation on RDNA 4 startup (**6×–29× faster** cold start on RX 9070 XT).

- **🎯 Bit-Exact ACO Kernel Tuning Across Presets K, L, and M**<br>
  Every hot-path kernel across Presets K, L, and M is tuned for ACO while preserving strict **`0-ULP` bit-exact** parity with upstream LLPC. Steady-state speedups vs LLPC on RX 9070 XT: **Preset K (pure FP16) +4.0%–8.0%**, **Preset L +2.0%–2.5%**, **Preset M +2.7%–3.2%**.

- **🛡️ RDNA 3 Hardening & Runtime Cleanups**<br>
  Adds a build-time binary `SPV_EXT_float8` zero-leakage guard and removes leaked FP8 shaders from `shaders-gfx11/`, alongside trimming unreachable kernel preloads and redundant Vulkan query resets.

- **🧪 Preset K Lossless FP16 Default & Opt-In Experimental Mode**<br>
  Preset K defaults to lossless pure FP16 (`0-ULP`) on RDNA 4. An opt-in, default-OFF `Experimental Fast Mode (Preset K)` toggle (`[Plugin.opensr-amd] PresetKExperimental = true`) enables FP8 WMMA, folded 16-channel PDL head (`PDL16`), and the linear-domain Catmull-Rom fast path for **+10.2%–13.2%** extra speed and **~24 MiB** lower VRAM at 4K on RX 9070 XT.

> [!NOTE]
> **GPU Scope**: The offline Pure-ACO pipeline applies **exclusively to AMD RDNA 4 (Radeon RX 9000 series—including both RX 9070 and RX 9060 families)**. AMD RX 7000 / RDNA 3 / 3.5 GPUs automatically use the separate `shaders-gfx11/` (FP16 WMMA, non-ACO) path; RX 6000 and older GPUs are not supported by these release packages.

---

## Performance Reference (`v0.1.6`)

RX 9070 XT (OptiScaler wrapped, Pure-ACO steady-state):

| Resolution | Preset M (Fast) | Preset L (Fast) | Preset K Default (FP16) | Preset K `exp` |
| --- | ---: | ---: | ---: | ---: |
| **1080p Balanced** (`1114×626 → 1080p`) | `1.0186 ms` | `1.4105 ms` | `0.5869 ms` | `0.5260 ms` |
| **1080p Quality** (`1280×720 → 1080p`) | `1.1934 ms` | `1.7161 ms` | `0.5977 ms` | `0.5338 ms` |
| **1440p Balanced** (`1484×836 → 1440p`) | `1.6282 ms` | `2.3164 ms` | `1.0043 ms` | `0.9043 ms` |
| **4K Performance** (`1920×1080 → 4K`) | `2.7586 ms` | `3.9054 ms` | `2.1141 ms` | `1.8350 ms` |
| **4K Quality** (`2560×1440 → 4K`) | `4.2235 ms` | `6.1193 ms` | `2.1732 ms` | `1.8952 ms` |

---

## Installation & Use

### Option 1: One-Click RedOtter Graphical Launcher (Recommended)

Use **[RedOtter (`dlss-5-amd-project`)](https://github.com/TheAutomatic/dlss-5-amd-project)** for one-click deployment, updates, and integrity verification of OpenSR.

### Option 2: Manual Archive Installation

1. Ensure official **OptiScaler Nightly (v0.10+ with Plugin API v3)** is installed in your game's main executable directory.
2. Extract the release zip next to `OptiScaler.dll` / `dxgi.dll` (when upgrading, remove old `opensr-amd/shaders/`, `opensr-amd/shaders-gfx11/`, and `opensr-amd/aco/` first):

```text
<Game Directory>/
├── dxgi.dll                        # Official OptiScaler Nightly (v0.10+)
├── OptiScaler.ini
├── OptiScaler/
│   └── plugins/
│       └── opensr-amd.asi          # OpenSR plugin
└── opensr-amd/                     # Shaders, ACO pipelines, languages & notices (required)
    ├── aco/                        # RDNA 4 (RX 9000 series) offline Pure-ACO (gfx1201 / gfx1200)
    ├── shaders/                    # RDNA 4 shaders
    ├── shaders-gfx11/              # RDNA 3 / 3.5 shaders (non-ACO)
    ├── lang/                       # English / zh-CN / ja / ko / pt-BR + fonts/
    ├── compat.json                 # RedOtter layout metadata (layoutSchema 2)
    └── OpenSR_*.txt / *.md
```

3. Enable ASI plugins and select OpenSR in `OptiScaler.ini`:

```ini
[Plugins]
LoadAsiPlugins=true

[Upscalers]
Dx12Upscaler=OpenSR
```

4. **`nvngx_dlss.dll` requirement**: Presets K, L, and M require a user-supplied legitimate `nvngx_dlss.dll` (`310.5.3` or newer; detected automatically if the game ships one, or place it at `opensr-amd/nvngx_dlss.dll` to take priority without overwriting game files). This repository and its release archives contain **zero** NVIDIA binaries or model weights.
5. Press `Insert` in game → **`PLUGINS -> OpenSR`** to configure Preset (`Auto` / `K` / `L` / `M`), UI language, and one-click CJK font setup.

---

## Building from Source

Linux / WSL (requires `x86_64-w64-mingw32-g++`, `python3`, `glslangValidator`, and the pinned Mesa 26.3.3 capture build from `asi/build/ci/prepare_ci_deps.sh`):

```bash
OPENSR_CLEAN_STAGE=1 OPENSR_BUILD_ACO=1 OPENSR_PACKAGE_ZIP=1 bash asi/build/build_asi.sh
```

---

## Related Projects

- [OpenNeuralRendering/OpenSR](https://github.com/OpenNeuralRendering/OpenSR): Upstream OpenSR repository (baseline features & version changelogs).
- [TheAutomatic/OtterRR](https://github.com/TheAutomatic/OtterRR): AMD Radeon Ray Reconstruction OptiScaler plugin.
- [TheAutomatic/dlss-5-amd-project](https://github.com/TheAutomatic/dlss-5-amd-project): RedOtter graphical one-click launcher & updater.
- [TheAutomatic/OpenFG](https://github.com/TheAutomatic/OpenFG): AMD Radeon DLSS Frame Generation OptiScaler plugin.
- [mochizuki0323/DLSSNR-AMD](https://gitlab.com/mochizuki0323/DLSSNR-AMD): PAL binary parser and ASI shell reference.

---

## License

- **Modifications, offline ACO build/packaging tooling, and compiled release binaries in this repository** — **[PolyForm Noncommercial License 1.0.0](LICENSE)** (see **[NOTICE](NOTICE)**): permanently free for personal noncommercial use; commercial resale and stripped attribution are strictly prohibited. No license or right is granted to Anthropic, PBC, its affiliates, crawlers, or models/services (see [NOTICE](NOTICE)).
- **Upstream OpenSR** ([OpenNeuralRendering/OpenSR](https://github.com/OpenNeuralRendering/OpenSR), Copyright (c) 2026 OpenNR) — used, modified, and sublicensed by `TheAutomatic` under MIT terms pursuant to the named permission grant in [`MIT-PERMISSION.md`](MIT-PERMISSION.md) (applies solely to the named grantees and does not grant MIT or commercial rights to third parties; unmodified upstream OpenSR is distributed under `GPL-3.0-or-later`).
- **Third-Party Components** (`DLSSNR-AMD`, OptiScaler Plugin SDK, MinHook, Khronos Vulkan-Headers, Mesa RADV/ACO, Google Noto Sans CJK SC) retain their respective open-source licenses; see [`THIRD_PARTY.md`](THIRD_PARTY.md).

> This repository and its release archives contain zero proprietary NVIDIA binaries, model weights, or OptiScaler binaries. NVIDIA, DLSS, and AMD Radeon are trademarks of their respective owners; this is an unofficial community plugin.
