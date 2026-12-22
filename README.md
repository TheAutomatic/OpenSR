# OpenSR-ASI (`opensr-amd.asi`)

English | [简体中文](README.zh-CN.md) | [Português (Brasil)](README.pt-BR.md)

> [!IMPORTANT]
> **Source-Available · Completely Free · No Resale or Stripped Attribution**: Original works, modifications, the standalone ASI plugin (`opensr-amd.asi`), packaging tools, and compiled release binaries by `TheAutomatic` in this repository are licensed under **[PolyForm Noncommercial License 1.0.0](LICENSE)** for personal, noncommercial use only—commercial resale, paid bundles/groups/downloads, and paid installation/tuning services are strictly prohibited. **Noncommercial forks and derivative works must comply with [NOTICE](NOTICE)**: you may credit your own modifications, but MUST preserve attribution for the original author (`TheAutomatic`), all upstream authors (including [OpenNeuralRendering/OpenSR](https://github.com/OpenNeuralRendering/OpenSR), [TheAutomatic/OpenRR-ASI](https://github.com/TheAutomatic/OpenRR-ASI), and [mochizuki0323/DLSSNR-AMD](https://gitlab.com/mochizuki0323/DLSSNR-AMD)), the official repository URL (`https://github.com/TheAutomatic/OpenSR`), and all `Required Notice:` lines; stripping attribution or altering binary metadata/version numbers to claim original authorship is prohibited. If you paid for this software, request a refund immediately! See [License](#license).

This repository (`https://github.com/TheAutomatic/OpenSR`, **`asi-plugin`** branch) is a **standalone pure-ASI plugin fork** of [OpenNeuralRendering/OpenSR](https://github.com/OpenNeuralRendering/OpenSR) targeting **official, unmodified [OptiScaler](https://github.com/optiscaler/OptiScaler) v0.10 nightly** (`opensr-amd.asi`, with no external `OpenSrRuntime.dll`). It runs NVIDIA DLSS Super Resolution networks (Presets K, L, and M) on AMD Radeon RX 9000 series (RDNA4) and, experimentally, RX 7000 / RDNA3 / RDNA3.5 GPUs in D3D12 games.

For background on OpenSR's upstream clean-room kernels, network architecture, and original benchmark methodology, see [OpenNeuralRendering/OpenSR](https://github.com/OpenNeuralRendering/OpenSR).

## What This Fork Implements

- **Single self-contained `opensr-amd.asi` plugin**: Statically compiles the OpenSR runtime into a single MinGW-w64 `.asi` binary with zero external `OpenSrRuntime.dll` dependency and 20 lazy-resolved Vulkan entry points. Registers natively via OptiScaler Plugin API v3 (`OptiPluginInit` -> `RegisterProvider("OpenSR", OptiProvider_Dlss)` + `PLUGINS -> OpenSR` tab), stores settings cleanly via host `[Plugin.opensr-amd]` in `OptiScaler.ini`, and removes legacy MinHook NGX interception and the standalone sidebar overlay.
- **P0/P1 lifecycle & platform hardening**: UTF-8 wide Win32 path handling (`CP_UTF8` -> `WCHAR`), `create_carrier_root_signature()`, `D3DKMTQueryAdapterInfo` anti-spoofing real-LUID AMD detection, real `ID3D12Fence`-backed GPU retirement proof with exit-state guards (no detached sleep teardown), PE/ELF bounds validation, and dual-architecture staging for both RDNA4 (`opensr-amd/shaders/`, 223 SPIR-V kernels) and RDNA3/3.5 (`opensr-amd/shaders-gfx11/`, 172 SPIR-V kernels + `rdna3.txt`).
- **`R9G9B9E5_SHAREDEXP` (DXGI 67) & Tier 1 cache optimizations**: Zero-copy SRV direct read + hardware typed UAV direct write with bit-exact software `osr_ingest`/`pack_rgb9e5` fallback across Presets K, L, and M (including odd dimensions, HDR, and multi-mip subresource guards); zero-allocation `ModelRrl::evaluate()` hot path, `(content SHA-256 + preset + device instance)` `SharedWeights` isolation, LUID + device/compiler-identity `tlay_probe()` cache invalidation, and single-batch coalesced weight uploads.
- **RDNA4 Preset M / L performance optimizations**: Wave64 `post`/`down` shaders, `MFUSE=2` `stage_xf2` weight sharing, lossless `HEADM` even/odd deduplication, per-resource `AccessTracker` barrier coalescing, PAL ELF swizzled `Texture2D` + hardware 5-tap `textureLod` history sampling, and `rrl_down` 6B/texel LDS packing. Measured on RX 9070 XT (`nvngx_dlss.dll 310.9.1.0`): **4K Perf M `-12.2%`**, **4K UPerf M `-16.8%`**, **4K Perf L `-9.0%`**, while `HistoryFilter=1` remains bit-exact (`999.00 dB`) at **`-6.7%`** (see [docs/opensr-m-perf-optimization-plan.md](docs/opensr-m-perf-optimization-plan.md)).
- **OpenRR-aligned zero-hook multi-language UI**: Ships `English`, `简体中文` (`zh-CN`), `日本語` (`ja`), `한국어` (`ko`), and `Português (Brasil)` (`pt-BR`) with Windows UI auto-detection, safe English fallback when OptiScaler lacks a CJK font, and a one-click **`Configure CJK Font in OptiScaler.ini`** button in `PLUGINS -> OpenSR`.

## Requirements

- **OptiScaler**: Official **OptiScaler v0.10 nightly** supporting Plugin API v3 (`RegisterProvider` / `RegisterTab`, verified against `v10.0.0-pre1_20261129_5685a918`).
- **GPU**: AMD Radeon RX 9000 series (RDNA4). RX 7000 / RDNA3 / RDNA3.5 GPUs are experimentally supported via `opensr-amd/shaders-gfx11/`. RX 6000 and older are not supported.
- **Driver**: Current AMD Adrenalin driver on Windows 64-bit.
- **Game**: D3D12 game supporting DLSS Super Resolution.
- **User-supplied `nvngx_dlss.dll`**: `310.5.3` or newer for Presets K, L, and M (`310.2.1` / `310.3.0` support K only; `310.1` and `2.x` are rejected). This repository and its release packages do **not** include any NVIDIA binaries or model weights.

## Install and Use

1. Install official **OptiScaler v0.10 nightly** into your game's main executable directory (where `OptiScaler.dll` or its renamed proxy such as `dxgi.dll` lives).
2. Extract the release package next to `OptiScaler.dll` / `dxgi.dll`:
   ```text
   <Game Directory>/
   ├── dxgi.dll                  (OptiScaler v0.10 nightly)
   ├── OptiScaler.ini
   ├── OptiScaler/
   │   └── plugins/
   │       └── opensr-amd.asi    (OpenSR standalone plugin)
   └── opensr-amd/               (required shaders, languages & legal notices)
       ├── shaders/              (RDNA4 SPIR-V + aco.txt)
       ├── shaders-gfx11/        (RDNA3 / RDNA3.5 SPIR-V + rdna3.txt)
       ├── lang/                 (English, zh-CN, ja, ko, pt-BR + fonts/)
       └── OpenSR_*.txt / *.md
   ```
3. In `OptiScaler.ini`, enable ASI plugins and select OpenSR as the DX12 upscaler:
   ```ini
   [Plugins]
   LoadAsiPlugins=true

   [Upscalers]
   Dx12Upscaler=OpenSR
   ```
4. **`nvngx_dlss.dll` lookup**: If the game already includes `nvngx_dlss.dll` 310.5.3+ (beside the game `.exe`, `OptiScaler.dll`, or inside engine plugin subfolders), OpenSR finds it automatically. If the game ships an older DLL (or none), place your legitimate copy of `nvngx_dlss.dll` 310.5.3+ at `opensr-amd/nvngx_dlss.dll`—this takes priority without overwriting original game files.
5. Press **Insert** in game to open OptiScaler's menu -> **PLUGINS -> OpenSR** to configure Preset (`Auto` / `K` / `L` / `M`), `Fast Profile`, `RTX History Filter`, `Auto Exposure`, `Language`, and one-click CJK font setup.

### Settings (`[Plugin.opensr-amd]` in `OptiScaler.ini`)

| Option | Values | Description |
|---|---|---|
| `Enabled` | `true` (default), `false` | Registers OpenSR as an OptiScaler DX12 DLSS provider (restart required when toggling) |
| `Preset` | `auto` (default), `K`, `L`, `M` | `K` is lightest; `L` and `M` are RRLite presets (sharper, more GPU time); `auto` follows the game / OptiScaler hint |
| `Fast` | `true` (default), `false` | Uses the faster RRLite kernel profile for Presets L / M (`false` = exact profile) |
| `HistoryFilter` | `false` (default), `true` | `false` uses the faster hardware/fast history filter; `true` runs the measured RTX software history filter |
| `AutoExposure` | `auto` (default), `true`, `false` | Controls DLSS auto-exposure (`auto` follows the game's `InitFlags`) |
| `Language` | `auto` (default), `en`, `zh-CN`, `ja`, `ko`, `pt-BR` | UI language (`auto` follows Windows UI language) |

## Building (`asi-plugin`)

Requires `x86_64-w64-mingw32-g++`, `python3`, and `glslangValidator` (e.g. Ubuntu / WSL):

```bash
OPENSR_CLEAN_STAGE=1 bash asi/build/build_asi.sh
```

The self-contained output is staged to `build/asi/stage/` (`OptiScaler/plugins/opensr-amd.asi`, `opensr-amd/shaders/`, `opensr-amd/shaders-gfx11/`, `opensr-amd/lang/`, and all legal notices), with detached debug symbols in `build/asi/opensr-amd.debug` and test suites (`test_opensr_units.exe`, `test_stage_b.exe`, `test_optiscaler_harness.exe`) in `build/asi/`.

## Known Limits

- Win64 D3D12 only (Vulkan and D3D11 are not supported).
- OpenSR is not used when render resolution exceeds output resolution.
- RDNA3 / RDNA3.5 (`shaders-gfx11/`) support is experimental and limited by hardware FP16 matrix throughput (no FP8).

## Related Projects

- [OpenNeuralRendering/OpenSR](https://github.com/OpenNeuralRendering/OpenSR): Upstream OpenSR repository (Matheus Ferreira / OpenNR).
- [TheAutomatic/OpenRR-ASI](https://github.com/TheAutomatic/OpenRR-ASI): Standalone OptiScaler ASI plugin fork for DLSS Ray Reconstruction on AMD.
- [TheAutomatic/OpenFG](https://github.com/TheAutomatic/OpenFG): Standalone OptiScaler ASI plugin fork for DLSS Frame Generation on AMD.
- [mochizuki0323/DLSSNR-AMD](https://gitlab.com/mochizuki0323/DLSSNR-AMD): PAL binary parser and ASI shell reference.

## License

### Free Distribution, Anti-Resale & Attribution Requirements
This fork is **permanently free** for personal, educational, research, and other noncommercial uses. **Commercial resale, paid redistribution, paid bundles/downloads/groups, and paid installation, tuning, or setup services are strictly prohibited. If you paid for this software, request a refund immediately!**

Noncommercial forks, repackages, and derivative works **must comply with [NOTICE](NOTICE)**: you may credit your own modifications, but MUST preserve original author attribution (`TheAutomatic`), all upstream copyright notices, the official repository URL, and all `Required Notice:` lines intact. Stripping attribution or altering binary metadata/version numbers to claim original authorship is strictly prohibited.

This project **does not welcome or license** Anthropic, PBC, its affiliates, employees, crawlers (including ClaudeBot), or models/services to access, scrape, or train on this repository; see [NOTICE](NOTICE) for full terms.

### License Scope & Upstream Attributions
- **[This repository (TheAutomatic/OpenSR, `asi-plugin`)](https://github.com/TheAutomatic/OpenSR)** — **[PolyForm Noncommercial License 1.0.0](LICENSE)** (see [NOTICE](NOTICE)): OpenSR-ASI modifications, standalone ASI plugin (`opensr-amd.asi`), build/packaging tooling, and compiled release binaries.
- **[Upstream OpenSR (OpenNeuralRendering/OpenSR)](https://github.com/OpenNeuralRendering/OpenSR)** — Copyright (c) 2026 OpenNR: used, modified, and sublicensed by `TheAutomatic` under MIT terms pursuant to the named permission grant in [`MIT-PERMISSION.md`](MIT-PERMISSION.md) (preserved unmodified). That named MIT grant applies solely to `TheAutomatic` and `mochizuki0323` and does not grant MIT or commercial rights to third parties from this repository; unmodified upstream OpenSR is distributed by upstream under `GPL-3.0-or-later`.
- **Third-Party Components** (`mochizuki0323/DLSSNR-AMD`, OptiScaler Plugin SDK, MinHook 1.3.4 + HDE, Khronos Vulkan-Headers, Mesa RADV/ACO, Google Noto Sans CJK SC) retain their respective open-source licenses; see [NOTICE](NOTICE) and [`THIRD_PARTY.md`](THIRD_PARTY.md).

> This repository and its release archives contain **zero** proprietary NVIDIA binaries (such as `nvngx_dlss.dll`), extracted neural network weights, or OptiScaler binaries. NVIDIA, DLSS, and AMD Radeon are trademarks of their respective owners; this project is unofficial and unaffiliated with NVIDIA, AMD, or OptiScaler.
