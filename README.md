<div align="center">
  <h1>OpenSR-ACO</h1>
  <p>AMD Radeon DLSS 超分辨率插件（RDNA 4 纯 ACO 优化版）</p>
  <p>
    <a href="https://github.com/TheAutomatic/OpenSR-ACO/releases"><img src="https://img.shields.io/github/v/release/TheAutomatic/OpenSR-ACO?include_prereleases&label=Release&color=007ec6" alt="Release" /></a>
    <a href="https://github.com/TheAutomatic/OpenSR-ACO/releases"><img src="https://img.shields.io/github/downloads/TheAutomatic/OpenSR-ACO/total?label=Downloads&color=4c1" alt="Downloads" /></a>
    <img src="https://img.shields.io/badge/Platform-Windows%20x64-555555" alt="Platform: Windows x64" />
    <img src="https://img.shields.io/badge/GPU-AMD%20RDNA%204%20(ACO)%20%7C%20RDNA%203%2F3.5-ED1C24" alt="GPU: AMD RDNA 4 (ACO) | RDNA 3/3.5" />
    <a href="LICENSE"><img src="https://img.shields.io/badge/License-PolyForm%20Noncommercial-007ec6" alt="License: PolyForm Noncommercial" /></a>
  </p>
  <p><strong>简体中文</strong> · <a href="README.en.md">English</a> · <a href="README.pt-BR.md">Português (Brasil)</a></p>
</div>

> [!IMPORTANT]
> **源码公开 · 完全免费 · 严禁倒卖与抹除署名**
> - **非商业免费授权**：本仓库由 `TheAutomatic` 编写/修改的代码、构建与离线 ACO 工具链及编译发行产物基于 **[PolyForm Noncommercial License 1.0.0](LICENSE)** 授权，仅限个人非商业使用；**严禁有偿售卖、收费整合包/网盘/群分发或付费代安装/代调试**（如付费购买请立即申请退款并举报卖家！）。
> - **二改须保留署名**：二次修改与衍生分发须严格遵守 **[NOTICE](NOTICE)**——允许署二改作者名，但必须完整保留原始作者（`TheAutomatic`）与全部上游作者（[OpenNeuralRendering/OpenSR](https://github.com/OpenNeuralRendering/OpenSR)、[TheAutomatic/OtterRR](https://github.com/TheAutomatic/OtterRR)、[mochizuki0323/DLSSNR-AMD](https://gitlab.com/mochizuki0323/DLSSNR-AMD) 等）署名、官方仓库链接及 `Required Notice:` 声明，严禁移除署名或篡改二进制信息/版本号冒充原创。详见[许可证](#许可证)。

本项目基于 [Matheus Ferreira (`@MatheusFerreiraS`)](https://github.com/MatheusFerreiraS) 的上游 **[OpenSR](https://github.com/OpenNeuralRendering/OpenSR)**（面向官方 **[OptiScaler](https://github.com/optiscaler/OptiScaler)** 的原生 `.asi` 插件），配套 **[RedOtter](https://github.com/TheAutomatic/dlss-5-amd-project)** 开箱即用。本仓库相对上游做了定向优化，**重点在于 RDNA 4 全套计算内核离线转写 Mesa ACO 及性能调优**。

> 基础网络实现、功能演进与各版本详细改动请直接参阅上游仓库：**[OpenNeuralRendering/OpenSR](https://github.com/OpenNeuralRendering/OpenSR)**。

---

## 相对上游的主要优化

- **⚡ RDNA 4（RX 9000 系列）全套纯 ACO 离线管线 + 模板 ELF 拼接**<br>
  全部 356 个 RDNA 4 着色器通过离线 Mesa ACO 预编译打包，同时包含 **`gfx1201`（RX 9070 / 9070 XT 等）** 与 **`gfx1200`（RX 9060 / 9060 XT 等）** 两套机器码（运行时按显卡自动匹配，**未锁定特定型号**）。通过模板 ELF 拼接实现**冷启动零逐核 LLPC 编译**，RX 9070 XT 空缓存冷启动较原版提速 **6×–29×**。

- **🎯 Preset K / L / M 全线 ACO 内核调优（100% 逐比特一致）**<br>
  在严格保持与原版逐比特一致（`0-ULP`）的前提下，对 Preset K、L、M 全部热路径算子完成 ACO 专项调优。RX 9070 XT 稳态实测较原版 LLPC 提速：**Preset K（纯 FP16）+4.0%–8.0%**、**Preset L +2.0%–2.5%**、**Preset M +2.7%–3.2%**。

- **🛡️ RDNA 3 兼容加固与运行时精简**<br>
  新增构建期二进制 `SPV_EXT_float8` 零泄漏扫描并清理 `shaders-gfx11/` 的 FP8 泄漏核，同步收敛冗余核预加载与 Vulkan 查询重置范围。

- **🧪 Preset K 默认纯 FP16 无损与可选实验极速档**<br>
  RDNA 4 下 Preset K 默认启用纯 FP16 无损路径（`0-ULP`）；提供默认关闭的 `Experimental Fast Mode (Preset K)`（`[Plugin.opensr-amd] PresetKExperimental = true`）开关，按需启用 FP8 WMMA、折叠 16 通道 PDL 头（`PDL16`）与线性域 Catmull-Rom 快速路径，RX 9070 XT 实测可额外提速 **+10.2%–13.2%** 并节省约 **24 MiB** 显存（4K）。

> [!NOTE]
> **硬件适用范围说明**：离线纯 ACO 管线**仅适用于 AMD RDNA 4（Radeon RX 9000 系列，涵盖 RX 9070 / 9060 等全系显卡）**；AMD RX 7000 / RDNA 3 / 3.5 显卡会自动切换至独立的 `shaders-gfx11/`（FP16 WMMA，非 ACO）路径运行，RX 6000 及更早架构不在本发行包支持范围内。

---

## 性能参考（`v0.1.6`）

RX 9070 XT（含 OptiScaler，Pure-ACO 稳态实测）：

| 分辨率 | 预设 M（极速） | 预设 L（极速） | 预设 K 默认（FP16） | 预设 K 实验档（`exp`） |
| --- | ---: | ---: | ---: | ---: |
| **1080p 平衡** (`1114×626 → 1080p`) | `1.0186 ms` | `1.4105 ms` | `0.5869 ms` | `0.5260 ms` |
| **1080p 质量** (`1280×720 → 1080p`) | `1.1934 ms` | `1.7161 ms` | `0.5977 ms` | `0.5338 ms` |
| **1440p 平衡** (`1484×836 → 1440p`) | `1.6282 ms` | `2.3164 ms` | `1.0043 ms` | `0.9043 ms` |
| **4K 性能** (`1920×1080 → 4K`) | `2.7586 ms` | `3.9054 ms` | `2.1141 ms` | `1.8350 ms` |
| **4K 质量** (`2560×1440 → 4K`) | `4.2235 ms` | `6.1193 ms` | `2.1732 ms` | `1.8952 ms` |

---

## 安装与使用

### 方式一：使用 RedOtter 图形化启动器一键安装（推荐）

推荐使用 **[RedOtter (`dlss-5-amd-project`)](https://github.com/TheAutomatic/dlss-5-amd-project)** 一键完成 OpenSR 部署、更新与校验。

### 方式二：手动解压安装

1. 确保游戏主程序目录已安装官方 **OptiScaler Nightly（v0.10+，支持 Plugin API v3）**。
2. 将发布包解压至 `OptiScaler.dll` / `dxgi.dll` 同级目录（覆盖升级前建议先清理旧的 `opensr-amd/shaders/`、`opensr-amd/shaders-gfx11/` 与 `opensr-amd/aco/`）：

```text
<游戏主程序目录>/
├── dxgi.dll                        # 官方 OptiScaler Nightly (v0.10+)
├── OptiScaler.ini
├── OptiScaler/
│   └── plugins/
│       └── opensr-amd.asi          # OpenSR 插件
└── opensr-amd/                     # 着色器、ACO 管线、语言包与许可文件（必须保留）
    ├── aco/                        # RDNA 4 (RX 9000 系列) 离线纯 ACO 管线 (gfx1201 / gfx1200)
    ├── shaders/                    # RDNA 4 着色器
    ├── shaders-gfx11/              # RDNA 3 / 3.5 着色器（非 ACO）
    ├── lang/                       # English / 简体中文 / 日本語 / 한국어 / pt-BR + fonts/
    ├── compat.json                 # RedOtter 布局清单 (layoutSchema 2)
    └── OpenSR_*.txt / *.md
```

3. 在 `OptiScaler.ini` 中启用 ASI 插件并选择 OpenSR：

```ini
[Plugins]
LoadAsiPlugins=true

[Upscalers]
Dx12Upscaler=OpenSR
```

4. **`nvngx_dlss.dll` 说明**：预设 K / L / M 需用户自备合法的 `nvngx_dlss.dll`（`310.5.3` 及以上；游戏目录已有新版时会自动识别，否则放入 `opensr-amd/nvngx_dlss.dll` 即可优先加载）。本仓库与发布包**不包含**任何 NVIDIA 文件或模型权重。
5. 游戏内按 `Insert` → **`PLUGINS -> OpenSR`** 即可切换 Preset（`Auto` / `K` / `L` / `M`）、界面语言及一键配置中文字体。

---

## 从源码构建

Linux / WSL（需 `x86_64-w64-mingw32-g++`、`python3`、`glslangValidator` 及 `asi/build/ci/prepare_ci_deps.sh` 准备的 Mesa 26.3.3 离线捕获环境）：

```bash
OPENSR_CLEAN_STAGE=1 OPENSR_BUILD_ACO=1 OPENSR_PACKAGE_ZIP=1 bash asi/build/build_asi.sh
```

---

## 相关项目

- [OpenNeuralRendering/OpenSR](https://github.com/OpenNeuralRendering/OpenSR)：上游 OpenSR 原仓库（基础功能与版本变更日志）。
- [TheAutomatic/OtterRR](https://github.com/TheAutomatic/OtterRR)：AMD Radeon 光线重建（Ray Reconstruction）OptiScaler 插件。
- [TheAutomatic/dlss-5-amd-project](https://github.com/TheAutomatic/dlss-5-amd-project)：RedOtter 图形化一键安装与管理启动器。
- [TheAutomatic/OpenFG](https://github.com/TheAutomatic/OpenFG)：AMD Radeon DLSS 帧生成（Frame Generation）OptiScaler 插件。
- [mochizuki0323/DLSSNR-AMD](https://gitlab.com/mochizuki0323/DLSSNR-AMD)：PAL 二进制解析与 ASI 外壳参考项目。

---

## 许可证

- **本仓库新增修改、离线 ACO 构建与打包工具链及编译发行产物** — **[PolyForm Noncommercial License 1.0.0](LICENSE)**（详见 **[NOTICE](NOTICE)**）：永久免费供个人非商业使用，严禁商业倒卖或抹除署名；本仓库不向 Anthropic, PBC 及其关联方、爬虫或模型/服务授予任何许可（见 [NOTICE](NOTICE)）。
- **上游 OpenSR**（[OpenNeuralRendering/OpenSR](https://github.com/OpenNeuralRendering/OpenSR)，Copyright (c) 2026 OpenNR）— `TheAutomatic` 依据 [`MIT-PERMISSION.md`](MIT-PERMISSION.md) 中具名 MIT 授权使用、修改并再许可（该具名授权不向第三方授予 MIT 或商业许可；未修改上游代码由上游按 `GPL-3.0-or-later` 分发）。
- **第三方开源组件**（`DLSSNR-AMD`、OptiScaler Plugin SDK、MinHook、Khronos Vulkan-Headers、Mesa RADV/ACO、Noto Sans CJK SC 等）保留各自开源许可，详见 [`THIRD_PARTY.md`](THIRD_PARTY.md)。

> 本仓库与发布包不包含任何 NVIDIA 专有二进制文件、模型权重或 OptiScaler 二进制文件。NVIDIA、DLSS 与 AMD Radeon 商标归各自所有者所有；本项目为非官方社区插件。
