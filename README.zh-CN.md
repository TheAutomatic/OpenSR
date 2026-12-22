# OpenSR-ASI (`opensr-amd.asi`)

[English](README.md) | 简体中文 | [Português (Brasil)](README.pt-BR.md)

> [!IMPORTANT]
> **源码公开 · 完全免费 · 严禁倒卖与抹除署名**：本仓库由 `TheAutomatic` 编写/修改的独立 ASI 插件代码（`opensr-amd.asi`）、构建打包工具及编译发行产物基于 **[PolyForm Noncommercial License 1.0.0](LICENSE)** 公开授权，仅限个人非商业使用，严禁有偿售卖、收费整合包/网盘/群分发及收费代安装/代调试。**二次修改/衍生分发须严格遵守 [NOTICE](NOTICE)**：允许署二改作者名，但必须完整保留原始作者（`TheAutomatic`）与全部上游作者（[OpenNeuralRendering/OpenSR](https://github.com/OpenNeuralRendering/OpenSR)、[TheAutomatic/OpenRR-ASI](https://github.com/TheAutomatic/OpenRR-ASI)、[mochizuki0323/DLSSNR-AMD](https://gitlab.com/mochizuki0323/DLSSNR-AMD) 等）署名、官方仓库链接（`https://github.com/TheAutomatic/OpenSR`）及全部 `Required Notice:` 声明，严禁移除署名或篡改二进制信息/版本号冒充原创。如付费购买请立即申请退款并举报卖家！详见[许可证](#许可证)。

本仓库（`https://github.com/TheAutomatic/OpenSR`，**`asi-plugin`** 分支）是基于上游 [OpenNeuralRendering/OpenSR](https://github.com/OpenNeuralRendering/OpenSR) 构建的**独立纯 `.asi` 插件 Fork 分支**，面向**官方原版未修改的 [OptiScaler](https://github.com/optiscaler/OptiScaler) v0.10 nightly**（单文件 `opensr-amd.asi`，无需外部 `OpenSrRuntime.dll`），用于在 AMD Radeon RX 9000 系列（RDNA4）及实验性支持的 RX 7000 / RDNA3 / RDNA3.5 显卡上运行 NVIDIA DLSS Super Resolution（预设 K / L / M）。

关于上游 OpenSR 的净室实现细节、原始网络分析与基准方法，请参阅上游仓库 [OpenNeuralRendering/OpenSR](https://github.com/OpenNeuralRendering/OpenSR)。

## 本分支目前做了什么

- **单文件自包含 `opensr-amd.asi` 插件**：采用纯 MinGW-w64 将 OpenSR 运行时静态内嵌进单个 `opensr-amd.asi`（零外部 `OpenSrRuntime.dll` 依赖，20 个 Vulkan 入口按需延迟解析）。通过 OptiScaler Plugin API v3（`OptiPluginInit` -> `RegisterProvider("OpenSR", OptiProvider_Dlss)` + `PLUGINS -> OpenSR` 原生标签页）直接集成，配置统一经宿主保存在 `OptiScaler.ini` 的 `[Plugin.opensr-amd]` 下，彻底移除旧版 MinHook NGX 拦截与独立侧边栏。
- **P0/P1 生命周期与平台硬化**：全链路 UTF-8 宽字符 Win32 路径处理（`CP_UTF8` -> `WCHAR`）、`create_carrier_root_signature()`、`D3DKMTQueryAdapterInfo` 真实 LUID 反伪装 AMD 检测、绑定真实已提交工作负载的 `ID3D12Fence` GPU 退休证明与进程退出状态保护（移除分离 `Sleep` 销毁）、PE/ELF 边界检查，以及 RDNA4（`opensr-amd/shaders/`，223 个 SPIR-V）+ RDNA3/3.5（`opensr-amd/shaders-gfx11/`，172 个 SPIR-V + `rdna3.txt`）双架构打包。
- **`R9G9B9E5_SHAREDEXP`（DXGI 67）与 Tier 1 缓存优化**：输入 0 拷贝 SRV 直读 + 输出硬件 Typed UAV 直写，并在不支持/多 mip 场景下自动回退至逐位精确的 `osr_ingest`/`pack_rgb9e5` 软件路径（完整覆盖预设 K / L / M、奇数分辨率与 HDR）；消除 `ModelRrl::evaluate()` 热路径分配、按（权重内容 SHA-256 + 预设 + 设备实例）隔离 `SharedWeights`、按 LUID + 设备/编译器标识缓存与失效 `tlay_probe()`、合并连续权重上传为单次提交。
- **RDNA4 Preset M / L 性能优化**：`post`/`down` 默认 Wave64、`MFUSE=2` `stage_xf2` 权重共享、无损 `HEADM` 奇偶路径去重、逐资源 `AccessTracker` 屏障合并、PAL ELF 平铺 `Texture2D` + 硬件 5-tap `textureLod` 历史采样、`rrl_down` 6B/纹素 LDS 压缩。RX 9070 XT（`nvngx_dlss.dll 310.9.1.0`）实测：**4K 性能 M 提速 `-12.2%`**、**4K 超级性能 M 提速 `-16.8%`**、**4K 性能 L 提速 `-9.0%`**，同时保留 `HistoryFilter=1` 逐位一致（`999.00 dB`）并提速 **`-6.7%`**（详见 [docs/opensr-m-perf-optimization-plan.md](docs/opensr-m-perf-optimization-plan.md)）。
- **对齐 OpenRR 的零 Hook 多语言界面**：内置 `English`、`简体中文`（`zh-CN`）、`日本語`（`ja`）、`한국어`（`ko`）、`Português (Brasil)`（`pt-BR`）5 种语言，默认跟随 Windows 系统语言；当 `OptiScaler.ini` 尚未配置 CJK 字体时自动安全回退英文避免方块乱码，并在 `PLUGINS -> OpenSR` 提供 **`Configure CJK Font in OptiScaler.ini`** 一键写入字体按钮。

## 运行要求

- **OptiScaler 版本**：官方 **OptiScaler v0.10 nightly**（支持 Plugin API v3 `RegisterProvider` / `RegisterTab`，已基于 `v10.0.0-pre1_20261129_5685a918` 实机验证）。
- **显卡**：AMD Radeon RX 9000 系列（RDNA4）；RX 7000 / RDNA3 / RDNA3.5 通过 `opensr-amd/shaders-gfx11/` 提供实验性支持；不支持 RX 6000 及更早架构。
- **驱动**：Windows 64 位较新版 AMD Adrenalin 驱动。
- **游戏**：支持 DLSS Super Resolution 的 D3D12 游戏。
- **用户自备 `nvngx_dlss.dll`**：预设 K / L / M 需 `310.5.3` 或更新版本（如 `310.9.1` / `310.9.16`）；`310.2.1` / `310.3.0` 仅支持 K；`310.1` 及 `2.x` 不支持。本仓库与发布包**不包含**任何 NVIDIA 文件或模型权重。

## 安装与使用

1. 先在游戏主程序目录（`OptiScaler.dll` 或改名后的 `dxgi.dll` 等代理 DLL 所在目录）安装官方 **OptiScaler v0.10 nightly**。
2. 将发布压缩包解压至 `OptiScaler.dll` / `dxgi.dll` 同级目录：
   ```text
   游戏主程序目录/
   ├── dxgi.dll                  (官方 OptiScaler v0.10 nightly)
   ├── OptiScaler.ini
   ├── OptiScaler/
   │   └── plugins/
   │       └── opensr-amd.asi    (OpenSR 独立插件)
   └── opensr-amd/               (着色器、多语言包与许可声明，必须保留)
       ├── shaders/              (RDNA4 SPIR-V + aco.txt)
       ├── shaders-gfx11/        (RDNA3 / RDNA3.5 SPIR-V + rdna3.txt)
       ├── lang/                 (English / 简体中文 / 日本語 / 한국어 / pt-BR + fonts/)
       └── OpenSR_*.txt / *.md
   ```
3. 在 `OptiScaler.ini` 中开启 ASI 插件并将 DX12 超分器设为 `OpenSR`：
   ```ini
   [Plugins]
   LoadAsiPlugins=true

   [Upscalers]
   Dx12Upscaler=OpenSR
   ```
4. **`nvngx_dlss.dll` 放置说明**：若游戏目录（主程序旁、`OptiScaler.dll` 旁或引擎插件子目录）已自带 `310.5.3+` 版 `nvngx_dlss.dll`，OpenSR 会自动查找加载，无需额外复制；若游戏自带旧版或缺失，将合规获取的新版放入 `opensr-amd/nvngx_dlss.dll` 即可优先加载，不破坏原游戏文件。
5. 游戏内按 **Insert** 打开 OptiScaler 菜单 -> **PLUGINS -> OpenSR**，可实时切换 Preset（`Auto` / `K` / `L` / `M`）、极速模式、RTX 历史帧滤波、自动曝光、语言及一键配置中文字体。

### 插件选项（`OptiScaler.ini` 中 `[Plugin.opensr-amd]`）

| 选项 | 取值 | 作用 |
|---|---|---|
| `Enabled` | `true`（默认）、`false` | 注册 OpenSR 为 OptiScaler DX12 DLSS 提供者（切换需重启游戏） |
| `Preset` | `auto`（默认）、`K`、`L`、`M` | `K` 最轻量；`L` / `M` 为 RRLite 预设（更锐利、GPU 开销更高）；`auto` 跟随游戏或 OptiScaler 预设 |
| `Fast` | `true`（默认）、`false` | 预设 L / M 启用极速内核配置（关闭为精确配置） |
| `HistoryFilter` | `false`（默认）、`true` | 默认关闭走更快的硬件/标准历史滤波；开启则运行对齐 RTX 实测的软件历史滤波 |
| `AutoExposure` | `auto`（默认）、`true`、`false` | 控制 DLSS 自动曝光（`auto` 跟随游戏 `InitFlags`） |
| `Language` | `auto`（默认）、`en`、`zh-CN`、`ja`、`ko`、`pt-BR` | 界面语言（`auto` 跟随 Windows 显示语言） |

## 编译（`asi-plugin`）

需安装 `x86_64-w64-mingw32-g++`、`python3` 与 `glslangValidator`（推荐 Ubuntu / WSL）：

```bash
OPENSR_CLEAN_STAGE=1 bash asi/build/build_asi.sh
```

构建产物位于 `build/asi/stage/`（含 `OptiScaler/plugins/opensr-amd.asi`、`opensr-amd/shaders/`、`opensr-amd/shaders-gfx11/`、`opensr-amd/lang/` 及全部许可声明文件），分离调试符号在 `build/asi/opensr-amd.debug`，单测与集成验证程序位于 `build/asi/`。

## 已知限制

- 仅支持 Win64 D3D12（不支持 Vulkan 与 D3D11）。
- 渲染分辨率高于输出分辨率时不启用 OpenSR。
- RDNA3 / RDNA3.5（`shaders-gfx11/`）为实验性支持，受限于硬件无 FP8 矩阵指令，L / M 耗时较高。

## 相关项目

- [OpenNeuralRendering/OpenSR](https://github.com/OpenNeuralRendering/OpenSR)：上游 OpenSR 原仓库（Matheus Ferreira / OpenNR）。
- [TheAutomatic/OpenRR-ASI](https://github.com/TheAutomatic/OpenRR-ASI)：面向官方 OptiScaler 的 DLSS 光线重建（OpenRR）纯 ASI 插件分支。
- [TheAutomatic/OpenFG](https://github.com/TheAutomatic/OpenFG)：面向官方 OptiScaler 的 DLSS 帧生成（OpenFG）纯 ASI 插件分支。
- [mochizuki0323/DLSSNR-AMD](https://gitlab.com/mochizuki0323/DLSSNR-AMD)：PAL 二进制解析器与 ASI 壳参考项目。

## 许可证

### 免费、禁止倒卖与二次开发署名要求
本项目**永久免费分发**，仅限个人、学习与科研等非商业用途。**严禁任何人在闲鱼、淘宝、QQ 群、付费网盘、收费整合包中售卖本插件或其编译产物，或以“付费远程代安装 / 付费调试 / 付费优化包”名义向他人收费提供。如果您是付费买到的，请立即申请退款并举报卖家！**

基于本项目的**非商业二次修改、重打包与衍生作品必须遵守 [NOTICE](NOTICE)**：二改作者可以署上自己的名字，但必须完整保留原始作者（`TheAutomatic`）署名、所有上游开源项目作者的版权声明、官方仓库链接以及全部 `Required Notice:` 行，**严禁抹除署名或仅修改二进制信息/版本号冒充原创**。

本项目**不欢迎且不授权** Anthropic, PBC 及其关联方、员工、爬虫（含 ClaudeBot）与模型/服务使用、抓取或训练，详见 [NOTICE](NOTICE)。

### 许可范围与上游归属
- **[本项目 (TheAutomatic/OpenSR `asi-plugin`)](https://github.com/TheAutomatic/OpenSR)** — **[PolyForm Noncommercial License 1.0.0](LICENSE)**（见 [NOTICE](NOTICE)）：本分支的新增修改、独立 ASI 插件（`opensr-amd.asi`）、构建/打包脚本与编译发行产物。
- **[上游 OpenSR (OpenNeuralRendering/OpenSR)](https://github.com/OpenNeuralRendering/OpenSR)** — Copyright (c) 2026 OpenNR：`TheAutomatic` 依据 [`MIT-PERMISSION.md`](MIT-PERMISSION.md)（原文完整保留）中具名授予的 MIT 许可权限使用、修改并再许可。该具名 MIT 授权仅限 `TheAutomatic` 与 `mochizuki0323`，不向任何第三方授予 MIT 或商业许可；未修改的上游 OpenSR 由上游按 `GPL-3.0-or-later` 分发。
- **其他第三方组件**（`mochizuki0323/DLSSNR-AMD`、OptiScaler Plugin SDK、MinHook 1.3.4 + HDE、Khronos Vulkan-Headers、Mesa RADV/ACO、Google Noto Sans CJK SC 等）各自保留原有开源许可，详见 [NOTICE](NOTICE) 与 [`THIRD_PARTY.md`](THIRD_PARTY.md)。

> 本仓库与发布包**不包含**任何 NVIDIA 专有二进制文件（如 `nvngx_dlss.dll`）、提取的模型权重或 OptiScaler 二进制文件。NVIDIA、DLSS 与 AMD Radeon 商标归各自所有者所有；本项目为非官方社区插件，与 NVIDIA、AMD 及 OptiScaler 官方均无隶属关系。
