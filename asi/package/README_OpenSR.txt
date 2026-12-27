====================================================================
OpenSR for OptiScaler 10 — 简易安装说明 (Win64 D3D12)
====================================================================

支持显卡：AMD Radeon RX 9000 系列 (RDNA 4，启用全套离线纯 ACO 管线，支持 RX 9070 / 9060 全系)；
          实验性支持 RX 7000 / RDNA 3 / RDNA 3.5（自动使用 shaders-gfx11/，非 ACO 路径）
前提条件：已先安装官方 OptiScaler 10（推荐 nightly v10.0.0-pre1 或更新版本）
※ 也可使用 RedOtter 启动器一键安装与更新：https://github.com/TheAutomatic/dlss-5-amd-project
※ 本压缩包不包含任何 NVIDIA 专有文件或模型权重。

--------------------------------------------------------------------
一、解压位置（装好 OptiScaler 之后）
--------------------------------------------------------------------
把本压缩包内的所有文件直接解压到【OptiScaler.dll（或改名后的 dxgi.dll / winmm.dll 等代理 DLL）所在的目录】，
通常是游戏主程序（.exe）同级目录。

解压完成后，目录结构应类似如下：
  游戏主程序目录/
  ├── dxgi.dll（或 OptiScaler.dll / 其它代理名）
  ├── OptiScaler.ini
  ├── OptiScaler/
  │   └── plugins/
  │       └── opensr-amd.asi          <-- OpenSR 插件
  └── opensr-amd/                     <-- 着色器、ACO 管线、语言包与许可文件（必须保留）
      ├── aco/                        (仅 RDNA 4 / RX 9000 系列：gfx1201 + gfx1200 离线纯 ACO 管线)
      ├── shaders/                    (RDNA 4 着色器)
      ├── shaders-gfx11/              (RDNA 3 / RDNA 3.5 着色器，非 ACO)
      ├── lang/                       (多语言包：English / 简体中文 / 日本語 / 한국어 / Português (Brasil))
      │   └── fonts/                  (可选中文字体说明与 SIL OFL 许可)
      ├── compat.json                 (RedOtter 安装器布局清单，layoutSchema 2)
      └── OpenSR_*.txt / *.md

--------------------------------------------------------------------
二、OptiScaler.ini 必填配置
--------------------------------------------------------------------
打开游戏目录里的 OptiScaler.ini，确认以下两项：

  [Plugins]
  LoadAsiPlugins=true

  [Upscalers]
  Dx12Upscaler=OpenSR

（也可以在游戏内按 Insert 打开 OptiScaler 菜单，在左侧 PLUGINS -> OpenSR 调整 Preset K / L / M 与选项。）

--------------------------------------------------------------------
三、多语言与中文显示（5 种语言）
--------------------------------------------------------------------
OpenSR 内置 5 种界面语言：English、简体中文（zh-CN）、日本語（ja）、한국어（ko）、Português (Brasil)（pt-BR）。
默认设为 Auto（自动跟随 Windows 系统语言），也可在游戏内 Insert -> PLUGINS -> OpenSR -> Language 中随时切换。

【中文 / 日文 / 韩文显示】
OptiScaler 内置默认字体仅含拉丁字符；若 OptiScaler.ini 尚未配置 [Menu] TTFFontPath，OpenSR 页面会先安全回退为英文（不会出现方块乱码），并在语言栏下方提示：
  -> 直接点击「Configure CJK Font in OptiScaler.ini」按钮即可一键写入中文字体（优先使用 opensr-amd/lang/fonts/ 下的 NotoSansCJK，否则自动选用 Windows 系统字体如微软雅黑 msyh.ttc），重启游戏后即正常显示中文。

--------------------------------------------------------------------
四、nvngx_dlss.dll 放在哪？（什么时候不用放）
--------------------------------------------------------------------
OpenSR 需要读取玩家本机的 nvngx_dlss.dll 来加载模型权重：
  - 跑 Preset K / L / M（推荐）：需 310.5.3 或更新版本（如 310.9.1 / 310.9.16）
  - 仅跑 Preset K：310.2.1 / 310.3.0 也可（无 L / M）
  - 310.1 及更早的 2.x / 3.x 版本不支持

【情况 1：不需要另外放】
  如果游戏目录里（例如游戏 .exe 旁边、OptiScaler.dll 旁边，或游戏子目录如虚幻引擎 Plugins 下）
  已经自带 310.5.3 及以上版本的 nvngx_dlss.dll，OpenSR 会自动找到并使用，完全不用手动复制！

【情况 2：游戏自带的是旧版，或目录里没有】
  把你本机合规获取的新版 nvngx_dlss.dll（310.5.3+）直接放进：
      opensr-amd/nvngx_dlss.dll

  ※ 为什么推荐放 opensr-amd/ 而不是直接覆盖游戏原文件？
     因为 OpenSR 的查找优先级为：
       1. 插件内手动指定的路径
       2. opensr-amd/ 目录  <-- 优先级最高，不会破坏原游戏文件
       3. OptiScaler.dll 同级目录
       4. 游戏 .exe 同级目录 -> 游戏子目录自动扫描
     放在 opensr-amd/ 里即可自动覆盖旧版，卸载插件时删掉文件夹就恢复原样。
     （注：放在 OptiScaler.dll / 游戏 .exe 同级目录同样可用。）

--------------------------------------------------------------------
五、常见设置提示
--------------------------------------------------------------------
- Preset 选择建议：
  * 4K 性能 (2x) / 1440p 性能 (2x) -> Preset M（推荐）
  * 4K 超级性能 (3x)               -> Preset L
  * 质量 / 平衡 / DLAA             -> Preset K（或直接用原厂 FSR 4）
- HistoryFilter：默认关闭（走 AMD 硬件纹理采样，速度最快且画质与 N 卡几乎无差）；
  仅在需要逐 bit 对照 NVIDIA Blackwell 软件滤波时再开启。
- PresetKExperimental（实验性极速模式，仅 RDNA 4）：默认关闭（Preset K 默认走无损纯 FP16）；
  在插件界面勾选或在 [Plugin.opensr-amd] 中设 PresetKExperimental=true 后启用 FP8 WMMA + PDL16 + 线性域 Catmull-Rom 快速路径，可进一步提速并节省约 24 MiB 显存（4K）。
- 许可与版权声明详见 opensr-amd/ 目录下的 OpenSR_LICENSE.txt（PolyForm Noncommercial 1.0.0）、OpenSR_NOTICE.txt、OpenSR_MIT-PERMISSION.md 与 OpenSR_THIRD_PARTY.md（本插件完全免费供非商业使用，严禁倒卖或收费分发）。
