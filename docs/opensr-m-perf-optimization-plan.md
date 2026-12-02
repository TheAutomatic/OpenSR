# OpenSR Preset M（及共享 L/K 路径）性能优化工程实施方案（Rev 5 — 实施冻结版）

- **代码基线**：`/home/kenny/work/OpenSR` 本地提交 `b77d3b0`（基于上游 `OpenSR 0.1.0 @ 98725cc`，已完成 Stage A 独立 `opensr-amd.asi` 集成与 Stage B `R9G9B9E5` + Tier 1 host 缓存优化）。
- **目标硬件**：首轮重点针对 **AMD RDNA4 (`gfx1200`/`gfx1201`, RX 9070 XT)** Win64 D3D12 路径；同时显式保证 **RDNA3 / RDNA 3.5 (`gfx11`, `OSR_GFX11`)**、`Fast=0`、`HistoryFilter=1`、`OSR_DIRECT=0`、copy-input (`direct_in=false`)、DRS（动态分辨率缩放）、奇数分辨率、常量/跳变曝光、LDR 模式以及 Stage B `R9G9B9E5_SHAREDEXP` 输出的完整兼容性与回退路径。
- **执行范围**：首轮仅实施 **Tier 1 + Tier 2**（按原子子步骤逐项验收）；**Tier 3**（U-Net `blk128`/`blk96` 已有 4-wave WG 内 LDS 权重共享与 VGPR 压缩）列为延迟附录，不纳入首轮改动面。

---

## 1. 实测基线与性能瓶颈总结（RX 9070 XT, 真实 `nvngx_dlss.dll` 权重）

> **测速纪律说明**：`D3dGpu::kSlots = 8`（`runtime/src/gpu.hpp:91`）。以下全部数据均使用**严格合法槽位批次 `BATCH = 8 <= kSlots`**，双上下文预创建常驻（消除测量窗内的 Vulkan 编译/冷启间隔），每批 8 帧提交后等待 GPU fence 退役再复用槽位，并采用**严格穿插 `A1 -> B -> A2` 括号式测速**（每组 60 实测帧，全部 15 组 `drift_p10` 均在 **`0.03% ~ 0.74%`**，100% 满足 `<= 2.0%` 漂移门禁），同步并列报告 `p10` 与 `med`。

### 1.1 满频稳态括号式 `A1 -> B -> A2` 基线与消融全表（`ab_aba8.exe`, `BATCH = 8 <= kSlots`, 全部 `drift <= 0.74%`）

| 对比项（分辨率：`A` vs `B`） | `A1` (`p10 / med`) | `B` (`p10 / med`) | `A2` (`p10 / med`) | `drift_p10` | `delta_p10` | `delta_med` |
|---|---:|---:|---:|---:|---:|---:|
| **4K Perf 2x**: `M_fast` vs `K` | `3.177 / 3.276 ms` | **`2.288 / 2.330 ms`** | `3.185 / 3.228 ms` | `0.25%` (PASS) | **`-0.893 ms (-28.1%)`** | **`-0.922 ms (-28.4%)`** |
| **4K Perf 2x**: `M_fast` vs `L_fast` | `3.165 / 3.207 ms` | `4.458 / 4.524 ms` | `3.171 / 3.243 ms` | `0.20%` (PASS) | `+1.290 ms (+40.7%)` | `+1.299 ms (+40.3%)` |
| **4K Perf 2x**: `M_fast` vs `M_fast+W64` | `3.155 / 3.239 ms` | `3.161 / 3.192 ms` | `3.172 / 3.222 ms` | `0.54%` (PASS) | `-0.002 ms (-0.1%)` | `-0.039 ms (-1.2%)` |
| **4K Perf 2x**: `L_fast` vs `L_fast+W64` | `4.432 / 4.537 ms` | **`4.261 / 4.344 ms`** | `4.465 / 4.817 ms` | `0.74%` (PASS) | **`-0.188 ms (-4.2%)`** | **`-0.334 ms (-7.1%)`** |
| **4K Perf 2x**: `M+RTXF` vs `M+RTXF+W64` | `4.537 / 4.667 ms` | **`4.222 / 4.315 ms`** | `4.541 / 4.659 ms` | `0.10%` (PASS) | **`-0.317 ms (-7.0%)`** | **`-0.348 ms (-7.5%)`** |
| **4K Perf 2x**: `M_fast` vs `M+NoHM` | `3.168 / 3.233 ms` | `3.270 / 3.320 ms` | `3.162 / 3.229 ms` | `0.20%` (PASS) | `+0.105 ms (+3.3%)` | `+0.089 ms (+2.7%)` |
| **4K Perf 2x**: `M_fast` vs `M+NoF8` | `3.167 / 3.245 ms` | `3.280 / 3.332 ms` | `3.166 / 3.228 ms` | `0.03%` (PASS) | `+0.114 ms (+3.6%)` | `+0.095 ms (+2.9%)` |
| **4K Perf 2x**: `M_fast` vs `M+RTXF` | `3.167 / 3.226 ms` | `4.547 / 4.637 ms` | `3.172 / 3.238 ms` | `0.14%` (PASS) | `+1.378 ms (+43.5%)` | `+1.405 ms (+43.5%)` |
| **4K Perf 2x**: `M_fast` vs `M_std` | `3.183 / 3.231 ms` | `4.870 / 4.961 ms` | `3.175 / 3.262 ms` | `0.25%` (PASS) | `+1.691 ms (+53.2%)` | `+1.714 ms (+52.8%)` |
| **4K UPerf 3x**: `M_fast` vs `K` | **`2.039 / 2.057 ms`** | `2.250 / 2.301 ms` | `2.036 / 2.068 ms` | `0.15%` (PASS) | `+0.213 ms (+10.5%)` | `+0.238 ms (+11.5%)` |
| **4K UPerf 3x**: `M_fast` vs `M_fast+W64` | `2.038 / 2.073 ms` | **`1.979 / 2.000 ms`** | `2.031 / 2.062 ms` | `0.37%` (PASS) | **`-0.056 ms (-2.7%)`** | **`-0.067 ms (-3.2%)`** |
| **1440p Perf 2x**: `M_fast` vs `K` | `1.448 / 1.463 ms` | **`1.096 / 1.133 ms`** | `1.449 / 1.469 ms` | `0.12%` (PASS) | `-0.352 ms (-24.3%)` | `-0.333 ms (-22.7%)` |
| **1440p Perf 2x**: `M_fast` vs `M_fast+W64` | `1.454 / 1.477 ms` | `1.444 / 1.459 ms` | `1.445 / 1.467 ms` | `0.65%` (PASS) | `-0.006 ms (-0.4%)` | `-0.013 ms (-0.9%)` |
| **1080p Qual 1.5x**: `M_fast` vs `K` | `1.253 / 1.267 ms` | **`0.649 / 0.657 ms`** | `1.245 / 1.266 ms` | `0.68%` (PASS) | **`-0.600 ms (-48.0%)`** | **`-0.609 ms (-48.1%)`** |
| **1080p Qual 1.5x**: `M_fast` vs `M_fast+W64` | `1.250 / 1.266 ms` | `1.250 / 1.265 ms` | `1.252 / 1.270 ms` | `0.11%` (PASS) | `-0.001 ms (-0.1%)` | `-0.003 ms (-0.3%)` |

**严格括号测速的关键诚实结论**：
1. 在真正锁定的满频 boost 时钟下，Wave64（`T1-1`）在 **Preset L (`p10 -0.188 ms / -4.2%`；该组 `A1/A2` 基准 `med` 相差 ~6%，`med -0.334 ms` 为该组观测值)**、**`HistoryFilter=1` (`-0.317 / -0.348 ms`, `-7.0%/-7.5%`)** 和 **M 4K UPerf (`-0.056 / -0.067 ms`, `-2.7%/-3.2%`)** 上为明确净收益；在 M 4K Perf (`p10 -0.002 ms`) / 1440p (`-0.006 ms`) / 1080p (`-0.001 ms`) 上处于噪声下限内，**本轮未观察到明确回退**（此前单帧测速中看到的 `-499 us` 含动态 DPM 时钟波动，已剔除，绝不夸大 `T1-1` 在 `M_fast` 上的收益）。
2. 在满频稳态下，**4K UPerf 3x 上 `M_fast` 已领先 `K` 约 `0.213 ms`**，但主战分辨率 **4K Perf 2x / 1440p Perf 2x / 1080p Qual 1.5x 上 `M_fast` 明显慢于 `K`**（分别慢 `+0.893 ms / +0.352 ms / +0.600 ms`），其中 4K Perf (`+0.893 ms`) 是首要优化目标，主力加速必须依靠 **Tier 2（硬件 `Texture2D` + 5-tap `textureLod` Catmull-Rom + 硬件 `mvn`/`dsh`/`mvd` 双线性）** 与 **Tier 1 的 `T1-2`（`stage_xf2` + 32B `FEAT_E8`）+ `T1-3`（`HEADM` 优化）**。

### 1.2 Preset M 逐 Pass 热点分解（PAL ELF + `spirv-dis` + `llvm-objdump-21 --mcpu=gfx1201`）

| Pass | Kernel | 4K Perf 占比 (`det_sum` 3.85ms 基准) | 4K UPerf 占比 | Wave / `LocalSize` (`spirv-dis` 实证) | VGPR / LDS / OCC | INSNS / TEXT_B | 关键瓶颈指标 |
|---|---|---:|---:|---|---|---:|---|
| `#16` | `rrl_post3_b0x_v` (W32->W64) | **29.8%** (`1147 us`) | **47.3%** (`1743 us`) | W32->W64 / `16x16x1` | `64->57 / 10752 B` | `2196` | 12~24 次线性 buffer 手动 Catmull-Rom + 4 次 `mvn` 软双线性 (`GLD=63, WAIT=205, TRANS=48`) |
| `#17` | `rrl_downx_io_v` (W32->W64) | **7.6%** (`293 us`) | **10.6%** (`391 us`) | W32->W64 / `16x16x1` | `23 / 10240 B` | — | 读取 75 MB 线性 `ohr`（11:11:10 UNORM），Wave64 减半 wave 数 |
| `#06..11` | `6x rrl_blk128_0[m]f8txf` | **17.7%** (`682 us`) | **11.1%** (`409 us`) | W32 / **`128x1x1`（4 Wave32/WG, `RRL_WPG=4`）** | `190+ / 0 B / 7` | `~2000` | `NW=1, LDS=0`，同 WG 内 4 个 wave 各自独立重载全部 176 KB 权重（Tier 3） |
| `#15` | `rrl_blk64_2f8txfh` (`HEADM`) | **12.2%** (`471 us`) | **7.7%** (`282 us`) | W32 / `32x1x1` | `141 / 0 B / 10` | **`3700 / 24.8 KB`** | `hm_px` 偶/奇宽度分支把 `head_m_v` 内联复制 8 份；**`TRANS=262`**, `VALU/WMMA=17.4x` |
| `#05,#13` | `rrl_blk96_{0m,2}f8txf` | **12.3%** (`475 us`) | **7.7%** (`285 us`) | W32 / `32x1x1` | `196~202 / 0 B / 7` | — | `OCC=7`；`enc2` (`NW=2, MFUSE=1`) 两次调用 `stage_xf` 重载 24 KB `enc1.wm` |
| `#04` | `rrl_blk64_0mf8txfe8` (`MFUSE=2`) | **11.1%** (`427 us`) | **6.7%** (`246 us`) | W32 / `32x1x1` | `141 / 0 B / 10` | — | 比 L `enc1` 少 16% WMMA 却慢 9%：`stage_xf` 调两次重载 `wm80`；24B 非 2 幂步长；`c=2` 丢弃半块 `a1` |
| `#03` | `rrl_feat_f8_b0x_v` | **6.4%** (`247 us`) | **3.9%** (`145 us`) | W64 / `16x16x1` | `— / 0 B` | **`2359`** | 5 次软件双线性（`4x dsh` + `1x mvd_prev` + `1x hid_prev`），`GLD=41, WAIT=201` |

---

## 2. 核心技术前提审查：D3D12 + AMD PAL ELF `Texture2D` 与硬件线性采样器 ABI

> 本节结论全部直接核对 `runtime/src/vkc.cpp`、`runtime/src/d3d12.cpp`、`runtime/src/gpu.hpp`、`runtime/src/runtime.cpp` 与 `runtime/shaders/osr_vcheck_v.comp`。

### 2.1 现有 `*_v` 视图路径机制（源码实证）
1. **Vulkan 编译期布局 (`runtime/src/vkc.cpp:181-194`)**：`p_->vset` 定义 `set = 0` 的 `binding 0` (`SAMPLED_IMAGE` × 16，偏移 `0..511`) 与 `binding 1` (`STORAGE_IMAGE` × 2，偏移 `512..575`)，每描述符 32B。
2. **D3D12 运行期注入 (`runtime/src/d3d12.cpp:150-241, 538-573, 656, 977`)**：根签名 `rs_` 为单个 62-DWORD `32BIT_CONSTANTS` 参数（PAL entries `4..65`）；`patch_elf()` 放行 entry `65` (`set 0` 低 32 位地址 `rc[61]`)；**全程不调用 `SetDescriptorHeaps()`**，完全不干扰游戏描述符堆。

### 2.2 硬件线性采样器 (`sampler2D` / `textureLod`) 映射架构与合法退路

> **红线约束**：D3D12 严格禁止向 `CBV_SRV_UAV` 堆调用 `CreateSampler`，也严禁越过每槽位 `24 * 32 = 768` 字节边界写入。

1. **主方案（首选，零额外描述符堆、零额外 user-data、不触动既有 `*_v` / ACO 契约）：Vulkan `pImmutableSamplers` 内联静态采样器**
   - 保留 `p_->vset` / `p_->vlayout` 原样（100% 不触动 `hl_input_v` 及其 `aco/aco.txt`、`hl_output_v`、`osr_vcheck_v`、`rrl_expo_v`、`rrl_down*_v`），新增独立 `p_->vset_tex` / `p_->vlayout_tex` 仅用于 `*_tv` / `*_tbv` 核：
     - `binding 0`: `VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE` × `16`（偏移 `0..511`，索引 `0..15`）
     - `binding 1`: `VK_DESCRIPTOR_TYPE_STORAGE_IMAGE` × `8`（偏移 `512..767`，索引 `16..23`）
     - `binding 2`: `VK_DESCRIPTOR_TYPE_SAMPLER` × `1`，设置 `pImmutableSamplers = &p_->lin_clamp_sampler`（`LINEAR` / `LINEAR` / `MIPMAP_MODE_NEAREST` / `CLAMP_TO_EDGE` / `unnormalizedCoordinates = VK_FALSE`）。
   - AMD LLPC 编译期直接将 immutable sampler 的 4-DWORD `S#` 内联编码入着色器 ISA（`s_mov_b32` / `.rodata`），不占 `set 0` 内存，不需额外堆，不增加 user-data。
   - **强制前置验证（T2-a Spike）**：用 `osr_scheck_tv.comp` 在 RX 9070 XT 上编译，经 `llvm-objdump-21` 核实 `image_sample_lz` + 内联 `S#` + `.user_data_reg_map <= 65`，并在开启 **D3D12 Debug Layer** 下实跑 `RGBA16F` / `R10G10B10A2_UNORM` / `R16G16_FLOAT` 亚像素采样验证误差 `< 1e-3` 且 **Debug Layer 0 error / 0 warning**。
2. **可选备选方案 A（仅当 T2-a 发现某驱动未内联 immutable sampler 时另立 Spike 验证）**：单独创建 1-descriptor `D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER`（`SHADER_VISIBLE`，绝不混入 `CBV_SRV_UAV` 堆），在 Vulkan 中绑定为独立 `set = 1, binding = 0`，将 `kRootDwords` 扩至 `63`（PAL entry 66 传 sampler 堆 GPU VA 低 32 位，仍不调用 `SetDescriptorHeaps`）。
3. **确定性保底回退（Fallback）**：若创建期 `check_sampler_views()` 失败，运行时设 `tex_hist_ok = false`，无缝退回纯 buffer 路径，零崩溃、零回归。

### 2.3 统一描述符堆布局、槽位映射与缓存隔离
- `gpu.hpp:44` 扩展为 `kViewSrvs = 16, kViewUavs = 8, kViews = 24`（每 slot `768 B`，8 slots 共 `6,144 B`）。既有 `*_v` 核的索引 `0..17` 字节偏移完全不变，与 `*_tv`/`*_tbv` 共享同一 `heap_` 零冲突。
- **静态不冲突槽位分配**：
  - `SRV [0..2]`：game `color` / `depth` / `motion`（仅 `*_tv` 含 `VIN` 时使用；`*_tbv` 不定义 `VIN`，零引用 `rrl_views[0..2]`！）
  - `SRV [3..7]`：`[3] ih[prv]` (`RGBA16F`)、`[4] dsh` (`R10G10B10A2_UNORM`)、`[5] mvd[prv]` (`R16G16_FLOAT`)、`[6] mvd[cur]` (`R16G16_FLOAT`)、`[7] mvn` (`R16G16_FLOAT`)
  - `UAV [16..20]` (`rrl_outs[0..4]`)：`[0] output` (Stage B `RGBA16F`/`R9G9B9E5` 原位输出)、`[1] ih[cur]`、`[2] dsh`、`[3] mvd[cur]`、`[4] mvn`
- **缓存隔离 (`d3d12.cpp:390`)**：`*_tv`/`*_tbv` 为独立新文件名与 SPIR-V 哈希；若未来变更 `vlayout_tex`，同步升级 `d3d12.cpp:390` 的缓存版本键。

### 2.4 D3D12 资源状态机、DRS 亚矩形 UV 钳位与全矩阵兼容性
1. **内部 `Texture2D` 状态机**：每个内部 `Tex2D` 持有精确 `D3D12_RESOURCE_STATES state`（初始 `COMMON`），`transition_batch()` 仅在 `cur != want` 时发 `TRANSITION` 并从 T1-4 追踪器清除该资源的 `Read`/`Write` 待决位：
   - 帧初（`#3 rrl_feat` 前）：`dsh`, `mvd[prv]` -> `NON_PIXEL_SHADER_RESOURCE`；`mvd[cur]`, `mvn` -> `UNORDERED_ACCESS`（首帧 `reset=1` 亦执行，确保 Debug Layer 校验全部绑定 SRV 状态合法）。
   - `#16 rrl_post` 前：`mvd[cur]`, `mvn`, `ih[prv]` -> `NON_PIXEL_SHADER_RESOURCE`；`ih[cur]`, `dsh` -> `UNORDERED_ACCESS`（`UAV -> SRV` 过渡已隐含 `#3` 写完成，无双 flush）。
   - `#17 rrl_down` 前：保留 `ih[cur]`、`dsh` 在 `UNORDERED_ACCESS`，留待下帧自然过渡。
2. **DRS 亚矩形 UV 钳位**：`mvd0/mvd1` 与 `mvn` 按 `(mw, mh)` 分配，采样有效亚矩形 `eff_sz`（`mvn` 为 `R`，`mvd_prev` 为 `PR`）时统一使用：
   ```glsl
   vec2 uv_tex = clamp(p, vec2(0.5), vec2(eff_sz) - vec2(0.5)) * inv_max_render;
   ```
   保证硬件 `CLAMP_TO_EDGE` 严格落在 `[0, eff_sz - 1]`  texel 中心内，绝不越界读脏像素。
3. **全场景兼容**：奇数尺寸、`R9G9B9E5` 输出、`HistoryFilter=1`（保留软件 RTX 路径 + 吃 Wave64 `-0.32 ms`）、`OSR_DIRECT=0`（全退 buffer）、copy-input (`direct_in=false` 时走 `*_tbv` 保持内部 Texture2D，不切介质；并保留 `if (use_tex_hist != last_use_tex_hist) reset = true;` 保险）、RDNA3 (`!c.rdna3` 守卫 Wave64，Texture2D 受 `check_sampler_views()` 门控)。

---

## 3. 内部缓冲数值域、精度、归一化缩放与融合全景审计

### 3.1 候选资源格式与融合决策表

| 内部资源 | 4K Perf 尺寸与原占用 | 写者 -> 读者 | 数值域与精度实证 | Tier 2 决策 |
|---|---|---|---|---|
| **`ih0` / `ih1`** (`InternalHistory`) | `5760x3240` (`149.30 MB × 2`) | `rrl_post:576` -> `rrl_post:208,346` | **HDR**: `l1 = enc(out1)` 当 `out1 < 0` 时可负至 `-1.44`，正常 `[0, ~1.8]`，`.w=0`；**LDR**: `l1 = out1` 可负；`rrl_post:574` 实证连 FP16 舍入模式都引起 `0.3~0.4 dB` 漂移。 | **T2-b 默认：`R16G16B16A16_FLOAT` `Texture2D`**（保留符号与 10-bit 尾数，5-tap HW `textureLod` + DCC）。<br>**明确拒绝 `R11G11B10_FLOAT`**（5-bit B + 无符号致色带）。<br>**T2-c 可选实验**：仅 HDR 且 `rgb9e5_uav_ok` 时测 `R9G9B9E5_SHAREDEXP`，门禁 60 帧平移 PSNR >= 42 dB。 |
| **`dsh`** (`DownsampledHistory`) | `2880x1620` (`18.66 MB`) | `rrl_post:608-618` -> `rrl_feat:255,273` (4×双线性) | 无符号 `[0, 1]` 10:10:10:2 UNORM (`A=0`)。 | **T2-b 必迁：`DXGI_FORMAT_R10G10B10A2_UNORM` `Texture2D`**（4 B/px，FL12.0 原生 typed UAV store）。 |
| **`mvn`** (`Non-dilated MV`) | `1920x1080` (`8.29 MB`) | `rrl_feat:194` -> `rrl_post:525` (18.66M 双线性/帧) | 有符号 FP16 内部像素 MV。 | **T2-b 必迁：`DXGI_FORMAT_R16G16_FLOAT` `Texture2D`**（4 B/px，DRS 亚矩形 UV 钳位）。 |
| **`mvd0` / `mvd1`** (`Dilated MV`) | `1920x1080` (`8.29 MB × 2`) | `rrl_feat:192` -> `rrl_feat:216`、`rrl_post:521` | 有符号 FP16 膨胀 MV；`rrl_post:521` 越界返回 `0.0`。 | **T2-b 必迁：`DXGI_FORMAT_R16G16_FLOAT` `Texture2D`**（4 B/px，DRS 钳位；`rrl_post:521` 保留 `rrl_inside` + `texelFetch`）。 |
| **`mve`** / **`hid0..1`** | `8.29 MB` / `8.29 MB × 2` | `mve` 仅点采；`hid` 有 4 个 U-Net/Head 写者且仅 1×双线性 (~10~15 us) | `RG16F` / `SNORM8x4`。 | **保持线性 buffer**：避免给全部 4 个 U-Net/Head 核（含 RDNA3）接入 `set 0`。 |
| **`ohr`** (`OutputHistRes`) | `5760x3240` (`74.65 MB`) | `rrl_post:577-592` -> `rrl_down:179` | **`11:11:10 UNORM`**（非浮点，D3D12 无对应硬件格式）。 | **保持 `R32_UINT` 线性 buffer，不做朴素 `post+down` 融合**：`rrl_down:90-91` 每 `16x16` 输出 WG 需 `28x28=784` 内部像素（相对 `24x24=576` 多 **`+36.1%` 2px halo**），强行融合将重算 `+36.1%` 完整 `rrl_post3`（~`+0.22 ms`）直接吃光 Wave64 `rrl_down` 全部耗时。 |

### 3.2 迁移纹理全着色器缩放、偏移与分支清查表（防止二次归一化等隐蔽 Bug）

| 纹理 | 着色器与行号 | 原 buffer 行为 | `TEX_HIST` 启用后的必须同步修改 |
|---|---|---|---|
| **`dsh`** (`R10G10B10A2_UNORM`) | `rrl_feat.comp:255-256`（HDR `FAST` + **`e == ep` 常量曝光**） | `fetch_dsh` 返回 `[0..1023]`，line 256 乘 `(2.45 / 1023.0)` | 硬件 `textureLod` 已归一化至 `[0, 1]`，**必须改为 `hv.xyz * 2.45`**（移除 `/ 1023.0`）！ |
| **`dsh`** (`R10G10B10A2_UNORM`) | `rrl_feat.comp:273-276`（HDR **`e != ep` 曝光跳变** & **LDR `FAST`**） | line 275 执行 `hv *= 1.0 / 1023.0;` | **必须禁用 line 275**（`#if defined(FAST) && !(defined(TEX_HIST) && TEX_HIST != 0)`），使 line 279 (LDR) 与 line 285 (HDR `FAST`) 直接消费 `[0, 1]`！ |
| **`dsh`** | `rrl_feat.comp:231, 253, 268` / `rrl_post.comp:608-618` | `uv = tp * (0.5 / Fdn)`（与硬件 `textureLod` 零 `+0.5` 偏差）；写者手动打包 `1023` | 读坐标不变；写者改 `imageStore(rrl_outs[2], ivec2(dx, dy), vec4(clamp(v_rgb, 0.0, 1.0), 0.0))` |
| **`ih0/ih1`** (`RGBA16F`) | `rrl_post.comp:254-323` & `576` | `catmull` 用 `b = floor(p-0.5)+0.5` 算 5 UV；写者向零截断 `f16vec4(..., 0)` | `catmull_hw` 5 次 `textureLod` 零缩放/零偏移差；写者保留向零截断改 `imageStore(rrl_outs[1], ...)` |
| **`mvn`** / **`mvd0..1`** (`R16G16_FLOAT`) | `rrl_feat.comp:192,194,211-216` & `rrl_post.comp:521,524-525` | 无缩放 FP16；`rrl_bl_setup` 做 `uv * sz - 0.5` | 读用 DRS 钳位 `clamp(p, 0.5, eff_sz-0.5) * inv_max_render` 进 `textureLod`；`mvd_cur` 点采保留 `rrl_inside` + `texelFetch`；写改 `imageStore` |

---

## 4. Tier 1 实施计划（低风险、零 ABI 变更）

### T1-1：`rrl_post` 与 `rrl_down` 在 RDNA4 上默认启用 Wave64
- **改动位置**：`runtime/src/model_rrl.cpp:837`：`const uint32_t post_down_sg = (!opt_wave32 && (!c.rdna3 || opt_wave64_all)) ? 64u : 32u;`（使用 §6.2 统一 `env_flag_on()`）。
- **已验证括号 A-B-A 收益**：`L_fast` 4K Perf **`-0.188 / -0.334 ms (-4.2%/-7.1%)`**，`M+RTXF` 4K Perf **`-0.317 / -0.348 ms (-7.0%/-7.5%)`**，`M_fast` 4K UPerf **`-0.056 / -0.067 ms (-2.7%/-3.2%)`**，其余分辨率微小正向/零回退（`VGPR 64->57`, `SPILL=0`）。`c.rdna3` 默认维持 Wave32；保留 `OSR_RRL_WAVE32=1` 回退开关。

### T1-2：`MFUSE` 双窗口权重共享 (`stage_xf2`) + `FEAT_E8` 24B -> 32B 对齐步长 + `wm80` 半宽加载
1. **`FEAT_E8` 24B -> 32B 步长（零额外 VRAM，全仓 3 处同步更新）**：`model_rrl.cpp:762` 已按 `40 B/px` 分配 `feat`（`32 <= 40`）。一次性同步更新 `rrl_feat.comp:355-364`（`(uint64_t(ix) << 5)`，`RU32x4` + `RU32x2`）、`rrl_block.comp:739-745` & `803-805`、`rrl_block_c32x.comp:438-440`（L `enc0`）及 `model_rrl.cpp:833` 日志。
2. **`stage_xf2(wx, wy, x0, x1)`（`NW == 2 && MODE == 0 && defined(MFUSE) && !defined(RRL_H8)`）**：合并 `rrl_block.comp:1368-1373` 对 `stage_xf` 的两次独立调用，使 M `enc1` (`wm80` `6 KB`)、L `enc1` (`8 KB`) 与 **L/M `enc2` (`24 KB`)** 的 merge 权重仅加载一次；按 `c`-slice 流式加载 `bk0/bk1`（每片 16 VGPR）保持 `OCC=10`/`OCC=7` 且 `SPILL == 0`。
3. **`MFUSE == 2` `c == 2` 半宽权重加载**：`rrl_block.comp:764-773` 在 `c == 2` 改用 8B `RU64` 跳过废弃 `a1`（省 17% `wm80` 带宽）。

### T1-3：优化 M 专属 `HEADM` 融合尾部 (`gpu/shaders/include/rrl_head_m.glsl`)
- **T1-3a（完全无损、比特一致，含奇宽右边界严格守卫）**：
  - 重构 `hm_px()` (`rrl_head_m.glsl:123-147`)：消除偶/奇宽度分支内对 `head_m_v` 的整块复制（8 份 -> 4 份，`TEXT_B` `24.8 KB -> ~15 KB`，同时惠及 RDNA3 `rrl_blk64_2h8t*h`）。
  - **关键奇宽右边界不变量 (`rrl_head_m.glsl:145`)**：即使 `head_m_v(c1, ...)` 算术无条件执行，当 `(rw & 1) != 0` 时，**无论是读取 `prev1`（`F.hidp[pix + 1]`）还是写回像素 1（`aniso/ajab/mvec/hid_cur[pix + 1]`），都必须严格受 `if (2 * Xi + 1 < rw)` 守卫！**（防止奇数宽如 `641x361` 的最右列 `x = rw - 1` 越界读/覆盖下一行首像素 `(0, y + 1)` 或在末行越界访问缓冲区尾！）
- **T1-3b（经全集 63,488 个 IEEE-754 FP16 穷举验证、受 PSNR >= 50 dB 门控）**：
  - RDNA4 上 `v_exp_f16`/`v_rcp_f16` 仍为 1/4 速 TRANS；改用打包 `f16vec2` **`v_pk_fma_f16`**（8× 吞吐）的 2 段零-TRANS FP16 Horner Minimax（`split = 1.625`, `clamp = 5.625`, `inv2 = 0.25` 精确，第 2 段用 `1 - d2` 形式）：
    - 区间 1 (`|x| <= 1.625h`): `s = |x| * 0.615234375h (0x38ec)`, `s2 = s * s`, `y1 = s * (((0xb4bf * s2 + 0x3b43) * s2 + 0xbd38) * s2 + 0x3e78)`
      - 系数：`c1 = [1.6171875 (0x3e78), -1.3046875 (0xbd38), 0.90771484375 (0x3b43), -0.296630859375 (0xb4bf)]`
    - 区间 2 (`1.625h < |x| <= 5.625h`): `r = (|x| - 1.625h) * 0.25h (0x3400)`, `d2 = (((0x37e2 * r + 0xbd0d) * r + 0x3cb1) * r + 0xb793) * r + 0x2ca2`, `y2 = 1.0h - max(d2, 0.0h)`
      - 系数：`c2 = [0.0723876953125 (0x2ca2), -0.473388671875 (0xb793), 1.1728515625 (0x3cb1), -1.2626953125 (0xbd0d), 0.49267578125 (0x37e2)]`
    - `tanh_fast(x) = copysign(min(ax <= 1.625h ? y1 : y2, 1.0h), x)`（含 `isnan(x) -> 0.0` 防护）；`sig_fast(x) = fma(0.5h, tanh_fast(0.5 * x), 0.5h)`。
    - **已穷举验证精度**（全 63,488 有限 FP16 + 30,001 FP32 + `±1e30`）：`nonfinite == 0`；**`tanh` 最大误差 = `0.002317`**（`< SNORM8 半 LSB 0.003937`，1.70× 裕量，最大差 1 LSB）；**`sig` 最大误差 = `0.001353`**（`< UNORM8 半 LSB 0.001961`，1.45× 裕量，最大差 1 LSB）。
    - `softmax(cf[11..13])` 保留精确 `exp2`/`rcp`，每像素动态 TRANS 从 `32 -> 4` (`-87.5%`)。实测 `rrl_blk64_2f8txfh` 提速 `>= 50 us` 且 60 帧平移 PSNR `>= 50 dB` 才合入。

### T1-4：全路径 RAW / WAR / WAW 依赖 DAG 与按资源读写状态追踪器

#### 完整读写依赖 DAG（含 Preset M & L 全部帧内 + 跨帧 RAW / WAR / WAW 边）

| # | Kernel（Preset M；括号为 Preset L 差异） | Read 集合 | Write 集合 | 必须同步的 RAW / WAR / WAW 边 |
|---|---|---|---|---|
| 0 | `osr_ingest(expo)` (`runtime.cpp:580`) | `fr.exposure` | `B("expo")` | **死派发！`ModelRrl` 永不读 `B("expo")` -> 增加 `Model::needs_host_exposure()` 跳过！** |
| 1 | `rrl_expo` (pass 1) | `color` | `lum` | **WAW/WAR**：若上帧 `#2` 留有 `lum` pending -> `UAV(lum)` |
| 2 | `rrl_expo` (pass 2) | `lum` | `lum`, **`expo2[cur]`** | **RAW/WAW** `lum` (`#1->#2`)；**WAR** `expo2[cur]`（上帧 `#3/#16` 作为 `expo2[prv]` 读过它！） |
| 3 | `rrl_feat` | `color/depth/mv`, `expo2[cur/prv]`, **`dsh`**, **`hid[prv]`**, **`mvd[prv]`**, `noise` | **`feat`**, **`hidp`**, **`mve`**, **`mvd[cur]`**, **`mvn`** | **RAW** `expo2[cur]` (`#2->#3`)；**RAW（跨帧）** `dsh`（上帧 `#16` 写）、`hid[prv]`（上帧 `#15` 写）、`mvd[prv]`（上帧 `#3` 写）；**WAR（跨帧）** `feat`/`hidp`/`mve`/`mvd[cur]`/`mvn`（上帧读取过！） |
| 3b | *(仅 L: `enc0`)* | `feat` | `e0` | **RAW** `feat` (`#3->#3b`)；**WAR（跨帧）** `e0` |
| 3c | *(仅 `!tlay && !h8` 非融合路径, `model_rrl.cpp:865-872`: 3 个独立 FC `rrl_fc1_32_64`/`rrl_fc2_0_64`, `rrl_fc1_64_96`, `rrl_fc1_96_128`)* | `e0`/`feat` -> `e1` -> `e2` | **`p0`**, **`p1`**, **`p2`** | 分别插入 `enc1`/`enc2`/`tube0` 之前；每路 **RAW** 前驱输出、写 `p0`/`p1`/`p2` 后由对应 block 消费（Preset L 全路径活跃追踪资源上限达 **34 个**） |
| 4 | `enc1` | `feat` *(L: `e0`; `!tlay&&!h8`: `p0`)* | `e1` | **RAW** `feat`/`e0`/`p0`；**WAR（跨帧）** `e1` |
| 5 | `enc2` | `e1` *(`!tlay&&!h8`: `p1`)* | `e2` | **RAW** `e1`/`p1`；**WAR（跨帧）** `e2` |
| 6..11 | `tube0..5` | `e2` *(`!tlay&&!h8`: `p2`)* -> `tA` <-> `tB` | `tA` <-> `tB` | 每步严格 **RAW**（前驱）+ **WAR**（`tA`/`tB` 乒乓覆写前一次的读！） |
| 12 | `fc3_128_96` | `tB` | `u2` | **RAW** `tB`；**WAR（跨帧）** `u2` |
| 13 | `dec2` | `u2`, `e2` | `d2` | **RAW** `u2` (`#12`), `e2` (`#5` 已在 `#6` 前同步)；**WAR（跨帧）** `d2` |
| 14 | `fc3_96_64` | `d2` | `u1` | **RAW** `d2`；**WAR（跨帧）** `u1` |
| 15 | `dec1+HEADM` *(L: `dec1`->`d1`->`dec0+head`; M `!hm`: `dec1`->`d1`->`head1u` 或 `fc3`->`u0`->`head1`)* | `u1`, `e1`, **`hidp`** *(L: `e0`, `d1`)* | **`aniso`**, **`ajab`**, **`mvec`**, **`hid[cur]`** *(L/`!hm`: `d1`, `u0`)* | **RAW** `u1` (`#14`), **`hidp` (`#3->#15` 跨多 pass 边！)**；**WAR（跨帧）** `aniso/ajab/mvec` & `hid[cur]`（上帧 `#3` 作为 `hid[prv]` 读过它！） |
| 16 | `rrl_post` | `color`, `expo2[cur/prv]`, `aniso/ajab/mvec`, **`mvd[cur]`**, **`mve`**, **`mvn`**, **`ih[prv]`** | **`ohr`**, **`ih[cur]`**, **`dsh`** | **RAW** `aniso/ajab/mvec` (`#15`)、**`mve`/`mvd[cur]`/`mvn` (`#3->#16` 跨多 pass 边！)**、跨帧 `ih[prv]`；**WAR（同帧 `#3->#16`！）`dsh`（`#3` 刚读过 `dsh`，`#16` 立即覆写 `dsh`!!）**；**WAR（跨帧）** `ohr`、`ih[cur]`（上帧 `#16` 作为 `ih[prv]` 读过！） |
| 17 | `rrl_down` | **`ohr`**, `color`, `expo2[cur]` | **`output`** (`out`/`raw_out`/UAV 0) | **RAW** `ohr` (`#16->#17`)；帧末全局 `UAV(nullptr)` 收口保证 `output` 及 `ohr` 等全部跨帧 RAW/WAR 安全 |

#### 完备无漏的按资源 `AccessTracker`（同时跟踪 `Read` 与 `Write`，容量 64 + 有界溢出降级 + `unbind()` 全局收口）
- **数据结构（`D3dGpu` 内零堆分配固定槽位数组 `struct TrackedRes { ID3D12Resource* res; uint8_t flags; };`，`kPendingRead = 1, kPendingWrite = 2`，静态容量 **`64`** 项，覆盖 Preset L `!tlay && !h8` 全路径 34 个资源并留近 2× 裕量）**：
  - **生命周期实证 (`runtime.cpp:564, 600`)**：每次 `evaluate()` 都会成对调用 `gpu->bind(cl, slot)` 与 `gpu->unbind()`。
  - **单帧内跟踪 (`bind()` .. `unbind()`)**：每次 targeted dispatch 传入 `(reads, writes)` 前执行 `sync_access(reads, writes)`：
    1. **RAW 检查**：对每个 `r ∈ reads`，若 `flags[r] & kPendingWrite` -> 将 `r` 加入本批 `UAV` barrier 列表；
    2. **WAR / WAW 检查**：对每个 `w ∈ writes`，若 `flags[w] & (kPendingRead | kPendingWrite)` -> 将 `w` 加入本批 `UAV` barrier 列表（如 buffer 模式下 `#16` 写 `dsh` 命中 `#3` 的 `kPendingRead(dsh)`，必然发射 `UAV(dsh)`）；
    3. 去重合并发射单次 batched `ResourceBarrier(n, uav_bars)`，并对已 flush 资源**同时清零 `kPendingRead` 与 `kPendingWrite`**；
    4. **有界溢出降级（永不静默丢跟踪）**：向表内新增资源时若已满 `64` 项，立即发射保守全局 `UAV(nullptr)` barrier、清空整张表，再记录本次访问；
    5. Dispatch 录制后：将 `reads` 置 `|= kPendingRead`，将 `writes` 置 `|= kPendingWrite`。
  - **与 Tier 2 `TransitionBarrier` 联动**：`transition_batch()` 对任意 Texture2D 发射 `TRANSITION` 时自动清除该资源的 `kPendingRead | kPendingWrite`（零双 flush）。
  - **`unbind()` 帧末统一保守收口（1 行彻底堵死同 CL 连续多帧 `ohr`/`dsh` 跨帧 WAR 与宿主交互漏洞！）**：
    - `unbind()`（即每次 `evaluate()` 结尾）只要 `AccessTracker` 非空（存在任何 `kPendingRead` 或 `kPendingWrite`），统一发射 **1 次保守全局 `D3D12_RESOURCE_BARRIER_TYPE_UAV(pResource = nullptr)`**，然后清空 `AccessTracker`！（不再只 flush `kPendingWrite`！）
    - 效果：在**同一命令队列 / 同一命令列表（same-queue / same-command-list）**执行域内，即使同一 CL 内连续调用多次 `evaluate()`（如帧 1 末尾 `#17 rrl_down` 留下 `kPendingRead(ohr)`，紧接着帧 2 `#16 rrl_post` 覆写 `ohr`），帧 1 `unbind()` 的单次全局 `UAV(nullptr)` 也 100% 保证全部跨帧 RAW/WAR/WAW（`ohr`, `dsh`, `ih`, `mvd`, `hid`, `expo2`, `output`）与同队列上任意宿主游戏插入 pass 安全无竞争，且零跨帧状态泄漏（跨队列同步仍由调用方通过 D3D12 Fence 负责）。
- 额外收益：跳过 `ModelRrl` 的死 `ingest(fr.exposure)`；`!direct_in` 时并发录制 3 路独立 `osr_ingest` 后统一 barrier。

---

## 5. Tier 2 实施计划（`Texture2D` + 硬件线性采样器，4 个独立门控子步骤）

### T2-a：PAL ELF + D3D12 硬件线性采样器 Spike（硬性前置门控）
- 新增 `runtime/shaders/osr_scheck_tv.comp`，**同步登记到 `runtime/CMakeLists.txt` AND `asi/build/build_shaders.py` (`collect_specs()`)**；
- `vkc.cpp` 新增 `p_->lin_clamp_sampler`、`p_->vset_tex`、`p_->vlayout_tex`（保留 `p_->vlayout` 原样）；`gpu.hpp`/`d3d12.cpp` 扩 `kViews = 24`、`tex_views_kernel()` 识别 `*_tv`/`*_tbv`；`runtime.cpp` 新增 `check_sampler_views()`。
- 门禁：`llvm-objdump-21` 确认 `image_sample_lz` + 内联 `S#` + `.user_data_reg_map <= 65`；RX 9070 XT + D3D12 Debug Layer 0 error/warning，三格式亚像素采样误差 `< 1e-3`。

### T2-b：迁移 `ih0/ih1`、`dsh`、`mvd0/mvd1`、`mvn` 为 `Texture2D` + 硬件线性采样器

#### 1. 预处理器宏清查与 `*_tbv` 零 `-DVIN` 规范（经 `glslangValidator -E` 实证）
- **实证结果**：`rrl_feat.comp:36`、`rrl_post.comp:152,370,514`、`rrl_expo.comp:69`、`rrl_down.comp:153,242` 均使用 **`#ifdef VIN`**（而非 `#if VIN`）。实测 `glslangValidator -E -DVIEWS=1 -DVIN=0 rrl_feat.comp` **仍会生成 7 处 `texelFetch(rrl_views[0..2])`**，导致 `direct_in=false` 时读取未绑定描述符崩溃！
- **全仓 RRLite 宏规范**：
  - Presence-only (`#ifdef` —— **严禁传 `=0`，关闭时必须省略**)：`VIN`, `VOUT`, `VIEWS`, `FAST`, `RRL_LDR`, `FEAT_E8`, `HEADM`, `HEAD_V2`, `RRL_H8`, `FP8`, `RRL_TLAY`, `RRL_FP8`, `IN_C32X`, `NOK80`, `UPFUSE`, `NOCL`, `RRL_DOWN_UNROLL`。
  - Value-tested (`#if`)：`RRL_BL_MODEL`, `RRL_POST_HOIST`, `RRL_DOWN_HOIST`, `RRL_CR_DIRECT`, `RRL_SPLAT_LOOP`, `RRL_MUL24`, `RRL_CR_FMA`, `MFUSE`。
  - **新增 `TEX_HIST` 规则**：着色器内防御性写作 `#if defined(TEX_HIST) && TEX_HIST != 0`，且在 **`runtime/CMakeLists.txt` AND `asi/build/build_shaders.py`**（含 `--gfx11`）中：
    - `*_tv`（`direct_in=true`）传 `VIEWS=1 VIN=1 TEX_HIST=1`；
    - **`*_tbv`（`direct_in=false`）传 `VIEWS=1 TEX_HIST=1`（严格省略 `VIN`！）**，并增加 CI 预处理断言：`glslangValidator -E` 对全部 `*_tbv` 变体输出中 `rrl_views[0]` / `rrl_views[1]` / `rrl_views[2]` 出现次数必须为 **0**！

#### 2. `RrlFrame` 零冲突扩展块 `RrlTexX`（经 `spirv-dis` 实证）
- **现有布局实证 (`spirv-dis` `rrl_post3_b0x_v.spv` / `rrl_downx_io_v.spv` + `model_rrl.cpp:931-944`)**：
  - `RrlFrame`：`0 .. 348`（末字段 `morg` 在 `340..348`）；
  - `RrlDownX` (`rrl_down.comp:140`)：**`frame + 352`**（`vec2 ascale`, `352..360`）；
  - `RrlPostX` (`rrl_post.comp:126`)：**`frame + 360`**（`vec2 pscale` `360..368`, `vec2 pinv` `368..376`）。
- **强制规范**：**严禁向 `RrlFrame` 结构体末尾追加字段**（否则 `348`/`356` 将直接与 `RrlDownX (352)` / `RrlPostX (360)` 碰撞！）。统一遵循 OpenSR 既有扩展块模式，在 `rrl_frame.glsl` 中声明独立扩展块：
  ```glsl
  layout(buffer_reference, scalar, buffer_reference_align = 8) buffer RrlTexX {
      vec2 inv_max_render;  // frame + 376 (8 bytes: 376..384)
      vec2 inv_internal;    // frame + 384 (8 bytes: 384..392)
  };
  #define RTX RrlTexX(rrl_push.frame + 376ul)
  ```
  Host 端 `model_rrl.cpp` 用 `constexpr uint32_t kOffTexInvMaxR = 376, kOffTexInvInt = 384;` + `static_assert(kOffTexInvInt + 8 <= 512)` 写入，并用 `spirv-dis` 核验 `OpMemberDecorate %RrlTexX 0 Offset 0` / `1 Offset 8`，保证字节级精确零冲突。

#### 3. `ModelRrl::create()` 严格初始化顺序与 `c.B(...)` 安全清查
- **源码依赖实证 (`model_rrl.cpp:667-835`)**：`feat8` 与 `l8` 依赖 `fp8`、`tlay_probe(c)`（冷启时会临时分配 GPU probe 缓冲并提交 `own` 列表）与 `fx`（`667-707`）；而现行代码在 `765-767` 分配全部 buffer、在 `774-807` 存在 **28 处 `c.B(...)` 无条件 `std::map::at()` 查询**，直到 `825` 才解析 `blf`！
- **重构后的严格 5 步 `ModelRrl::create()` 顺序（完整保留 `tlay_probe()` 依赖链）**：
  1. **Step 1（能力探测、HDR/LDR 判定与权重准备，保持既有依赖不变）**：先完成 `is_ldr = !(c.flags & OSR_CREATE_HDR)`、`ldr`、`fp8`、`tlay_probe(c)`、`fx`、`h8`、`hm`、`l8`、`featx`、`feat8`（验证依赖 `!is_ldr`，见 `model_rrl.cpp:819-831`）判定与共享权重上传；
  2. **Step 2（历史路径策略决议，严格先于 6 个历史资源分配）**：解析 `blf` (`HistoryFilter`)、`opt_no_texhist` (`env_flag_on("OSR_RRL_NO_TEXHIST")`)，并确定最终不变标志 `use_tex_hist = c.tex_hist_ok && !opt_no_texhist && (blf == "_b0")`；
  3. **Step 3（互斥资源分配）**：
     - 保留为线性 buffer 的资源照常 `c.mk(...)`（`expo2`, `lum`, `mve`, `hid0`, `hid1`, `ajab`, `mvec`, `hidp`, `aniso`, `ohr`, `feat`, 全部 U-Net 激活）；
     - 6 个迁移资源严格互斥分配：`if (use_tex_hist)` 仅创建 `tex_ih[0..1]` (`Wi x Hi, RGBA16F`)、`tex_dsh` (`Wd x Hd, R10G10B10A2_UNORM`)、`tex_mvd[0..1]` (`mw x mh, R16G16_FLOAT`)、`tex_mvn` (`mw x mh, R16G16_FLOAT`)；`else` 才 `c.mk(...)` 对应 6 个线性 buffer；
  4. **Step 4（零异常地址缓存）**：全部 6 个迁移名称（`mvd0`, `mvd1`, `mvn`, `dsh`, `ih0`, `ih1`）改用已有 `addr_opt(...)`（`use_tex_hist ? 0 : c.B(...).addr`），通查 `model_rrl.cpp` 全部 28 处 `c.B(...)` 调用点确保 `use_tex_hist == true` 时零 `std::out_of_range`；
  5. **Step 5（一致性 Kernel 加载与日志）**：使用同一个 `use_tex_hist`、`blf`、`feat8` 加载 `*_tv`/`*_tbv` 或 `*_v` 核，并输出明确日志 `RRLite history: Texture2D + HW sampler (ih=RGBA16F, dsh=R10G10B10A2, mv=RG16F)` 或 `buffer fallback (<reason>)`。

#### 4. 精确 VRAM 账本（4K Perf `1920x1080 -> 3840x2160`）
6 个迁移资源像素净载荷 = `149.30*2 (ih) + 18.66 (dsh) + 8.29*3 (mvd0/1, mvn)` = **`342.13 MB` (`326.28 MiB`)**：

| 方案 | 6 个迁移资源显存占用 | 相对 `b77d3b0` 净变化 | 说明 |
|---|---:|---:|---|
| **基线 `b77d3b0`（线性 buffer）** | `342.13 MB` (`326.28 MiB`) | `0 MB` | `model_rrl.cpp:765-767` |
| **T2-b 原位纹理替换（采用）** | **`~345 ~ 356 MB`** | **`~0 MB` 像素净变化**（含 2D tile 对齐/DCC 约 `+3 ~ +14 MB`） | 互斥分配；`QueryVideoMemoryInfo` 门禁 `<= +24 MB` |
| **双份保留（禁止）** | `~684 ~ 698 MB` | `+342 ~ +356 MB` | 明确禁止 |

### T2-c（可选、画质门控）：`ih0/ih1` `R9G9B9E5_SHAREDEXP` 实验
- 仅 HDR 且 `c.rgb9e5_uav_ok` 且显式开关启用时评估；门禁 60 帧平移（含高饱和色 `(1.5, 0.01, 0.01)` + 暗部渐变）PSNR `>= 42.0 dB` 且无色带，否则不合入。

### T2-d：`rrl_down` Wave64 后微调（保持与 `rrl_post` 独立）
- 仅评估 `s_in` LDS 压缩（`uint` 打包 `3,136 B` 替代 `f16vec4` `6,272 B`），仅实测更快且 `SPILL == 0` 才合入。

---

## 6. 逐步骤验证、构建一致性、Oracle 与回退门禁

### 6.1 双轨正确性与画质门禁（单步无损 vs 累计画质严格分离）
- **门禁 A（单步相对紧邻前驱提交）**：无损步骤（`T1-1`, `T1-2`, `T1-3a`, `T1-4`, `T2-d`）相对紧邻前驱 **比特一致或 PSNR >= 65.0 dB**、`max_abs_err <= 1e-4`、`nonfinite == 0`。
- **门禁 B（累计相对 `b77d3b0` 金标准）**：`T1-3b >= 50.0 dB`、`T2-b >= 45.0 dB`、`T2-c >= 42.0 dB`、`nonfinite == 0`。
- **必测场景全矩阵**：
  1. Preset `K / L / M`；`Fast=1/0`；`HistoryFilter=0/1`；`HDR / LDR`；
  2. **常量曝光 (`e == ep`) 与跳变曝光 (`e != ep`) 实证用例**：因为 `rrl_expo` 从输入 `color` 亮度计算 `expo2`（而非读取 `fr.exposure`），测试必须在连续非 reset HDR 帧中构造：
     - 常量亮度序列 -> **回读 `expo2[cur]` 与 `expo2[prv]` 显式断言 `e == ep`**（确证命中 `rrl_feat.comp:256` 快路径）；
     - 阶跃亮度序列（输入色彩亮度突增 4× / 突降 0.25×）-> **回读 `expo2[cur]` 与 `expo2[prv]` 显式断言 `e != ep`**（确证命中 `rrl_feat.comp:273-286` 跳变路径，专门防范 `/1023` 二次归一化回归！）；
  3. **Copy-Input (`direct_in=false`) 专项用例**：传入 `DXGI_FORMAT_R8G8B8A8_UNORM` 颜色或 `D24_UNORM_S8_UINT` 深度（强制 `direct_in=false`），**强断言日志确认 `*_tbv` (`Texture2D + HW sampler`) 保持激活且 0 报错**；
  4. **奇数 HDR (`641x361 -> 1283x721`) 右边界专项校验**：在 T1-3a 中对输出与中间 `aniso/ajab/mvec/hid_cur` 的**最右列 (`x = rw - 1 = 640`) 与下一行首像素 (`x = 0, y + 1`)** 做 100% 比特级比对，确证 `2 * Xi + 1 < rw` 守卫无越界读/写；
  5. **动态 DRS 无 reset 切换序列** (`1920x1080 -> 1440x810 -> 1280x720 -> 1600x900 -> 1920x1080`)：单独断言边界 4px 区域 PSNR `>= 45.0 dB`；
  6. **同 CL 连续 2 帧录制同步校验**：在同一 CommandList 内连续录制 2 次 `evaluate()`（开启 D3D12 Debug Layer），核验帧 1 `unbind()` 发射全局 `UAV(nullptr)` barrier 后帧 2 才覆写 `ohr` / `dsh`，且 2 帧输出与单帧独立提交比特一致、Debug Layer 0 报错；
  7. 输出格式：`RGBA16F`、`R9G9B9E5` (typed UAV + 软件 `pack_rgb9e5`)、`R11G11B10F`、`RGBA8`；极端输入 `-0.5` / `50000.0` / `NaN`。

### 6.2 环境变量规范、构建清单一致与静态/运行时门禁
1. **统一布尔环境变量解析与独立 `OSR_DIRECT=0` 验证项**：
   - 引入 `env_flag_on(const char* name)`（仅非空且 `strcmp(v, "0") != 0` 为真），替换本轮新增及触及的 `getenv != nullptr` 开关；测试矩阵对普通开关统一使用 `unset` vs `1`，且每格强制断言日志中记录的实际 kernel 名、wave 大小与 history 模式。
   - **独立 `OSR_DIRECT=0` 验收行（核对 `runtime.cpp:236` 仅在显式等于 `"0"` 时关闭 views）**：单独验证 `OSR_DIRECT=0` 下**游戏输入/输出与内部历史同时回退纯 buffer 路径**（日志断言 `views: copies`、`direct_in=0, direct_out=0, use_tex_hist=0`），与 §6.1 第 3 项的 `RGBA8`/`D24` copy-input 用例（`direct_in=0, use_tex_hist=1` 走 `*_tbv`）严格区分验收。
2. **双构建清单 parity + 预处理检查 + clean staging 门禁**：
   - 任何增删 shader 必须同步修改 **`runtime/CMakeLists.txt` AND `asi/build/build_shaders.py`**（含 `--gfx11` / `OSR_GFX11=ON`），并由自动化脚本断言两清单 `.spv` 集合 100% 一致；
   - `glslangValidator -E` 断言全部 `*_tbv` 零引用 `rrl_views[0..2]`；`spirv-dis` 断言 `RrlTexX` 偏移为 `0 / 8`（对应 `frame + 376 / 384`）；
   - Clean staging 目录冷启动 `opensr-amd.asi` + 空缓存下强断言日志命中 `Texture2D + HW sampler`（零静默回退）。
3. **D3D12 Debug Layer (`0 Error / 0 Warning`)** + `llvm-objdump-21` **`SPILL == 0`** + `QueryVideoMemoryInfo` 显存增量 `<= +24 MB`。

### 6.3 性能验收门禁（基于满频 `BATCH = 8 <= kSlots` 括号 A-B-A 基线重新校准）
- **测速规则**：`flock /tmp/openrr-gpu.lock`、`C:\Temp\opensr-opt-...`、`cmd.exe /d /c "..." < /dev/null`、退出清理；严格 `BATCH = 8 <= D3dGpu::kSlots`、每批等 fence；双上下文预热常驻，**所有 `api.Evaluate(...)` / `Create` 返回值必须显式检查，任何单帧评估失败立即中止并作废整组测速结果**；**每组括号 `A1 -> B -> A2` 必须满足 `drift_p10 <= 2.0%`**，并列报告 `p10` 与 `med`。
- **Tier 1 合计验收线 (`p10`, 对照 Rev 5 满频基线)**：
  - 4K Perf 2x：`M_fast 3.17 -> <= 2.95 ms` (`-0.22+ ms`)；`L_fast 4.45 -> <= 4.10 ms` (`-0.35+ ms`)
  - 4K UPerf 3x：`M_fast 2.04 -> <= 1.88 ms`；1440p Perf 2x：`1.45 -> <= 1.33 ms`；1080p Qual 1.5x：`1.25 -> <= 1.14 ms`
- **Tier 1 + Tier 2 合计验收线 (`p10`)**：
  - 4K Perf 2x：`M_fast 3.17 -> <= 2.30 ms`（`-27%+`，追平 Preset K `2.29 ms`）；`L_fast 4.45 -> <= 3.55 ms`
  - 4K UPerf 3x：`M_fast 2.04 -> <= 1.35 ms`（`-34%+`，大幅领先 Preset K `2.25 ms`）
  - 1440p Perf 2x：`M_fast 1.45 -> <= 1.05 ms`（反超 Preset K `1.10 ms`）；1080p Qual 1.5x：`1.25 -> <= 0.95 ms`

---

## 7. 延迟附录：Tier 3（U-Net `blk128` / `blk96` 深度计算内核重写，不纳入首轮）

> **范围界定**：Tier 3 涉及合作矩阵调度重写与高寄存器压力微调，明确排除在首轮 Tier 1+2 之外。

1. **瓶颈现状（4K Perf 2x 共 `1.157 ms`，Tier 1+2 后占比将升至 ~50%）**：
   - `6x rrl_blk128_0[m]f8txf`（`682 us`）：`spirv-dis` 实证其已采用 **`LocalSize 128 1 1`（4 个 Wave32/WG, `RRL_WPG=4`）**，但 **`LDS = 0`**，导致同一个 WG 内的 4 个 wave 各自独立从 L1/L2 重载全部 `176 KB` 权重（6 层合计 `2.15 GB` 权重读，FP8 WMMA 利用率仅 ~22%）。
   - `rrl_blk96_{0m,2}f8txf`（`475 us`）：`VGPR=196~202, OCC=7, LDS=0`。
2. **候选方案与风险**：
   - **3A (`tube128` `NW=2`)**：单窗口已占 190+ VGPR，易 spill 负优化；
   - **3B（在 `blk128` 现有 `LocalSize 128 1 1` / 4-wave WG 内引入 LDS 权重共享）**：保持现有 4-wave/WG 几何不变，将实验变量严格限定为「4 个 wave 协作把 `W1/W2/QKV` 权重 tile 搬入 `16~32 KB` LDS 后共享执行 WMMA」（权重 L2 带宽降为 1/4，预计可再省 `0.25~0.45 ms`）；风险在于需重写 `main_xf` 与 `barrier()` 流水线并校验 `OCC`；
   - **3C（`blk96` 压 VGPR `<= 160` 提 `OCC 7 -> 9`）**：重排 `attn_xf2` 生命周期或暂存 LDS。
3. **启动条件**：仅当 Tier 1+2 全量落地验收后仍需进一步压缩 M 延迟时，再以离线回放裁判单核逐层迭代。

---

## 8. 实测收官记录与后续观察项（`e4f3928` 实游验证基线）

### 8.1 已合入基线（`e4f3928`）
- **合入范围**：
  - **Tier 1**：`T1-1`（RDNA4 `post`/`down` 默认 Wave64）、`T1-2`（`MFUSE=2` 双窗融合 `stage_xf2` + `c=2` 半宽权重加载 + 24B 连续 `FEAT_E8` 步长）、`T1-3a`（`HEADM` 偶奇像素去重，`SPILL=0` 比特一致）、`T1-4`（内联 64 槽 `AccessTracker`、跳过无效曝光 ingest、`!direct_in` 批量化）。
  - **Tier 2**：`T2-a`（PAL ELF 不可变 linear-clamp sampler + `osr_scheck_tv` LUID 缓存自检 `hw_sampler=ok`）、`T2-b`（`blf == "_b0"` 门控下的 `Texture2D` + 硬件线性采样：`ih0/ih1` `RGBA16F`、`dsh` `R10G10B10A2_UNORM` RTX 14-bit 量化对齐、`mvd0/mvd1`/`mvn` `RG16F`；`HistoryFilter=1` 走 RTX 实测软件滤波保持无损）、`T2-d`（`rrl_down.comp` 6B/texel LDS，`10,240 -> 7,680 B`，8 WG/CU 比特一致）。
  - **审阅收口（`018b58c` + `e4f3928`）**：`HistoryFilter=1` 门控与 26 个死 SPV 清理、默认双架构构建与产物完整性检查（`shaders/` + `shaders-gfx11/` + `rdna3.txt` + `aco.txt`）、`osr::accum_finite_abs_err()` 与 `osr::half_to_float()`（正确解码 FP16 `NaN`/`±Inf`/subnormal）、`osr::env_flag_on()`（Windows 以 `GetEnvironmentVariableA` 为唯一真源）、`build_shaders.py --prune` 显式清理开关。
- **实测收益（RX 9070 XT 括号 A-B-A 对照 `b77d3b0` 基线，`p10 / med`）**：
  - `4K_Perf_M_fast`：`2.882 / 2.914 ms`（**`-12.2%`**）
  - `4K_UPerf_M_fast`：`1.758 / 1.774 ms`（**`-16.8%`**）
  - `4K_Perf_L_fast`：`4.166 / 4.222 ms`（**`-9.0%`**）
  - `4K_Perf_M_rtxf`（`HistoryFilter=1`）：`4.496 / 4.567 ms`（**`-6.7%`**，Oracle **`999.00 dB`** 比特一致）
  - `1440p_Perf_M_fast`：`1.323 / 1.342 ms`（**`-10.7%`**）；`1080p_Qual_M_fast`：`1.170 / 1.191 ms`（**`-8.6%`**）
- **质量与门禁验证**：`test_opensr_units.exe` **30/30 PASS**、`test_stage_b.exe --debug` **33/33 PASS**、14 项 Oracle 全绿、**395/395** 双架构 SPV（223 RDNA4 + 172 RDNA3）全过 `spirv-val --target-env vulkan1.3 --scalar-block-layout`、D3D12 Debug Layer **0 Errors / 0 Corruptions**。

### 8.2 明确止损未合入项（避免日后重复踩坑）
1. **`T1-3b`（`f16vec2` Horner）**：任何 FP16 舍入均在 `M_ldr` 时域反馈下击穿 `50 dB` 门槛（实测 `49.22–49.38 dB`），已放弃。
2. **`T2-c`（`R9G9B9E5` `ih0/ih1`）**：仅省 `-0.015 ms (-0.5%)`，却在 HDR 高动态范围损失 `-12 dB`，收益精度比不划算，已放弃。
3. **`T1-2` 32B 对齐步长**：在 `rrl_feat` 引入 `+0.174 ms` L2 RFO 退步，已回退为 24B 连续步长。
4. **`Tier 3A blk128`（`E4` 8 KB 4-wave 协作 LDS 权重共享）**：在 `1920x1080` 渲染（4K Perf M/L）省 `59 / 58 us (-2.1% / -1.4%)` 且 14/14 Oracle 比特一致；但在 `1280x720` 渲染（1080p Qual / 4K UPerf）网格仅 `240–252 WGs`（`3.75–3.94 WGs/CU`，单波 WG），无多余 WG 掩盖 `s_barrier` 并触发约 60% 帧 `+21 us` 尾延迟，导致 `1080p_Qual_M_fast` 退步 `+60 / +88 us (+4.7%)`，按硬止损线干净回退，不引入双 SPV 动态切换复杂度。
5. **`Tier 3B blk96`**：`gfx1201` PAL ELF 检查显示其已用 `NW=2` 无 barrier（`VGPR=196/202, 7 w/S`，网格 `1,800–4,209 WGs`），进一步优化上限估算仅 `15–35 us (0.5–1.2%)`，本轮不展开。

### 8.3 待实游验证后再决策的 CPU 侧候选（诊断先行，不提前盲改）
- **观察位置**：`runtime/src/model_rrl.cpp:1091-1101`（纹理历史路径每帧重写 5 个 SRV + 4 个 UAV）与 `runtime/src/runtime.cpp:763`（`D3dGpu::kSlots = 8` 环缓冲，各槽位帧奇偶性 `slot % 2` 固定）。
- **候选思路**：内部历史 `Texture2D`（`tex_ih[0/1]`、`tex_dsh`、`tex_mvd[0/1]`、`tex_mvn`）在 `create()` 阶段一次性分配，理论上可在创建阶段按奇偶性为 8 个环缓冲槽位预写固定描述符，减少每帧 `Evaluate()` 的 CPU 描述符写入开销（若实施须严格校验 reset、上下文重建、DRS 与槽位边界一致性）。
- **触发门槛**：**严格遵循「诊断先行」原则**，当前不提前修改；仅在实游帧时间采集与渲染线程 CPU 剖析中确证 `Evaluate()` 存在可见 CPU 录制开销或长帧毛刺时再立项验证。

### 8.4 实游验收关注清单
- **DRS 动态分辨率切换**：核验无 reset 连续切分辨率下画面边缘、运动矢量与显存稳定性（无撕裂、无边界闪烁、无泄漏）。
- **快速转镜头 GPU 长帧**：关注高速相机旋转/大面积遮挡解除时的 p99 帧时间与拖影/鬼影表现。
- **`Evaluate()` 渲染线程耗时**：在实游高帧率场景下采样渲染线程 CPU 耗时，作为 §8.3 候选的客观触发依据。
- **`HistoryFilter` 切换与退游稳定性**：验证热切换 `HistoryFilter=0/1`、场景加载重建与退出游戏全程零崩溃、零悬挂资源、零 D3D12 报错。
