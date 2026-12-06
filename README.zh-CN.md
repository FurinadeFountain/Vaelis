<p align="center">
  <img src="Assets/icon/Vaelis-1024.png" width="112" height="112" alt="Vaelis 应用图标" />
</p>

<h1 align="center">Vaelis</h1>

<p align="center">
  <strong>把高性能 Mac 与 5K / 120 Hz XDR 显示器，变成 PS5 / Switch / Xbox 的超低延迟原生 4K 游戏屏。</strong>
</p>

<p align="center">
  <a href="README.md">English</a> | <strong>简体中文</strong>
</p>

<p align="center">
  Apple Silicon（<code>arm64</code>）&nbsp;·&nbsp; macOS 27+ 与 Metal 4 &nbsp;·&nbsp; ANE + GPU 异构 4K 插帧 &nbsp;·&nbsp; MIT 开源协议
</p>

---

## 为什么做 Vaelis

在 macOS 上通过 USB HDMI 采集卡将 PS5、Switch 或 Xbox 接入 5K 高刷屏幕，常见方案存在两类明显限制：

- **清晰度与延迟难以兼得**：基于系统 `VTFrameProcessor` 的采集软件将插帧分辨率限制在 **1080p**，在 5K 屏幕上观感偏糊；而用分块拼接（tiling）绕过分辨率上限，则会引入 **70–90 ms 额外延迟**与块边界接缝。
- **高素质 XDR 屏幕只能显示 SDR**：绝大多数 USB HDMI 采集卡在 macOS 下不支持 HDR 采集，仅输出 **8-bit SDR** 信号。即便接入 Studio Display XDR 或 MacBook Pro Liquid Retina XDR 这类高亮度屏幕，常规采集软件也只能呈现 SDR 亮度，屏幕的高光动态余量得不到利用。

**Vaelis** 是一款面向高性能 Apple Silicon 与 5K / XDR 高刷显示器的开源原生采集与插帧应用，聚焦**原生 4K 锐度、低延迟高帧率与 XDR 高光映射**：

- **原生 4K 像素锐度**：先在低分辨率网格上用 RIFE v4.26 估计光流，再将光流上采样，直接在**原分辨率 `3840×2160` Metal 4 纹理**上执行像素形变（Warp）、遮挡融合与 HUD 保护。静止画面与细节保持原生 4K 分辨率，不经过 1080p 降采样再放大。
- **ANE + Metal 4 异构协同引擎**：将 RIFE v4.26 的 117/117 卷积算子拆分为六个 Core ML 子图，交由 Apple 神经网络引擎（ANE）执行，让 GPU 专注于轻量特征采样、原生 4K Warp 与 5K FP16 显示渲染。
- **SDR 到 XDR 逆色调映射（标定 EDR 自动 HDR）**：16-bit FP16 扩展动态范围管线实时读取当前 XDR 屏幕可用高光余量，在保持暗部、中灰与肤色稳定的前提下，将阳光、霓虹、火焰与高光反射平滑映射到 XDR 峰值亮度区间，显著提升画面层次与通透感。
- **5K 一步直出与显式可控的管线**：通过 `Lanczos3-AR` 或 `MTLFXSpatialScaler` 一步缩放至窗口物理像素（最高 `5120×2880`）。分辨率、USB 传输模式、缩放路径与丢帧统计均按用户配置运行，并在设置面板、HUD 与日志中实时呈现。

| 方案类型 | 插帧分辨率策略 | 架构额外延迟与伪影 | 5K 屏幕清晰度 | XDR 屏幕动态范围 |
|---|---|---|---|---|
| 系统 `VTFrameProcessor` 采集软件（ConsoleLink / Kadr 等） | 上限 1080p | 低 | 在 5K 屏幕上偏糊，4K 细节经 1080p 降采样 | 仅输出 SDR |
| `VideoToolbox` 分块拼接方案 | 4 块 / 9 块拼接（最高约 3200×1800） | 约 70–90 ms 高延迟，易出拼接缝 | 高于 1080p，但边界接缝影响观感 | 仅输出 SDR |
| **Vaelis（ANE + Metal 4 异构）** | **低分辨率光流 + 原生 4K Metal 像素形变** | **单 Pass 原生形变，无分块拼接** | **原生 4K 锐度 + 5K FP16 一步直出** | **经标定的 FP16 SDR → XDR 逆色调映射** |

---

## 专为高性能硬件打造

实时执行 **4K 原分辨率光流形变 + 5K FP16 显示合成**（尤其是 **4K 60→120 FPS** 需在每 16.67 ms 输入周期内输出两帧 5K 画面），依赖高内存带宽与充裕的 GPU / ANE 算力。Vaelis 针对不同层级的 Apple Silicon 提供了对应的硬件预设：

### 硬件档位与预设建议

| 硬件层级 | 推荐预设 | 定位与适用能力 |
|---|---|---|
| **M 系列 Pro / Max / Ultra**<br>*（200–800 GB/s 统一内存带宽，16–80 核 GPU）* | **Pro / Max / Ultra — 4K 插帧**<br>*（默认 `ane-hybrid` + `0.375×` 光流）* | 主力设计目标，面向 **4K 30→60/90/120** 与 **4K 60→120** 原生形变直出 5K / 120 Hz 显示器。下文 4K 实测基于 **Apple M4 Max**（40 核 GPU）、**Studio Display XDR** 与 **AVerMedia Live Gamer ULTRA 2.1（GC553G2）**。 |
| **均衡高刷档** | **高帧率 — 1440p 插帧** | 采用 `2560×1440` 无损 Raw `420v` 采集与专属 1440p 模型，在不开启 MJPEG 压缩的前提下实现高刷 120 Hz 节拍。 |
| **基础版 M1 / M2 / M3 / M4**<br>*（7–10 核 GPU，约 100–120 GB/s）* | **轻量模式 — 1080p** | 基础版芯片的推荐起始预设（1080p Raw 直通）；受限于内存带宽与 GPU 核心数，更适合 1080p 直通或较低分辨率配置。 |
| **低延迟优先场景**<br>*（格斗 / 音游 / 竞技 FPS）* | **4K 零延迟直通** | 关闭光流与插帧缓冲，保留零拷贝 4K 采集、5K 缩放、可选 EDR 与低延迟音频直通。 |

### 平台与采集范围说明

- **仅支持 Apple Silicon 原生**：采用纯 `arm64` Swift、Metal 4、Core ML、AVFoundation 与 CoreAudio，要求 **macOS 27+**，无 Rosetta 2、Electron 或第三方运行库依赖。
- **8-bit SDR 采集与 EDR 映射**：macOS 下的 UVC 采集卡（含实测 GC553G2）提供 **8-bit SDR（`420v` / `yuvs`）** 信号；软件内的 **EDR 自动 HDR** 对该 SDR 输入执行标定的**逆色调映射（Inverse Tone Mapping）**，用于在兼容 XDR 屏幕上扩展高光动态范围。
- **GC553G2 4K60 传输模式差异**：在 10 Gbps USB 连接下，GC553G2 的无损 Raw 与系统解码 Motion JPEG 均声明为 `3840×2160 @ 60 Hz (420v)`。实机测得 4K Raw 实际采入约 **37–38 FPS**，而选择 **`MJPEG / dmb1`** 可稳定达到 **60.0 FPS**（有损压缩，搭配 Vaelis 内置 GPU MJPEG 还原算法可大幅减轻色度锯齿与色带）。两种模式可在「设置 → 采集」中按需手动切换。

---

## 核心体验亮点

### 1. ANE + Metal 4 异构 4K 插帧与抗果冻保护
- **自动帧率节拍识别**：自动区分 60 Hz 信号里封装的 30 FPS 游戏（`A, A, B, B`）、120 Hz 信号里的 40 FPS 模式以及原生 60 FPS 游戏（`A, B, C, D`），支持 **2× / 3× / 4×** 倍帧（30→60/90/120、40→120、60→120）。
- **多尺度异构模型**：内置 `0.33×`（1280×720）、`0.375×`（1440×810，新建 4K 预设默认）与 `0.50×`（1920×1080，适合 30 FPS 游戏保留更多运动细节）三档 ANE 拆分模型，同时保留 Core ML GPU 与 Metal 4 ML 后端切换。
- **轮廓防果冻与 HUD 静态保护**：融合**光度轮廓吸附（Photometric Silhouette Snapping）**（压低运动边缘锯齿与闪烁）、**AFMF 风格快速甩镜退避**（镜头急转时短暂直出原帧）、**切镜直通**（检测到镜头切换时跳过跨帧混合）以及**双层 HUD 静态保护**（内置动作 RPG / 开放世界 / 射击遮罩预设、预览内 `⌘⇧H` 可视化框选编辑器、像素级自动静态文字与血条锁定）。

### 2. 5K 一步直达缩放、MJPEG 画质还原与 XDR 标定 EDR
- **单 Pass 采集解码还原**：在 Metal 4 采集转码单 Pass 内完成亮度引导 4:2:0 色度边缘重建、自适应 8×8 DCT 去块、边缘保护去色带与可选 Bayer 去抖动，以 FP16 精度减轻 8-bit 量化色带。
- **5K 直出缩放器**：默认采用 **Lanczos3-AR + 15% 纯亮度防振铃锐化**（PS5 4K60 片段 5K 评测达 **99.96 VMAF-NEG**），也可随时一键切换 **MetalFX Spatial Scaler**。
- **实测标定的 EDR 自动 HDR**：以 `knee = 0.70` 保持暗部与中灰肤色稳定，利用 Rec.709 亮度与最大通道混合高光键自然抬升白光与霓虹特效，动态匹配当前 `NSScreen` 可用 EDR 余量；内置 Studio Display XDR 标定预设（**暗室忠实 1.6× / 0%**、**XDR 均衡 2.0× / 0%**、**鲜艳高光 2.5× / 12%**）与 **5K 四分区实时校准图卡**（建议将 XDR 系统亮度调至 50%–75% 以保留充裕高光余量）。

### 3. 无锁 CoreAudio 低延迟直通与声画自动同步
- **实时无锁音频管线**：基于 AUHAL 与无锁 SPSC 环形缓冲，内置 4 点三次 Hermite 重采样与阻尼 PI 时钟漂移伺服（±100 ppm 漂移下稳态误差 `≤ 0.021 ms`，零欠载/溢出），支持采集卡与输出设备热插拔恢复。
- **默认纯净声道 1–2 直出**：GC553G2 等 4 声道采集卡的主机 HDMI 立体声位于**声道 1–2**，声道 3–4 为机身 3.5 mm 派对语音 / AUX 辅助输入。默认自动模式直接以 **0 dB 原幅输出声道 1–2**，避免空置声道 3–4 造成 −6 dB 电平衰减或引入模拟底噪；接了 3.5 mm 语音线时可随时手动开启「4 声道混音为立体声」。
- **声画自动对齐**：根据当前插帧节拍与平滑后的管线耗时自动对齐音频延迟，并支持毫秒级手动微调。

### 4. 原生 macOS 游玩细节
- 支持实时 **原画 \| Vaelis 增强** 分屏对比（`/` 键开关、拖拽分割线）、固定刷新率或 **48–120 Hz 自适应 VRR** 节拍、静置光标自动隐藏、游玩期间防止屏幕与系统休眠、按游戏保存与切换**独立配置档**、右上角实时性能 HUD（`H`）、**5K SDR / 10-bit PQ HDR 截图**（`⌘S`）以及硬件 **HEVC Main10 录屏**（`⌘⇧V`）。

---

## M4 Max 实测摘要

**ANE + Metal 4 异构引擎 Release 离屏基准**（Apple M4 Max 40 核 GPU，macOS 27.3，3840×2160 合成输入 → 原生 4K Warp → 5120×2880 离屏 MetalFX，预热 4 对后连测 60 对）：

| 模式 | 光流尺度 | 光流耗时 p50 / p95 | 原生 4K Warp p95 | 离屏吞吐 FPS | 丢帧 |
|---|---|---:|---:|---:|---:|
| **4K 60→120** | `0.33×`（1280×720） | 8.79 / 10.94 ms | 0.71 ms | **120.02** | **0** |
| **4K 60→120** *（默认）* | `0.375×`（1440×810） | 11.12 / 11.51 ms | 0.39 ms | **121.16** | **0** |
| **4K 30→60** | `0.50×`（1920×1080） | 17.86 / 21.83 ms | 0.85 ms | **59.73** | **0** |
| **4K 30→120** | `0.50×`（1920×1080） | 16.00 / 17.38 ms | 1.58 ms | **121.17** | **0** |

- **GPU 卸载效果**：将 117/117 卷积算子迁移到 ANE 后，光流阶段的 GPU 占用时间较整图 Core ML GPU 方案下降 **约 84%–85%**，大幅减轻 5K 显示渲染与 4K Warp 的 GPU 排队尖峰。
- **口径说明**：上表离屏吞吐表明 M4 Max 在该合成测试条件下可持续零丢帧完成计算，但不等同于物理 VSync 呈现节拍或输入到光子延迟；四组异构实测的 p95 延迟仍高于 Stage 1 原定的单帧门槛。
- **完整技术与评测报告**：
  - [ANE + Metal 4 异构引擎 M4 Max 实测报告](benchmarks/ane-hybrid-m4max-report.md)
  - [PS5 实机运动轮廓与锐度闪烁评测](benchmarks/jello-distortion-report.md)（较旧版 `0.25×` 双线性，`0.50×` 全图 MSE 下降 47.7%、运动轮廓 MSE 下降 42.1%）
  - [5K 空间缩放与 MJPEG 还原客观评测](benchmarks/ps5-clip-quality-report.md)（`Lanczos3-AR + 15% 锐化` 达 `99.96 VMAF-NEG`）
  - [Studio Display XDR EDR 标定报告](benchmarks/xdr-edr-calibration-report.md)
  - [快速甩镜退避与包体精简报告](benchmarks/fast-motion-fallback-report.md)
  - [Stage 1 基线报告](benchmarks/l1-m4max-report.md) · [模型导出与优化矩阵](tools/rife_export/README.md)

---

## 快速构建与启动

需要 **Apple Silicon**、**macOS 27+** 与 **Swift 6.4 工具链**（macOS 27 SDK）。Python 仅用于一次性导出 RIFE v4.26 模型权重，打包后的应用仅依赖 Apple 原生框架运行。

```sh
# 1. 导出 RIFE v4.26 生产模型（仅需执行一次；纯直通模式可跳过）
cd tools/rife_export
uv sync --locked --python 3.11
uv run --locked acquire.py --version v4.26
uv run --locked export_ane_split.py --scale all
uv run --locked variants.py v426 4k compact_batch
uv run --locked variants.py v426 4k-scale033 compact_batch
uv run --locked variants.py v426 4k-scale05 compact_batch
uv run --locked variants.py v426 1440p compact_batch
cd ../..

# 2. 编译 Release 并打包本地签名的 Vaelis.app
./tools/package_app.sh

# 3. 启动应用
open Vaelis.app
```

`./tools/package_app.sh` 会自动完成 Release 编译、应用图标生成、仅打包已安装的生产模型（加 `--coreml-only` 可省去可选 Metal 4 ML 模型）并执行本地 ad-hoc 签名。模型权重（`models/weights/`）与生成的 `Vaelis.app` 均不纳入 Git 追踪。

首次启动时，macOS 会请求「相机」权限（采集卡视频）和「麦克风」权限（HDMI 音频）；拒绝音频授权不影响视频画面。未接入采集卡时，窗口显示状态卡片，可直接重试连接或打开设置。

---

## 窗口快捷键

| 快捷键 | 功能 |
|---|---|
| `⌘,` | 打开设置窗口（**采集**页确认后重建管线；**画面 / 音频 / 通用**页改动即时生效） |
| `H` | 显示 / 隐藏右上角实时性能监控 HUD 与压力曲线 |
| `/` | 开启 / 关闭 **原画 \| Vaelis 增强** 分屏对比 |
| `[` / `]` 或鼠标拖动 | 移动分屏对比分割线 |
| `E` | 开关 EDR 自动 HDR 高光扩展 |
| `C` | 循环切换输出色域（`Rec.709` / `sRGB` / `Display P3`） |
| `R` | 切换 UVC 输入色彩范围（`Limited 16–235` / `Full 0–255`） |
| `M` | 开关 HUD / 静态区域保护 |
| `⌘⇧H` | 在预览画面中直接编辑自定义 HUD 保护框 |
| `A` | 静音 / 取消静音主机音频 |
| `F` | 切换全屏 |
| `⌘S` | 按窗口物理像素保存 PNG（最高 5K，SDR 或 EDR 派生 HDR PQ）至 `~/Pictures/Vaelis/` |
| `⌘⇧V` | 开始 / 停止硬件 HEVC Main10 MOV 录制（仅视频）至 `~/Movies/Vaelis/` |
| `⌘⇧R` | 录制无损原始 UVC 片段（3 / 5 / 8 秒）至 `~/Movies/Vaelis/` 用于客观画质评测 |

---

## 架构细节、命令行与评测工具

<details>
<summary><strong>管线架构图（Mermaid）</strong></summary>

```mermaid
flowchart LR
    U[USB HDMI • 8-bit SDR] --> Y[AVFoundation / CVMetalTextureCache]
    Y --> RGB[Metal 4 YCbCr 解码 + MJPEG 还原]
    RGB --> D[GPU 重复帧与切镜检测]
    D --> F[RIFE v4.26 ANE 拆分光流 + 遮挡掩码]
    F --> W[原生 4K Metal 4 形变 + 轮廓吸附 + HUD 保护]
    RGB --> W
    RGB --> P[原帧与插帧呈现队列]
    W --> P
    P --> S[Lanczos3-AR 或 MetalFX → 5K FP16 物理像素]
    S --> L[CAMetalDisplayLink / 可选 EDR 自动 HDR]
    A[HDMI 音频 / CoreAudio AUHAL] --> T[声道 1–2 直出 + Hermite PI 伺服 + 声画对齐]
    T --> O[所选音频输出]
```

视频帧在 Apple Silicon 统一内存上经 `CVPixelBuffer`、`MTLTexture` 与 IOSurface 支持的 Core ML 张量直接流转，避免热路径上的 CPU 像素拷贝。采集设置遵循采集卡声明的级联约束（分辨率 → USB 传输模式 → 像素格式 → 帧率）。

</details>

<details>
<summary><strong>命令行参数、基准复现与 2 Hz JSONL 遥测日志</strong></summary>

```sh
app=./Vaelis.app/Contents/MacOS/VaelisMVP

# 列出所有 UVC 采集设备与支持的 Raw / MJPEG 模式
"$app" --list-devices

# 4K60 MJPEG 实机采集 + ANE+Metal 0.375x 预设（默认直出声道 1–2）
"$app" --mode uvc --preset proMaxUltra4K --uvc-transport mjpeg --audio on

# 接入 3.5 mm 派对语音线时手动开启 4 声道混音
"$app" --mode uvc --preset proMaxUltra4K --uvc-transport mjpeg --audio on --downmix 4to2

# 合成测试画面 4K 直通检查
"$app" --mode synthetic --preset zeroLatencyPassthrough

# 复现 M4 Max 4K 60→120 离屏基准（ANE+Metal 0.375x）
"$app" --benchmark --cadence 60native --backend ane-hybrid --scale 0.375 --frames 60 --report-json /tmp/vaelis-4k120.json

# 运行全套单元测试
swift test
```

- **模型查找顺序**：`--model PATH` → 当前目录 `models/weights/` → `Vaelis.app/Contents/Resources/models/weights/` → `~/Library/Application Support/Vaelis/models/`。
- **2 Hz 异步遥测日志**：默认落盘至 `~/Library/Logs/Vaelis/session-YYYYMMDD-HHMMSS.jsonl`（`latest.jsonl` 指向最新会话，自动保留最近 20 份），记录 `scalerPath`、`metalFXMs`（沿用旧字段名，表示当前缩放器耗时）、`displayGpuMs`、`flowMs`、`warpMs`、采集缺口、准入拒收、显示节拍计数器、亮度帧差及实际音频回调帧数。

</details>

<details>
<summary><strong>录制 PS5 原始底片并执行客观画质评分</strong></summary>

实机 UVC 预览期间按 **⌘⇧R**（或前往 **设置 → 采集 → 实机原始底片录制**），即可将进入着色器前的无损采集样本保存为 `~/Movies/Vaelis/*.vaelisclip`。可离线导出统一 5K SDR sRGB 帧集，分别评测空间画质、留一法（LOO）插帧准确度与奇偶帧交替闪烁：

```sh
app=./Vaelis.app/Contents/MacOS/VaelisMVP
clip="$HOME/Movies/Vaelis/raw-YYYYMMDD-HHMMSS.vaelisclip"
export_frames() {
    "$app" --eval-clip "$clip" --output-width 5120 --output-height 2880 "$@"
}
export_frames --eval-out exports/base --restoration off
export_frames --eval-out exports/variant --restoration mjpeg --scaler metalFX --sharpen 15
export_frames --eval-out exports/loo --eval-mode vfi-loo --restoration off
export_frames --eval-out exports/alternating --eval-mode alternating --restoration off

score=./tools/quality_eval/evaluate.py
"$score" --ref exports/base --dist exports/variant --out reports/spatial
"$score" --mode vfi-loo --ref exports/base --dist exports/loo --out reports/loo
"$score" --mode no-ref --dist exports/alternating --out reports/flicker
```

详见[画质指标与判读](docs/QUALITY_METRICS.md)和[评分工具依赖](tools/quality_eval/README.md)。

</details>

---

[MIT 开源协议](LICENSE) · [管线接口契约](docs/INTERFACE_CONTRACT.md) · [模型导出指南](tools/rife_export/README.md)
