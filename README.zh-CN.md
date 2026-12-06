# Vaelis

[English](README.md) | **简体中文**

**Vaelis** 是一款专为 **Apple Silicon（ARM64）** 与 **macOS 27+ / Metal 4** 打造的开源超低延迟 USB HDMI 采集卡主机游玩应用，面向 PS5 / Switch / Xbox 接入 5K / 120 Hz 显示器（如 Apple Studio Display XDR）的高画质场景。

Vaelis 通过「**低分辨率光流估计（RIFE v4.26）+ 原生 4K Metal 4 像素形变（Warp）与遮挡融合 + 5K MetalFX 或 Lanczos3-AR 缩放**」绕过 Apple `VTFrameProcessor` 的 1080p 插帧分辨率上限：静态细节与原生画面全程保留 4K 锐度，不再经历 1080p 缩放再拉大的糊化，也无需分块拼接（tiling）带来的 70–90 ms 高延迟与接缝伪影。

> **硬件与平台边界说明**：Vaelis 仅支持 Apple Silicon（`arm64`）、macOS 27+ 与 Metal 4。macOS 上 UVC 采集卡（包括实测的 AVerMedia Live Gamer ULTRA 2.1 / GC553G2）仅提供 **8-bit SDR（`420v` / `yuvs`）** 信号，无法直接采集原生 10-bit HDR10 码流。软件内的 **EDR 自动 HDR（逆色调映射）** 是在 SDR 信号基础上对兼容 XDR/EDR 显示器进行的高光动态扩展，并非原生 HDR10 还原。

---

## 快速构建与运行

需要 Swift 6.4 工具链与 macOS 27 SDK；运行期完全依赖 Apple 原生框架，Python 仅用于一次性导出 RIFE 模型权重。

```sh
# 1. 导出 RIFE v4.26 CoreML 模型（仅需执行一次；纯直通模式可跳过）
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
swift build -c release
./tools/package_app.sh .build/release/VaelisMVP

# 3. 启动应用
open Vaelis.app
```

默认仅打包已安装的 RIFE v4.26 生产模型：4K Core ML 的 ¼、⅓、½ 尺度，1440p Core ML 的 ¼ 尺度，4K 和 1440p 的 ¼ 尺度 Metal 4 模型，以及 4K 的 ⅓、⅜、½ 尺度 ANE 拆分模型。`--coreml-only` 保留四款整图 Core ML 模型和三款 ANE 拆分模型，不改动本地研究权重。

模型权重（`models/weights/`）与生成的 `Vaelis.app` 均不纳入 Git 追踪；更多模型导出细节、Metal 4 `compact_packed` 变体与精度校验见 [tools/rife_export/README.md](tools/rife_export/README.md)。

首次启动时，macOS 会向采集卡请求「相机」权限（视频）以及「麦克风」权限（HDMI 音频）。若未检测到采集卡或未授权，窗口会显示状态提示卡（不会擅自切到测试动画），连接后点击「重试连接」即可。

---

## 设置选项详解（`⌘,` 打开设置）

设置面板分为 **采集 / 画面 / 音频 / 通用** 四个标签页。**采集**页改动需点击右下角「应用采集设置」重建采集管线生效；**画面 / 音频 / 通用**页的改动全部**实时生效**并自动保存到本地配置。

### 1. 采集（Capture）

设置页只列出所选采集卡报告的格式组合。分辨率决定可用的 USB 传输模式；传输模式限定像素格式，两者共同限定采集帧率。例如，GC553G2 在 1440p Raw 下用 `420v` 可选 120 Hz，改为 `yuvs` 或 4K 后便不再显示 120 Hz。选项调整仅改变草稿，点击「应用采集设置」才切换实际采集模式。

| 选项 | 说明与建议 |
|---|---|
| **硬件档位预设** | 一键套用针对不同 Apple Silicon 算力与带宽的组合配置（详见下表），修改具体参数后仍可自由覆盖。 |
| **视频源** | **USB 采集卡 (UVC)**：接 PS5 / Switch / Xbox 实机；**合成测试画面**：无主机时用于验证 30→60 / 60→120 插帧与压力曲线的内置 4K 动态测试图。 |
| **采集设备** | 默认自动匹配 `GC553G2`（Live Gamer ULTRA 2.1），也可从已连接的 UVC 设备列表中手动指定。 |
| **USB 传输模式** | **Raw 原始无损**：不经 MJPEG 压缩，单帧无损，但 GC553G2 在 macOS UVC 下 4K Raw 实测上限约 **37–38 FPS**；<br>**MJPEG / dmb1（4K60 满帧推荐）**：USB 端以 Motion JPEG 传输、由 macOS 系统解码为 `420v`，实测可稳定跑满 **60.0 FPS**，接入 120 Hz 显示器做 60→120 插帧时流畅度显著优于 38 FPS Raw，建议配合「画面」页的 **MJPEG 完整还原** 使用。Vaelis 遵循「不静默降质」原则，两者均由用户显式选择。 |
| **管线色彩精度** | **16-bit FP16 高精度（推荐，适配 XDR）**：从采集解码、光流 Warp、显示缩放到 XDR EDR 输出全程保持 `rgba16Float` 16 位浮点精度，消除 8-bit 截断色带；<br>**8-bit 标准（低显存）**：采集环形池改用 `bgra8Unorm`，显存占用减半。 |
| **采集帧率** | 请求采集卡输出的刷新率（如 `60 Hz` / `120 Hz`）。PS5 的 30 帧游戏通常仍封装在 `60 Hz` HDMI 信号里（每帧重复一次），保持 `60 Hz` 即可由 Vaelis 自动识别。 |
| **像素格式** | **420v (4:2:0)**：4K60 与 1440p120 常用格式，带宽占用低；**yuvs (4:2:2)**：1440p60 等模式下可选，水平色度采样更密。 |
| **原生采集分辨率** | 建议与主机输出分辨率一致（`3840×2160` 4K、`2560×1440` 2.5K、`1920×1080` 1080p）。在 5K 屏幕上最终由所选缩放器一步放大到物理像素尺寸。 |
| **插帧引擎** | **ANE + Metal 异构**：4K 默认，六个卷积子图交由 Core ML 的 ANE 配置执行，Metal 负责特征采样与原分辨率形变；<br>**CoreML GPU**：RIFE v4.26 整图 `compact_batch`；<br>**Metal 4 ML**：纯 Metal 4 原生图执行路径（可选对比）；<br>**零延迟直通（不插帧）**：关闭光流与 Warp，仅做零拷贝采集与显示缩放，延迟最低。 |

#### 硬件档位预设对照

下表按新配置的 Raw 传输列举。切换预设时，只要采集卡在新分辨率下仍支持当前传输模式，该选择就会保留。

| 预设 | 默认配置 | 适用场景 |
|---|---|---|
| **Pro / Max / Ultra — 4K 插帧** | 4K + ANE 与 Metal（3/8 尺度光流 + 原生 4K Warp）+ 动作 RPG HUD 保护 | M 系列 Pro / Max / Ultra 主力 4K 游玩档（若用 GC553G2 追求满血 4K60→120 流畅度，建议将 USB 传输模式切换为 `MJPEG / dmb1`）。 |
| **高帧率 — 1440p 插帧** | 2560×1440 Raw + 专属 1440p 模型 + 120 Hz 节拍 | 兼顾无损 Raw 传输与满帧 60→120 流畅度的折中方案。 |
| **轻量模式 — 1080p** | 1920×1080 Raw 直通 | 基础版 M1/M2/M3/M4 芯片的保守起点。 |
| **4K 零延迟直通** | 4K 直通（无光流、无插帧缓冲），保留 5K 显示缩放与 EDR | 格斗/音游/竞技 FPS 等对输入延迟极度敏感的场景。 |

---

### 2. 画面（Video）

| 选项 | 说明与建议 |
|---|---|
| **MJPEG / 色度还原算法** | 在 Metal 4 采集解码单 Pass 内直接完成画质还原（实时切换无需重启采集）：<br>• **自动（推荐）**：MJPEG 传输自动启用完整还原，Raw 传输自动启用色度边缘重建；<br>• **MJPEG 完整还原**：亮度引导联合双边 4:2:0 色度升采样（消除红蓝文字锯齿溢色）+ 自适应 8×8 DCT 块边界去块（保护锐利边缘）+ 边缘保护多半径去色带与亚 10-bit 三角抖动；<br>• **仅亮度引导色度重建**：零滤波损耗，仅提升 4:2:0 / 4:2:2 色度边缘对齐精度；<br>• **关闭**：原始最近邻解码，方便对比。 |
| **显示缩放** | 新配置和硬件预设默认采用 **Lanczos3-AR + 15% 纯亮度防振铃锐化**、自动还原与 FP16 精度。[PS5 4K60 实机片段的 5K 客观评测](benchmarks/ps5-clip-quality-report.md)中，该组合的 VMAF-NEG 为 **99.96**，MetalFX 不加额外锐化时为 **94.98**。已有设置保留；手动切换缩放器不会改变锐化值。 |
| **纯亮度防振铃锐化** | 在 3×3 邻域内增强亮度细节，不锐化色度。范围 0%–60%，默认 15%；搭配 MetalFX 建议从 **0%–10%** 起试，搭配 Lanczos3-AR 建议 **15%–25%**。 |
| **输入色彩范围** | **Limited 电视范围 (16–235)**（默认）：绝大多数 HDMI 采集卡与主机默认输出 Limited 范围，能避免黑位死黑或发灰；<br>**Full 全范围 (0–255)**：仅当主机端明确设置为 RGB Full 且采集卡透传 Full 时再手动开启。下方会实时展示采集卡元数据提示。 |
| **输出色域** | SDR 模式下可在 **Rec.709**（主机标准）、**sRGB**、**Display P3**（将 Rec.709 经 D65 精确线性矩阵转换至 P3 容器，保持色彩准确不乱飘）间切换；开启 EDR 时自动使用 `Extended Linear Display P3`。 |
| **EDR 自动 HDR 高光扩展 (XDR)** | 利用 macOS 16-bit 浮点（`rgba16Float`）扩展动态范围管线，对 SDR 画面进行**逆色调映射（Inverse Tone Mapping）**，将高亮区域平滑抬升到 Apple Studio Display XDR / MacBook Pro XDR 的峰值亮度区间，同时保持中灰与暗部不变（详见下文「EDR 映射原理与 XDR 适配说明」）。 |
| **XDR 高光增益** | EDR 默认关闭。开启后可调高光抬升倍率（范围 `1.0×` – `4.0×`，默认 `2.0×`），自动匹配并受限于当前 XDR 屏幕实际可用的 EDR Headroom，不裁切不偏色。 |
| **P3 广色域延展** | 默认 **0%** 保留原色（可调 0%–50%）。仅对 EDR 拐点以上的彩色高光做等亮度 P3 色度扩展；拐点以下的肤色、中间调及所有中性灰均不随滑块改变。想让高光更鲜艳可试 12%。 |
| **分屏对比：原画 \| Vaelis 增强** | 在窗口中拉出一条 2 物理像素宽的分割线（快捷键 `/` 开关，`[`/`]` 或鼠标直接拖拽），左侧展示未插帧/未增强原画，右侧展示 Vaelis 插帧 + 所选缩放器 + 可选 EDR 增强效果。 |
| **快速甩镜抗果冻退避（AFMF 风格）** | 默认开启。快速转动镜头造成大范围极端位移或双向光流失配时，仅显示原帧至少两个源帧间隔，运动稳定后恢复插帧。 |
| **HUD 遮罩预设** | 针对小地图、血条、准星等静态 UI 区域设置羽化保护区域，避免光流插帧把 UI 扯出重影：<br>可选 **关闭 / 动作 RPG / 开放世界 / 射击游戏 / 自定义保护框**。 |
| **自动保护静态文字与 UI 细节** | 基于相邻帧像素差分置信度自动识别任意位置的静止文字、字幕与图标并锁定原帧像素，即使遮罩预设为「关闭」，此开关仍独立生效。离线导出可用 `--hud-protect --hud-mask none` 单独测试静态保护。 |

#### EDR 映射原理与 Studio Display XDR 适配说明

当开启 **EDR 自动 HDR** 时，Vaelis 的显示合成管线（[DisplayComposite.swift](Sources/VaelisDisplay/DisplayComposite.swift)）按以下顺序在 GPU 上单 Pass 完成：

1. **精确解伽马（EOTF）**：按 macOS Rec.709 显示特性（`gamma 2.4`）将编码值转为线性光，与系统 ColorSync 误差 `< 0.0004`。
2. **保护中灰与暗部 + 混合高光键**：以 `kneeStart = 0.70` 为拐点，低于拐点的像素保持 `1.0×` 增益不变；同时使用「Rec.709 亮度 `Y` + 最大通道峰值 `maxRGB`」混合高光键（`mix(Y, peak, 0.45)`），让红/蓝霓虹、火焰、技能特效等高饱和彩色高光也能像白光一样自然爆发。
3. **动态读取 XDR 余量 + BT.2446 风格软肩**：实时查询 `NSScreen.maximumExtendedDynamicRangeColorComponentValue`（Studio Display XDR 室内常见 `2.0×` – `4.0×` 余量），采用平滑软肩 + 高光聚焦曲线抬升至最高 `4.0×`，并按通道峰值限幅杜绝偏色。
4. **D65 线性色域转换 + 等亮度 P3 延展 + FP16 输出**：经精确 3×3 矩阵转入 `Extended Linear Display P3`，仅在拐点以上叠加可选的等亮度 P3 色域延展，全程 `rgba16Float` 直出 `CAMetalLayer`。

> **内置 XDR 实时校准向导**：在「设置（`⌘,`）→ 画面」页里可直接读取当前显示器的**实时可用 EDR 余量**（随系统亮度动态变化）。[Studio Display XDR 标定预设](benchmarks/xdr-edr-calibration-report.md)在余量 ≥3× 时分别为 **暗室忠实 1.6× / 0%**、**XDR 均衡（推荐）2.0× / 0%**、**鲜艳高光 2.5× / 12%**；余量为 2× 时，增益分别降至 1.5×、1.8×、1.9×。可一键在主窗口打开 **5K GPU 4 分区校准图卡**（左侧 `1.0×` SDR 参考白对比右侧 `72%–100%` 嵌套高光菱形 + `0–70%` 暗部中灰锚点 + 霓虹原色与肤色安全区 + 蓝天平滑渐变），边拖滑块边实时肉眼校准。
>
> **亮度提示**：在 Studio Display XDR 上，如果系统亮度接近满格（SDR 白点本身已很高），系统剩余的 EDR Headroom 会相应变小；将系统亮度调在 **50%–75%** 区间，XDR 留给 EDR 高光爆发的动态余量最充裕（通常可达 `2.5×` – `4.0×`）。

---

### 3. 音频（Audio）

| 选项 | 说明与建议 |
|---|---|
| **启用主机音频直通** | 通过原生 `CoreAudio`（AUHAL + 无锁 SPSC 环形缓冲）低延迟直通主机声音；UVC 采集模式默认开启。CoreAudio 默认请求每次回调 128 帧；设置中分别显示输入/输出的实测回调帧数与软件同步延迟目标。 |
| **静音** | 一键静音（快捷键 `A`），不断开音频设备连接。 |
| **音频输入 / 输出** | 默认自动匹配采集卡音频输入（如 `Live Gamer Ultra 2.1-Audio` 4ch 48 kHz）并跟随系统默认输出（如 Studio Display XDR 扬声器或耳机）；支持拔插热恢复。 |
| **声道混音** | **自动（声道 1–2 主立体声）**（默认直出 HDMI 声道 1–2，避免空置的 3–4 辅助/语音声道衰减 6 dB 或引入模拟底噪）/ **仅声道 1–2** / **仅声道 3–4** / **4 声道混音为立体声**（接入 3.5 mm 派对语音线时手动开启）/ **单声道合并**。 |
| **跟随视频插帧延迟自动对齐** | 自动延迟为一帧源画面的时长（30/40/60 FPS 对应 33.3/25/16.7 ms）加平滑后的光流、形变和显示 GPU 实测耗时；直通或关闭同步时仅保留手动微调。 |
| **手动延迟微调 (ms)** | 在自动对齐基础上叠加正/负毫秒级微调，适配不同显示器或蓝牙/有线耳机延迟。 |

---

### 4. 通用（General）

| 选项 | 说明与建议 |
|---|---|
| **界面语言（Language）** | 支持 **跟随系统 (System) / 简体中文 / English**，切换后无需重启，立刻更新设置面板、菜单栏、底部悬浮按钮提示与右上角 HUD。 |
| **显示右上角性能监控 HUD** | 快捷键 `H` 开关。实时展示：**实测源帧率 → 实测输出帧率**、目标刷新率与管线压力百分比、**采入 / 有效源帧 / 实补 / 丢帧**四项速率、**帧率曲线 & 管线压力曲线**、光流/Warp/MetalFX/端到端耗时、队列深度、信号链路与引擎状态。 |
| **自动后台记录性能遥测日志 (JSONL)** | 默认开启。在独立低优先级线程以 2 Hz 异步落盘至 `~/Library/Logs/Vaelis/session-YYYYMMDD-HHMMSS.jsonl`，并维护 `~/Library/Logs/Vaelis/latest.jsonl` 指向最新会话（自动保留最近 20 份），不干扰视频热路径。 |
| **打开日志目录** | 在 Finder 中直接打开 `~/Library/Logs/Vaelis/` 方便导出或分析实机数据。 |

---

JSONL 中的 `scalerPath` 是实际缩放路径，`metalFXMs` 沿用旧字段名，表示当前缩放器的耗时；`displayGpuMs` 是整次显示提交的 GPU 耗时，已包含缩放。日志分别记录采集帧缺口、超出管线容量而拒收的输出帧位、亮度帧差和音频回调帧数。显示侧另报排队丢弃、未呈现的 drawable 及延后提交次数（延后提交不等于丢帧）。上游读数取采样时的最新值，可能比已完成的显示帧稍新。

**插帧与刷新率。** 在「采集」选择 2×、3× 或 4×（命令行 `--multiplier 2|3|4`），30 FPS 游戏分别以 60、90 或 120 FPS 为目标。识别到 120 Hz 信号中的 40 FPS 内容时自动采用 3×；原生 60 FPS 最多采用 2×。检测到切镜时直接显示新画面，不跨镜头插帧。4K Core ML 提供三款 `compact_batch` 模型（`--scale 0.25|0.33|0.5`）：960×540 优先低延迟；1280×720 是精确的 1/3 尺度，填充至 1280×768，用于 60→120；1920×1080 优先保留 30 FPS 游戏的运动细节。已有配置保留原选择。运动轮廓处，着色器比较候选位移对应的前后帧颜色，选取更吻合的光流后再对原分辨率图像做形变（Photometric Silhouette Snapping）。静态 HUD 保护同时检查像素的时间稳定性与局部轮廓，避免静止的天空或地面截断经过的角色。目标帧率不代表实测吞吐。

新建 4K 档位默认采用 `--backend ane-hybrid --scale 0.375`：光流内容区为 1440×810，右侧和底部补零至 1472×832。[M4 Max Release 离屏实测](benchmarks/ane-hybrid-m4max-report.md)中，⅓ 和 ⅜ 尺度在 60→120 时分别为 **120.02、121.16 FPS**；½ 尺度在 30→60 和 30→120 时分别为 **59.73、121.17 FPS**。每组测量 60 对帧，均无丢帧，但 p95 延迟均超过对应的 L1 门槛。

「画面」默认固定刷新率；可选自适应 VRR（允许兼容屏幕在 48 Hz 至目标刷新率之间调节，首选刷新率保持为目标值），也可开启 Bayer 去抖动以减轻 UVC 暗部棋盘纹。「通用」可按游戏保存配置档，之后可从「采集 → 配置档」切换。实时管线运行期间防止屏幕和系统闲置休眠，采集结束后恢复系统策略。

## 窗口快捷键

| 快捷键 | 功能 |
|---|---|
| `H` | 显示 / 隐藏右上角性能监控 HUD 与压力曲线 |
| `/` | 开启 / 关闭 原画 \| Vaelis 增强 分屏对比 |
| `[` / `]` 或鼠标拖动 | 移动分屏对比分割线 |
| `E` | 开关 EDR 自动 HDR 高光扩展 |
| `C` | 循环切换输出色域（Rec.709 / sRGB / Display P3） |
| `R` | 切换 UVC 输入范围（Limited 16–235 / Full 0–255） |
| `M` | 开关 HUD / 静态区域保护 |
| `A` | 静音 / 取消静音主机音频 |
| `F` | 切换全屏 |
| `⌘S` | 按窗口物理像素保存 PNG（最高 5K，SDR 或 EDR 派生的 HDR PQ），位置为 `~/Pictures/Vaelis/` |
| `⌘⇧V` | 开始/停止硬件 HEVC Main10 MOV 录制，保存至 `~/Movies/Vaelis/`（采集分辨率，含插帧，SDR BT.709，无音轨；编码拥塞时跳帧） |
| `⌘⇧H` | 在画面中编辑 HUD 保护框 |
| `⌘,` | 打开设置窗口 |

---

## 命令行常用示例

```sh
app=./Vaelis.app/Contents/MacOS/VaelisMVP

# 列出所有 UVC 采集设备及支持的分辨率/传输格式（标注 raw 与 mjpeg/dmb1）
"$app" --list-devices

# 4K60 MJPEG 实机采集 + CoreML GPU 插帧 + 4 声道混音
"$app" --mode uvc --preset proMaxUltra4K --uvc-transport mjpeg --audio on --downmix 4to2

# 运行 4K 60→120 离屏基准测试
"$app" --benchmark --cadence 60native --backend coreml-gpu --frames 60 --report-json /tmp/vaelis-4k120.json

# 运行全套单元测试
swift test
```

---

## 录制 PS5 原始片段并评分

实机 UVC 预览运行后，按 **⌘⇧R**，或在 **设置 → 采集 → 实机原始底片录制** 中开始。默认录制 5 秒，可选 3/5/8 秒，上限 2.8 GB；再按一次快捷键可提前停止。「打开录制目录」可查看 `~/Movies/Vaelis/` 中的片段，保存的是进入画质处理前的采集样本，文件自身采用无损压缩。

以下示例使用 4K 片段及匹配的 RIFE v4.26 模型。替换文件名，每次选择新目录或空目录。四组统一输出 5K SDR sRGB；基线采用默认的 Lanczos3-AR 和 0% 锐化。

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

留一评估只让偶数帧进入插帧模型，用预测结果与留出的奇数真帧比较。测运动画质时应选有真实逐帧运动的素材，不能把 60 Hz HDMI 输出直接当作 60 FPS 游戏画面。详见[画质指标与判读](docs/QUALITY_METRICS.md)和[评分工具依赖](tools/quality_eval/README.md)。

## M4 Max 实测基线数据

**抗果冻管线实测。** M4 Max（40 核 GPU），macOS 27.3，Release；每组预热 4 对，再测 60 对。3840×2160 合成输入经 Core ML GPU compact_batch 推理、原生形变、轮廓吸附和自动 HUD 保护（无矩形），最后经 MetalFX 离屏输出 5120×2880。耗时列为 p50 / p95，单位 ms。

| 源帧率 → 目标帧率 | 光流尺度 | 光流 | 形变 | 接收到光流＋形变完成 | 接收到首张生成帧缩放完成 | 离屏 FPS | 丢帧 |
|---|---|---:|---:|---:|---:|---:|---:|
| 60→120 | 1/3 | 9.56 / 11.48 | 0.58 / 0.64 | 10.77 / 12.79 | 12.03 / 14.11 | 121.17 | 0 |
| 30→60 | 1/2 | 18.74 / 20.58 | 0.73 / 0.83 | 20.38 / 22.30 | 21.88 / 23.48 | 59.91 | 0 |
| 30→120 | 1/2 | 16.86 / 17.76 | 2.22 / 2.31 | 20.66 / 21.64 | 21.71 / 22.70 | 120.10 | 0 |

1/3 达到新预设门槛（离屏 ≥119.5 FPS、零丢帧、光流＋形变 p95 ≤13.5 ms），但未达到 Stage 1 原定的 <10 ms。4× 每对输入渲染三张生成帧和一张原帧；首张生成帧耗时不等于四张全部完成的耗时。离屏吞吐不代表屏幕的物理刷新节拍。

**早期 1/4 尺度基线。** 测试环境：Apple M4 Max（40 核 GPU）、macOS 27.3、RIFE v4.26 1/4 尺度 `compact_batch`（CoreML CPU+GPU）、5K 离屏 MetalFX 缩放：

| 测试项 | p50 / p95 耗时 (ms) | 离屏帧率 | 丢帧 |
|---|---:|---:|---:|
| 独立 CoreML 光流推理（100 帧热身态） | 5.68 / 7.73 | — | — |
| 4K 30→60 全管线（120 帧对） | 13.74 / 17.40 | 59.85 FPS | 0 |
| 4K 60→120 全管线（60 帧对复测） | 7.19 / 8.22 | 119.95 FPS | 0 |
| 原生 4K Metal 4 Warp | 0.31 / 0.34 | — | — |
| 5K 中间帧 MetalFX 缩放 | 0.81 / 0.87 | — | — |

另在同一台 M4 Max 上分项实测（下列耗时不代表端到端延迟）：

| 环节 | Wave 1 实测结果 |
|---|---|
| FP16 4K→5K 缩放 | 各取 11 个热身后样本，仅缩放阶段 GPU p50：Lanczos3-AR **0.938 ms**，MetalFX **1.535 ms** |
| 4K MJPEG 还原至 FP16 | GPU p50 **1.855 → 0.493 ms**；测试图中块边界亮度阶跃减小 93.6%，天空色带阶跃减小 93.3% |
| Core ML 与形变 | 相邻帧 FP16 预处理 **0.276 → 0.142 ms**；HUD 轮廓测试中，两像素间最大亮度阶跃 **0.2998 → 0.0146** |
| GC553G2 → Studio Display XDR 扬声器 | 静音直通测试中，输入/输出均为 128 帧回调，软件缓冲深度 **2.71 ms**，未发生欠载或溢出 |

完整基准报告见 [benchmarks/l1-m4max-report.md](benchmarks/l1-m4max-report.md)、[5K 空间与插帧画质评测](benchmarks/ps5-clip-quality-report.md)、[Studio Display XDR 标定报告](benchmarks/xdr-edr-calibration-report.md)、[运动轮廓与锐度闪烁实测](benchmarks/jello-distortion-report.md) 及 [快速甩镜退避与包体精简报告](benchmarks/fast-motion-fallback-report.md)；模型导出优化矩阵见 [tools/rife_export/README.md](tools/rife_export/README.md)。

[MIT 开源协议](LICENSE) · [管线接口契约](docs/INTERFACE_CONTRACT.md)
