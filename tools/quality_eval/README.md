# Vaelis 离线画质评分

评估器读取 **Q3 导出目录、编号 PNG 序列或有色彩标签的 SDR 视频**。它不启动 GUI，不读取实时采集设备，不执行 RIFE 推理。先对相同片段、色彩路径与输出尺寸比较，再按[五轴评分说明](../../docs/QUALITY_METRICS.md)判读。开发机需要 `uv`、`vmaf` 3.2.0、`ffmpeg`/`ffprobe`、`ssimulacra2` 在 PATH 上；Python 依赖由脚本头固定，首次运行由 uv 安装，不进入 Vaelis 应用包。

从仓库根运行（每次选择新的或空的报告目录）：

```sh
E=./tools/quality_eval/evaluate.py
"$E" --ref exports/off-lanczos-0 --dist exports/chroma-metal-15 --out reports/spatial
"$E" --mode vfi-loo --ref exports/all-originals --dist exports/rife-odd --out reports/loo
"$E" --mode no-ref --dist exports/rife-alternating --out reports/temporal
"$E" --mode no-ref --dist samples/frames --alternating --fps 120 --out reports/temporal-png
"$E" --ref samples/baseline.mov --dist samples/variant.mov --crop 120 80 384 256 --out reports/video
"$E" --self-test --out reports/self-test
```

**结果**：终端先打印当前模式的综合总分（0–100）、灯色及分项权重和得点，再列原始均值。`scorecard.json` 保留每帧指标与源帧坐标、有效样本数、均值、P05、P95、输入和模型版本信息；对应的 `vqi_spatial`、`vqi_vfi` 或 `vqi_noref` 对象含总分、灯色及完整加权明细。`crop.png` 默认裁中间帧中央 384×256（小图取实际范围），1:1 横排「参照｜处理」；无参照时仅显示处理图。`preview.mov` 默认使用 VideoToolbox 硬件 HEVC Main10、BT.709 limited、100 Mbit/s 目标码率。5 秒的目标视频数据量约 **62.5 MB**，不是上限；实测字节数写在报告，合成图通常远小于目标。视频无声，只供检视，**测量从编码前 PNG 取值**；若输入本身是视频，分数当然包含已有的编码损失。`--no-preview` 只关闭 MOV，保留 PNG。完整逐帧高分辨率评分是离线操作，不代表 Vaelis 实时渲染耗时。

## Wave 2 / Q3：生产端契约 v1

以下为 **待 Q3 接入的调用**，不是本改动已实现的 Swift 参数。评估器只消费完成的目录；可用 shell 按策略重复调用，无需 Python 管理应用进程。固定 `--output-width/--output-height`、同一 sourceID 和显示变换；HUD、鼠标及性能文字不烧入评分帧。

```sh
VaelisMVP --eval-clip capture.vaelisclip --eval-mode spatial --eval-out exports/off-lanczos-0 \
  --restoration off --scaler lanczos3AR --sharpen 0 --output-width 5120 --output-height 2880
VaelisMVP --eval-clip capture.vaelisclip --eval-mode vfi-loo --eval-out exports/rife-odd \
  --restoration off --scaler lanczos3AR --sharpen 0 --model /path/to/RIFE-v4.26.mlmodelc \
  --output-width 5120 --output-height 2880
```

- 空间策略取 `--restoration off|chromaOnly|mjpeg` × `--scaler metalFX|lanczos3AR` × `--sharpen 0|15|25`（百分数）。同一组只改要研究的因子；`mjpeg` 是修复策略，不代表这次采集一定走 MJPEG。
- `--eval-mode spatial`：N 个采集帧全部常规渲染，原序输出 N 帧。
- `--eval-mode vfi-loo`：**推理前**只交给 RIFE 源索引 0,2,4,…，不让中间原帧进入模型、历史缓存或运动估计。对每对相邻偶数帧只输出一个中间帧，按序对应源 1,3,5,… 且 < N−1；共 ⌊(N−1)/2⌋ 帧。参照必须是同片完整 N 帧、同策略的空间渲染。不能先对原片正常插值再选奇数帧。
- `--eval-mode alternating`：所有源帧均提供，输出 O0,M01,O1,M12,…,Olast，共 2N−1 帧；开头与末尾均是真帧。只在这个已知序列上计算交替闪烁；不要添加末尾重复帧或混入丢帧补位。对带 manifest 的输入，`no-ref` 自动识别该模式。

每次写独立目录。PNG 为同一网格、opaque RGB8 或 RGB16（推荐 16-bit，避免预测带状伪影前再量化），已做一次 SDR 显示变换、标准 sRGB 原色和传递函数、全范围。直接给出 sRGB 数值，无 ICC，允许标准 sRGB/gAMA 标签。不能把 P3、线性 EDR 或 Y′CbCr 字节直接贴上 sRGB 名称。每个文件从零开始编号，写完所有帧后再发布 `eval.json`；导出失败必须返回非零状态，不能用残缺序列补分。

```text
exports/rife-odd/
  eval.json
  frames/000000.png          # F̂1；不是 F0
  frames/000001.png          # F̂3
  ...
```

```json
{
  "schema": 1,
  "sourceID": "capture-uuid-shared-by-all-exports",
  "sourceFrames": 300,
  "sourceFPS": "60000/1001",
  "mode": "vfi-loo",
  "strategy": {
    "restoration": "off", "scaler": "lanczos3AR", "sharpenPercent": 0,
    "vfi": "RIFE-v4.26", "outputWidth": 5120, "outputHeight": 2880
  }
}
```

`sourceID` 必须标识同一捕获和同一裁切时间段（不要仅用游戏名）。`sourceFrames` 是采集帧总数；`sourceFPS` 是采集时基，以有理数保留 59.94 Hz。两者都不是此导出的输出帧数/帧率。生产端在 `strategy` 记录**实际生效**的设置；可追加模型摘要、输入传输格式、显示映射。评估器校验身份、模式、帧数/帧率与栅格，并把双方 manifest 原样收入报告。真 60 FPS 必须由采集/实验设计确认，不能从 60 Hz 时间戳推断。

## 不经过 Vaelis 的对照输入

- **PNG**：单一目录，统一前缀加连续数字的 RGB PNG，例如 `frame_001.png`。无 manifest 时按数字排序，第一帧定为时间零；调用者负责同一内容、缩放相位、视口与起始帧对齐。帧尺寸不同直接报错。PNG 默认空间 60 FPS；裸交替序列应给 `--fps 120`，LOO 的 `--fps` 给原采集帧率，输出按一半时基播放。
- **视频**：读取第一条视频轨的显示顺序，检查 CFR 时间戳；需要明确 BT.709 原色/矩阵、BT.709 或 sRGB transfer、tv/pc range。按标签解码成 sRGB RGB48 PNG，双方不做隐式尺寸适配。评分时 FFmpeg 将 sRGB 检视图映射为同尺寸、limited BT.709 矩阵的 10-bit Y′CbCr 4:4:4，保留显示编码的 sRGB 阶调，管道送入 `vmaf`；两侧走相同路径，避免评分预处理再丢色度分辨率。临时 PNG 在 `TMPDIR`，完成后清理；可将其指向有足够空间的磁盘。用原生 PNG 目录则不复制图像内容。不能把不同 transfer 域跑出的 VMAF 数字混在一张表。
- **空间参照**：优先同一片的 `off/lanczos3AR/0%` 同尺寸输出。若只有 4K 参照，可先明确地生成统一 5K 基线，如下例从已解码的全范围 sRGB 帧作高精度 Lanczos。也可以另作统一回到 4K 网格的实验，但那回答的是不同问题。保持纵横比、采样相位与边界；每种网格单独留报告。相近意味着该策略更像这个基线，不能由此证明 MetalFX 或插帧“恢复了母版”。
- **无参照**：同一场景的不同处理直接比较 CAMBI、HF energy、overshoot、色边对齐率；已知交替模式再加 midpoint flicker。没有分母就不报告 HF ratio；也不计算假的“对自身 VMAF=100”。`vmaf` 在此只提取 CAMBI，用同帧作命令要求的第二输入，不运行 VMAF 模型。

```sh
mkdir -p exports/lanczos-reference
ffmpeg -v error -framerate 60 -start_number 0 -i 'native/frames/%06d.png' \
  -vf 'format=gbrp16le,scale=5120:2880:flags=lanczos+accurate_rnd+full_chroma_int,format=rgb48be' \
  -start_number 0 'exports/lanczos-reference/%06d.png'
```

## M4 Max 实测记录（2026-12-06）

arm64 M4 Max，vmaf 3.2.0，SSIMULACRA2 来自 jpeg-xl 0.13.0，FFmpeg 9.0.2。自测生成 9 帧 640×360 RGB16：平滑暗部斜坡、移动的细纹与彩色阶跃；再单独引入模糊、过锐、梯度量化、色边平移与隔帧模糊。下表为实际程序的逐帧均值（六位小数），不是对真实游戏策略的排名。

| 与原图比较 | VMAF 4K | VMAF-NEG | Gap | SSIMULACRA2 | HF ratio | Overshoot | ciede (dB) | 标准 ΔE₀₀ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 原图 | 100 | 100 | 0 | 100 | 1 | 0 | +∞ | 0 |
| 模糊 | 63.205321 | 60.445605 | 2.759716 | 55.000483 | 0.358238 | N/A | 43.911639 | 0.750706 |
| 过锐 | 100 | 86.294911 | 13.705089 | 56.380467 | 1.912982 | 0.416799 | 43.645807 | 0.779465 |
| 色边移位 5 px | 100 | 100 | 0 | 75.253797 | 1.000001 | 0 | 49.881401 | 0.529841 |
| 留出 4 个奇数帧，以模糊真帧冒充预测作负对照 | 62.074351 | 58.807084 | 3.267267 | 59.926518 | 0.357692 | N/A | 43.888939 | 0.752699 |

- 天空量化后 CAMBI **6.112799 → 15.974628**；原图不等于 CAMBI 为零。留出奇数帧 CAMBI **5.952680**，libvmaf 加权色差 **1.136458**。
- 色边移位后亮度 VMAF 毫无反应，但对齐率 **1.000000 → 0.270366**；隔帧模糊使 flicker **0.004614 → 0.640683**。过锐让普通 VMAF 满分，NEG、overshoot 和 HF ratio 均指出失真。
- 自测还导出、ffprobe 复核并重新读入 9 帧硬件 Main10 4:2:0 MOV，生成 1:1 PNG 和 JSON；`self-test.json` 保留各项断言与机器精度结果。另用一张 **5120×2880** FFmpeg 测试图完成评分与 Main10 导出：CAMBI **0.006288**（window setting 47），VMAF/NEG/SSIMULACRA2 均 **100**。这是分辨率兼容性验证，非 5 秒吞吐或 EDR 面板验证。

## XDR 离屏标定

`--eval-mode xdr-pq` 输出的是实际显示着色器的线性 Display P3 FP16 渲染结果，经 PQ 编码后的 RGB16 PNG；不要用普通 SDR 看图软件判断亮度。每个 16 位通道的高 10 位是 `round(ST2084(clamp(channel × sdrNits, 0, 2000) / 10000) × 1023)`，低 6 位必须为零，cICP 为 12/16/0/1（P3-D65、PQ、RGB、全范围）。`eval.json` 另存编码前的逐帧亮度统计。所有像素读回都仅发生在离线导出路径。

```sh
clip="$HOME/Movies/Vaelis/raw-20261206-131611.vaelisclip"
export_pq() {
  .build/release/VaelisMVP --eval-clip "$clip" --eval-mode xdr-pq --eval-out "$1" \
    --restoration mjpeg --scaler lanczos3AR --sharpen 15 --output-width 5120 --output-height 2880 \
    --edr-headroom 5 --sdr-nits 400 --max-frames 12 --edr-boost "$2" --edr-vibrance "$3"
}
export_pq exports/pq-ref 1 0
export_pq exports/pq-balanced 2 12
./tools/quality_eval/evaluate.py --mode xdr-pq --ref exports/pq-ref --dist exports/pq-balanced --out reports/pq-balanced
```

`scorecard.json` 记录 PQ CAMBI 与相对参照的有符号差值、亮度分位数、超过 800 nit 的像素面积和参考像素分区的 ΔE₀₀。该模式不生成 SDR 预览或综合分。参照与候选须有相同片段、帧序、尺寸、SDR 白位与 headroom。5K 每个序列每帧临时 YUV 约 84.4 MiB，评分结束即释放。指标口径、实片对照及桌面白位选择见[标定报告](../../benchmarks/xdr-edr-calibration-report.md)。
