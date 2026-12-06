<p align="center">
  <img src="Assets/icon/Vaelis-1024.png" width="112" height="112" alt="Vaelis app icon" />
</p>

<h1 align="center">Vaelis</h1>

<p align="center">
  <strong>Turn a high-performance Mac and 5K / 120 Hz XDR display into an ultra-low-latency native 4K console monitor.</strong>
</p>

<p align="center">
  <strong>English</strong> | <a href="README.zh-CN.md">简体中文</a>
</p>

<p align="center">
  Apple Silicon (<code>arm64</code>) &nbsp;·&nbsp; macOS 27+ &amp; Metal 4 &nbsp;·&nbsp; ANE + GPU Hybrid 4K Frame Generation &nbsp;·&nbsp; MIT License
</p>

---

## Why Vaelis

Playing a PS5, Switch, or Xbox over a USB HDMI capture card on a high-DPI Mac display usually forces an unpleasant compromise: either accept 30/60 FPS raw capture, use viewers built on Apple's low-latency `VTFrameProcessor` that downscale interpolation to **1080p** (visibly soft on a 5K screen), or split the image into tiles at the cost of **70–90 ms of latency** and visible seam artifacts.

**Vaelis** is designed from the ground up for **native 4K sharpness, low latency, and 5K XDR presentation** on high-bandwidth Apple Silicon Macs:

- **Native 4K pixel fidelity**: Optical flow (RIFE v4.26) runs on a reduced grid, while backward pixel warping, occlusion blending, and HUD protection execute directly on **full 3840×2160 Metal 4 textures**. Static details never take a blurry round trip through 1080p.
- **ANE + Metal 4 heterogeneous engine**: All 117/117 pure-convolution flow layers are split into six Core ML subgraphs targeting the Apple Neural Engine, leaving Metal 4 GPU cores free for lightweight feature warps, 4K pixel synthesis, and 5K FP16 display rendering.
- **5K XDR-first rendering**: One-step scaling straight to physical drawable pixels (up to `5120×2880` on Studio Display XDR) via `Lanczos3-AR` or `MTLFXSpatialScaler`, end-to-end 16-bit FP16 precision, and calibrated EDR Inverse Tone Mapping.
- **Zero silent degradation**: Vaelis never secretly downscales capture resolution, swaps USB transports, or hides dropped slots. Every active format, backend, scaler path, and drop counter is surfaced transparently in Settings, the HUD, and logs.

| Approach | Interpolation Resolution | Added Architecture Overhead | Sharpness on 5K Display |
|---|---|---|---|
| System `VTFrameProcessor` viewers (ConsoleLink, Kadr, etc.) | Hard-capped at 1080p | Low | Visibly soft; 4K details blurred through 1080p |
| Tiled `VideoToolbox` workarounds | Up to ~3200×1800 across 4–9 tiles | High (~70–90 ms) + tile seams | Sharper than 1080p, uneven along tile borders |
| **Vaelis (ANE + Metal 4 Hybrid)** | **Reduced-scale flow + native 4K Metal warp** | **Single-pass native warp, zero tiling** | **Native 4K sharpness + direct 5K FP16 scaling** |

---

## Built for High-Performance Hardware

Real-time **4K native-resolution optical-flow warping + 5K FP16 display composition** (especially **4K 60→120 FPS** inside a 16.67 ms inter-frame window) is deliberately engineered to take advantage of **high-bandwidth Apple Silicon**.

### Hardware tiers & presets

| Hardware Tier | Recommended Preset | Expected Capability |
|---|---|---|
| **M-series Pro / Max / Ultra** *(200–800 GB/s memory bandwidth, 16–80 GPU cores)* | **Pro / Max / Ultra — 4K** *(default: `ane-hybrid` at `0.375×`)* | Designed for full **4K 30→60/90/120** and **4K 60→120** native-warp playback onto 5K / 120 Hz displays. Current benchmarks below are measured on **Apple M4 Max** (40-core GPU) with **Studio Display XDR** and **AVerMedia Live Gamer ULTRA 2.1 (GC553G2)**. |
| **Mid-tier / Bandwidth-balanced** | **High frame rate — 1440p** | Uses `2560×1440` raw `420v` capture with a dedicated 1440p model for high-frame-rate 120 Hz pacing without MJPEG compression. |
| **Base M1 / M2 / M3 / M4** *(7–10 GPU cores, ~100–120 GB/s)* | **Lightweight — 1080p** | Conservative starting point for base chips (1080p raw passthrough). Vaelis does **not** promise dropped-free 4K native interpolation on base M-series silicon. |
| **Latency-critical play** *(fighting / rhythm / competitive FPS)* | **4K passthrough** | Disables optical flow and interpolation lookahead entirely; keeps zero-copy 4K capture, 5K scaling, optional EDR, and minimal audio delay. |

### Platform & capture boundaries

- **Apple Silicon native only**: Pure `arm64` Swift + Metal 4 + Core ML + AVFoundation + CoreAudio on **macOS 27+**. Zero Rosetta 2, Electron, or external runtime dependencies.
- **8-bit SDR capture vs. EDR Auto-HDR**: On macOS, USB UVC capture cards (including GC553G2) expose **8-bit SDR (`420v` / `yuvs`)** only—no native 10-bit HDR10 stream is exposed by the hardware driver. Vaelis's *EDR Auto-HDR* applies **Inverse Tone Mapping** to lift SDR highlights into an XDR display's extended headroom; it does not decode console HDR10 metadata.
- **GC553G2 4K60 transport reality**: On the 10 Gbps GC553G2, both uncompressed raw and macOS-decoded Motion JPEG advertise as `3840×2160 @ 60 Hz (420v)`. In live testing, raw delivers roughly **37–38 FPS**, while explicit **`mjpeg/dmb1`** sustains full **60.0 FPS** (lossy, paired with Vaelis's GPU MJPEG restoration). Choose whichever trade-off you prefer in **Settings → Capture**; Vaelis never switches transports behind your back.

---

## Core Features

### Native 4K Frame Generation & Anti-Jello Protection
- **Automatic cadence detection**: Distinguishes 30 FPS games carried in a 60 Hz HDMI signal (`A, A, B, B`), 40 FPS games in 120 Hz, and native 60 FPS games (`A, B, C, D`) automatically, supporting **2× / 3× / 4×** multipliers (30→60/90/120, 40→120, 60→120).
- **ANE + Metal 4 hybrid scales**: Ships `0.33×` (`1280×720`), `0.375×` (`1440×810`, default for fresh 4K presets), and `0.50×` (`1920×1080`, ideal for 30 FPS titles) ANE-split models alongside Core ML GPU and Metal 4 ML backends.
- **Motion-edge & UI stability**: Combines **Photometric Silhouette Snapping** (reduces motion-contour sawtooth and edge flicker), **AFMF-style fast-motion fallback** (temporarily falls back to originals during extreme whip-pans), **shot-cut bypass** (never blends across scene cuts), and **HUD / static-detail protection** (presets, interactive on-screen box editor `⌘⇧H`, plus automatic per-pixel static text/UI locking).

### 5K Direct Scaling, MJPEG Restoration & Calibrated XDR EDR
- **Single-pass capture restoration**: Luminance-guided joint bilateral 4:2:0 chroma upsampling, adaptive 8×8 DCT deblocking, edge-preserving debanding, and optional Bayer dither removal run inside the capture decode pass in FP16.
- **Direct-to-5K scaling**: Defaults to **Lanczos3-AR + 15% anti-ringing luma sharpening** (`99.96 VMAF-NEG` on 5K PS5 clip evaluation), with one-click switching to **MetalFX Spatial Scaler**.
- **Calibrated EDR Auto-HDR**: Preserves shadows and midtones below `knee = 0.70`, lifts white and saturated neon highlights smoothly using real-time `NSScreen` EDR headroom, and includes Studio Display XDR presets (**Dim Room 1.6× / 0%**, **XDR Balanced 2.0× / 0%**, **Vivid HDR 2.5× / 12%**) plus a built-in **5K 4-quadrant calibration chart**.

### Low-Latency CoreAudio Passthrough & A/V Sync
- **Lock-free AUHAL audio engine**: SPSC ring buffer with 4-tap cubic Hermite resampling and a damped PI clock-drift servo (`≤ 0.021 ms` steady-state drift at ±100 ppm, zero underruns/overruns) plus USB hot-plug recovery.
- **Clean stereo by default**: Multi-channel capture cards such as GC553G2 carry HDMI game stereo on **channels 1–2** and 3.5 mm AUX/party-chat on channels 3–4. Automatic downmix defaults to **channels 1–2 at unity gain (0 dB)** to avoid −6 dB attenuation or analog line-in noise; `4→2` mixing remains available whenever a 3.5 mm chat cable is connected.
- **Cadence-aligned delay**: Automatically aligns audio delay to the active interpolation cadence and smoothed pipeline latency, with millisecond manual trim.

### Native macOS Experience
- Real-time **Original | Vaelis** split-screen comparison (`/` and draggable divider), fixed or **48–120 Hz adaptive VRR** pacing, idle cursor auto-hide, display/system sleep prevention during capture, named **per-game profiles**, live telemetry HUD (`H`), **5K SDR / 10-bit PQ HDR PNG snapshots** (`⌘S`), and hardware **HEVC Main10 MOV recording** (`⌘⇧V`).

---

## Measured on M4 Max

**ANE + Metal 4 Hybrid Release benchmarks** (Apple M4 Max, 40-core GPU, macOS 27.3, 3840×2160 synthetic input → native 4K warp → 5120×2880 offscreen MetalFX, 60 measured pairs after 4 warm-ups):

| Mode | Flow Scale | Flow Wall p50 / p95 | Native 4K Warp p95 | Offscreen FPS | Dropped Slots |
|---|---|---:|---:|---:|---:|
| **4K 60→120** | `0.33×` (`1280×720`) | 8.79 / 10.94 ms | 0.71 ms | **120.02** | **0** |
| **4K 60→120** *(default)* | `0.375×` (`1440×810`) | 11.12 / 11.51 ms | 0.39 ms | **121.16** | **0** |
| **4K 30→60** | `0.50×` (`1920×1080`) | 17.86 / 21.83 ms | 0.85 ms | **59.73** | **0** |
| **4K 30→120** | `0.50×` (`1920×1080`) | 16.00 / 17.38 ms | 1.58 ms | **121.17** | **0** |

- **GPU offload**: Moving 117/117 pure-convolution layers to ANE reduces flow-stage GPU busy time by **~84–85%** compared to monolithic Core ML GPU inference, freeing GPU headroom for 4K warping and 5K FP16 rendering.
- **Scope note**: Offscreen throughput confirms sustained zero-drop completion on M4 Max, not physical VSync pacing or input-to-photon latency; none of the four hybrid rows met the strict original Stage 1 p95 latency gate.
- **Full reports**:
  - [ANE + Metal 4 M4 Max Release Report](benchmarks/ane-hybrid-m4max-report.md)
  - [Real-PS5 Motion-Contour & Flicker Report](benchmarks/jello-distortion-report.md) (`New 0.50×` cut full MSE by 47.7% and silhouette MSE by 42.1% vs. legacy `0.25×` bilinear)
  - [5K Spatial Scaling & MJPEG Restoration Report](benchmarks/ps5-clip-quality-report.md) (`Lanczos3-AR + 15% sharpen`: `99.96 VMAF-NEG`)
  - [Studio Display XDR EDR Calibration Report](benchmarks/xdr-edr-calibration-report.md)
  - [Fast-Motion Anti-Jello Fallback Report](benchmarks/fast-motion-fallback-report.md)
  - [Stage 1 Baseline Report](benchmarks/l1-m4max-report.md) · [Model Export & Optimization Matrix](tools/rife_export/README.md)

---

## Build and Launch

Requires **Apple Silicon**, **macOS 27+**, and the **Swift 6.4 toolchain** (macOS 27 SDK). Python is used only once to export RIFE v4.26 model weights; the packaged app runs entirely on Apple frameworks.

```sh
# 1. Export RIFE v4.26 models (one-time; skip if using passthrough only)
cd tools/rife_export
uv sync --locked --python 3.11
uv run --locked acquire.py --version v4.26
uv run --locked export_ane_split.py --scale all
uv run --locked variants.py v426 4k compact_batch
uv run --locked variants.py v426 4k-scale033 compact_batch
uv run --locked variants.py v426 4k-scale05 compact_batch
uv run --locked variants.py v426 1440p compact_batch
cd ../..

# 2. Build Release and package a locally signed Vaelis.app
./tools/package_app.sh

# 3. Launch
open Vaelis.app
```

`./tools/package_app.sh` compiles Release, generates the app icon, bundles only the installed production RIFE v4.26 models (pass `--coreml-only` to omit optional Metal 4 ML packages), and ad-hoc signs `Vaelis.app` for local use. Model weights (`models/weights/`) and generated `.app` bundles are gitignored.

On first launch, macOS requests **Camera** permission (for UVC video capture) and **Microphone** permission (for USB HDMI audio). Denying audio does not block video. If no capture card is connected yet, Vaelis shows a status card with **Retry** and **Settings** rather than silently falling back to synthetic footage.

---

## Keyboard Shortcuts

| Shortcut | Action |
|---|---|
| `⌘,` | Open Settings (**Capture** applies on confirmation; **Video / Audio / General** apply live) |
| `H` | Toggle real-time telemetry HUD & frame-time graphs |
| `/` | Toggle **Original \| Vaelis** split-screen comparison |
| `[` / `]` or drag | Move the split-screen comparison divider |
| `E` | Toggle EDR Auto-HDR (Inverse Tone Mapping) |
| `C` | Cycle output color space (`Rec.709` / `sRGB` / `Display P3`) |
| `R` | Toggle UVC input range (`Limited 16–235` / `Full 0–255`) |
| `M` | Toggle HUD / static-region protection |
| `⌘⇧H` | Edit custom HUD protection boxes directly on the preview |
| `A` | Mute or unmute console audio |
| `F` | Toggle fullscreen |
| `⌘S` | Save a physical-resolution PNG (up to 5K; SDR or HDR PQ) to `~/Pictures/Vaelis/` |
| `⌘⇧V` | Start/stop hardware HEVC Main10 MOV recording (video only) to `~/Movies/Vaelis/` |
| `⌘⇧R` | Record a lossless raw UVC clip (`3/5/8 s`) to `~/Movies/Vaelis/` for quality evaluation |

---

## Architecture, CLI & Evaluation Tools

<details>
<summary><strong>Pipeline architecture (Mermaid diagram)</strong></summary>

```mermaid
flowchart LR
    U[USB HDMI • 8-bit SDR] --> Y[AVFoundation / CVMetalTextureCache]
    Y --> RGB[Metal 4 YCbCr decode + MJPEG restoration]
    RGB --> D[GPU duplicate & scene-cut detection]
    D --> F[RIFE v4.26 ANE-split flow + mask]
    F --> W[Native 4K Metal 4 warp + Silhouette Snap + HUD guard]
    RGB --> W
    RGB --> P[Original & generated presentation slots]
    W --> P
    P --> S[Lanczos3-AR or MetalFX → 5K FP16 backing pixels]
    S --> L[CAMetalDisplayLink / optional EDR Auto-HDR]
    A[HDMI audio / CoreAudio AUHAL] --> T[Ch 1–2 stereo + Hermite PI drift + cadence sync]
    T --> O[Selected audio output]
```

Capture buffers stay zero-copy on Apple Silicon unified memory from `CVPixelBuffer` through Metal textures and IOSurface-backed Core ML tensors. Capture settings follow the device's advertised mode hierarchy (resolution → USB transport → pixel format → frame rate).

</details>

<details>
<summary><strong>Command-line options, benchmarks &amp; 2 Hz JSONL telemetry</strong></summary>

```sh
app=./Vaelis.app/Contents/MacOS/VaelisMVP

# List UVC capture devices and advertised raw / mjpeg modes
"$app" --list-devices

# Live 4K60 MJPEG capture with ANE+Metal 0.375x preset (Ch 1-2 stereo default)
"$app" --mode uvc --preset proMaxUltra4K --uvc-transport mjpeg --audio on

# Mix 3.5 mm AUX/party-chat (ch 3-4) with HDMI game audio (ch 1-2)
"$app" --mode uvc --preset proMaxUltra4K --uvc-transport mjpeg --audio on --downmix 4to2

# Synthetic 4K passthrough check
"$app" --mode synthetic --preset zeroLatencyPassthrough

# Reproduce offscreen M4 Max 4K 60->120 benchmark (ANE+Metal 0.375x)
"$app" --benchmark --cadence 60native --backend ane-hybrid --scale 0.375 --frames 60 --report-json /tmp/vaelis-4k120.json

# Run full unit test suite
swift test
```

- **Model lookup order**: `--model PATH`, then `./models/weights/`, then `Vaelis.app/Contents/Resources/models/weights/`, then `~/Library/Application Support/Vaelis/models/`.
- **Audio CLI**: Use `--audio-input` and `--audio-output` with a UID or unambiguous device name, and `--audio-trim-ms` for manual offset.
- **2 Hz Telemetry Log**: Written asynchronously to `~/Library/Logs/Vaelis/session-YYYYMMDD-HHMMSS.jsonl` (symlinked at `latest.jsonl`, retaining the latest 20 sessions). Records `scalerPath`, `metalFXMs` (legacy field for active scaler pass), `displayGpuMs`, `flowMs`, `warpMs`, capture gaps, admission drops, pacing counters (`pendingDiscarded`, `notPresented`, `deferredSubmissions`), `lumaDiff`, and actual audio callback frame counts.

</details>

<details>
<summary><strong>Record &amp; objectively score a real PS5 clip</strong></summary>

During live UVC preview, press **⌘⇧R** (or use **Settings → Capture → Raw Clip Recording**) to save a lossless pre-shader `.vaelisclip` into `~/Movies/Vaelis/`. Export matched 5K SDR sRGB frame sets and score spatial fidelity, leave-one-out interpolation accuracy, and temporal flicker:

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

See [Quality Metrics](docs/QUALITY_METRICS.md) and [Evaluation Tool Dependencies](tools/quality_eval/README.md).

</details>

---

[MIT License](LICENSE) · [Pipeline Interface Contract](docs/INTERFACE_CONTRACT.md) · [Model Export Guide](tools/rife_export/README.md)
