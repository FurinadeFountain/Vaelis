# Vaelis — Project AGENTS.md

## 1. Project Identity & Goal

**Vaelis** is an open-source, **Apple Silicon–native (ARM64)** macOS desktop application for ultra-low-latency console gameplay over USB HDMI capture cards (PS5 / Switch / Xbox), combining:

1. **Zero-Copy Capture & Display**: `AVFoundation` + `CVMetalTextureCache` direct YCbCr (`420v` / `yuvs`) ingestion and `CAMetalLayer` presentation with native macOS rounded windows, aspect-ratio locking, and `CoreAudio` low-latency audio passthrough (with optional multi-channel downmix).
2. **High-Resolution Optical-Flow Frame Generation (Bypassing `VTFrameProcessor` 1080p Cap)**: Real-time **30 → 60 FPS** (for 30 FPS console titles such as *GTA VI*) and **60 → 120 FPS** (for 60 FPS console titles such as *Genshin Impact* on 120 Hz ProMotion / Studio Display XDR) interpolation that estimates optical flow at reduced scale (`scale = 0.5` or `0.25` via CoreML/ANE or Metal FP16, e.g., RIFE-lite) and performs **native 4K pixel warping & occlusion blending directly on full-resolution Metal textures**, avoiding the severe blur caused by 1080p downscale-and-reupscale black-box APIs.
3. **HUD / Static-Region Protection**: Configurable masking or static-pixel confidence gating to suppress ghosting/warping around minimaps, crosshairs, and UI text.
4. **5K / XDR-First Presentation**: Native `MTLFXSpatialScaler` adaptive upscaling directly to physical window pixel dimensions (e.g., `5120×2880` on Studio Display XDR without intermediate 4K non-integer scaling), explicit Limited (VideoRange 16–235) vs. Full (0–255) YCbCr matrix control, and optional **macOS EDR inverse tone mapping (Auto-HDR highlight lift)**.

## 2. Reference Hardware, Target Tier & Platform Constraints

All benchmarks and MVP gates are anchored on the author's primary development rig (recorded 2026-12-05):

- **Host**: Apple M4 Max, macOS 27.3+ (must be 100% native `arm64`, zero Rosetta 2 / x86_64 dependencies, ready for macOS 28+).
- **Display**: Apple Studio Display XDR (`2560×1440 @ 2×` = `5120×2880` 5K physical pixels, EDR capable).
- **Capture Card**: AVerMedia Live Gamer ULTRA 2.1 (`GC553G2`, `idVendor=0x07ca`, `idProduct=0x2553`), running in **10 Gbps USB 3.2 Gen 2 mode** (`UsbLinkSpeed = 10,000,000,000`):
  - Supported top UVC formats on macOS: `3840×2160 @ 60fps` (`420v`), `2560×1440 @ 144/120/60fps` (`420v`), `2560×1440 @ 60fps` (`yuvs`), `1920×1080 @ 240fps` (`420v`).
  - **Audio**: Exposes dual stereo input streams (`48 kHz`, 2×2ch = 4 channels) on firmware `1.0.8.0+`.
- **Target Compute Tier (GPU & Bandwidth Realism)**:
  - Bypassing `VTFrameProcessor` with **full-resolution 4K Metal Warp + optical-flow inference + 5K MetalFX** is inherently GPU- and memory-bandwidth-intensive (multiple 4K/5K texture reads/writes per frame plus neural flow inference).
  - **Pro / Max / Ultra (`4K 30 → 60 FPS`)**: 200–800 GB/s unified memory bandwidth and 16–80 GPU cores provide headroom for the 33.3 ms inter-frame budget.
  - **Max / Ultra Flagship Tier (`4K 60 → 120 FPS`)**: Halves the inter-frame budget to **16.67 ms** (8.33 ms per presented frame on 120 Hz displays), requiring **ANE + GPU asynchronous pipelining** (ANE computes `scale = 0.25` optical flow while GPU runs 4K Warp & 5K MetalFX) plus VSync-locked `CAMetalDisplayLink` pacing. Despite the tighter budget, 60→120 has half the inter-frame motion displacement and half the added latency (~16.7 ms base vs. ~33.3 ms for 30→60), making `scale = 0.25` flow + 4K Warp especially effective.
  - **Base M-series chips (M1/M2/M3/M4 base, 7–10 GPU cores, ~100–120 GB/s)**: Likely **not** suitable for full 4K native-warp interpolation at 60 FPS (and definitely not 4K 60→120 FPS) without drops. Do not promise 4K native interpolation on base chips; if supported later, require explicit user-selected lighter tiers (e.g., `1080p/1440p` capture, `scale = 0.25` flow, or an optional system `VTFrameProcessor` fallback backend) rather than silent quality degradation.
- **Hard Platform Boundary (Do Not Overpromise)**:
  - On macOS, UVC capture cards (including GC553G2) expose **8-bit SDR (`420v` / `yuvs`, `ITU_R_709_2`, VideoRange 16–235)** only—no 10-bit `P010` native HDR10 stream is available from the device.
  - Therefore, Vaelis must **never** claim "native HDR10 capture" on macOS UVC; HDR-like display enhancement is explicitly scoped as **EDR inverse tone mapping (Auto-HDR)** on SDR input, while keeping `P010` / `BT.2020` extensibility clean in case future capture devices/drivers expose 10-bit streams.

## 3. Competitive Landscape & Technical Baselines (Audited 2026-12-05)

Use these existing tools as concrete comparison baselines during Stage 1 evaluation—do not reinvent already-solved capture lessons blindly:

- **Windows Benchmark**: `Likely7/Veyra-NRVideo` (★6,871) — proves strong community demand for PS5 30 FPS (*GTA VI*) capture-card frame generation.
- **macOS Closed-Source Capture Viewers**: **ConsoleLink**, **Kadr**, **FrameAmp** — all rely on Apple's `VTLowLatencyFrameInterpolationConfiguration`, hard-capped at 1080p interpolation (visibly soft on 5K displays).
- **macOS Open-Source Direct Peers (Early-Stage)**:
  - `k33bs/meyra` (★10, GPL-3.0, ObjC++) — HDMI capture + dither removal + auto Video/Full range + audio delay sync + `/` split compare, but still uses Apple's built-in low-latency interpolator (1080p cap).
  - `M2cha4l/Macap` (★8, MIT, Swift, based on CaptureInterp) — PS5 UVC capture; works around the VideoToolbox size cap via **4-tile / 9-tile splitting** (up to `3200×1800`), at the cost of **70–90 ms added latency**, tile-boundary artifacts, and heavy multi-pass overhead.
  - `Jun-Rex/OpenDuckFrame` (★29, MIT, ObjC++) — general window/video workbench featuring `ODF-VFI` (4-stage structural reduction of RIFE 4.25), not capture-card-first; live Video SR and frame gen are mutually exclusive.
- **Reference Building Block**: `cinemore/rife-metal` (★3, SwiftPM) — native Apple Silicon RIFE using `MPSGraph` inference + custom Metal warp kernels (worth studying for Stage 1 MVP).

## 4. Staged Engineering Plan & L1 MVP Falsification Gate

Do **not** build a sprawling app shell, preferences UI, or packaging pipeline before the core real-time pipeline proves itself on real hardware.

### Stage 1 — L1 Core Pipeline MVP (Falsify Latency, Throughput & Sharpness First)
Build the minimal runnable Swift + Metal + CoreML pipeline targeting a live `3840×2160` capture feed (or synthetic 4K 30fps test loop when no console is attached):
1. **Zero-copy 4K capture → Metal texture** (`CVMetalTextureCache`, proper `420v` VideoRange YCbCr→RGB shader, zero CPU pixel copies).
2. **Automatic Cadence & Duplicate-Frame Detection (30 FPS vs. 60 FPS)**:
   - Consoles running 30 FPS games (e.g., PS5 *GTA VI*) still output a **60 Hz HDMI signal** with every real frame duplicated (`A, A, B, B, C, C`), whereas 60 FPS games (e.g., *Genshin Impact*) deliver unique frames every 16.67 ms (`A, B, C, D`).
   - Implement fast GPU/luma-difference duplicate-frame detection so `Vaelis` automatically distinguishes true 30 FPS (replace duplicate slot → 60 FPS) from true 60 FPS (insert midpoint frame → 120 FPS via `CAMetalDisplayLink` at 8.33 ms cadence).
3. **Real-time optical-flow interpolation prototype (both `30 → 60` and `60 → 120`)**:
   - Convert/export a lightweight RIFE model (e.g., RIFE v4.6 / v4.15-lite / v4.22-lite) to **CoreML FP16 (`.mlpackage`)** or **MPSGraph FP16** with selectable flow scale (`scale = 0.5` for 30→60; `scale = 0.25` for 60→120).
   - Upsample the predicted flow field on GPU and execute **full-resolution 4K backward warp + occlusion mask fusion in Metal Compute Shaders** (preserving native 4K sharpness on static/rigid regions without tiling).
   - Design **ANE / GPU asynchronous pipelining** (overlap flow estimation with MetalFX/presentation) and benchmark compute units (`cpuAndNeuralEngine` vs. `cpuAndGPU` vs. `all`) for real per-frame inference time, warp time, and GPU/ANE utilization.
4. **5K MetalFX display + 120 Hz `CAMetalDisplayLink` Pacing + Telemetry HUD**:
   - Adaptive `MTLFXSpatialScaler` to physical window size (`round(bounds × backingScaleFactor)`), VSync-locked `CAMetalDisplayLink` presentation for even 16.67 ms (60 Hz) / 8.33 ms (120 Hz) pacing, plus real-time HUD printing capture FPS, detected source cadence, presentation FPS, flow inference ms, warp ms, MetalFX ms, and dropped frames.

**L1 Pass Criteria (Before Expanding to Stage 2)**:
- **Track A — `4K 30 → 60 FPS` (in 60 Hz container) on M4 Max**:
  - Flow (`scale = 0.5` or `0.25`) + 4K Warp + 5K MetalFX total processing time **< 20 ms** (target **< 12 ms**) with stable 16.67 ms pacing and zero runaway queue buildup.
- **Track B — `4K 60 → 120 FPS` on M4 Max (120 Hz display)**:
  - Pipelined flow (`scale = 0.25`) + 4K Warp time **< 10 ms** (target **< 7 ms**) so total throughput sustains 120 FPS (two 8.33 ms slots per 16.67 ms input period) without micro-stutter or dropped frames; if 4K 60→120 exceeds budget on M4 Max, record the exact bottleneck and evaluate `1440p 60 → 120` native-warp fallback as a hard data point rather than guessing.
- **Visual Quality Gate (Both Tracks)**:
  - Visual sharpness and latency on 5K display clearly superior to both 1080p `VTFrameProcessor` (`ConsoleLink` / `meyra`) and tiled `VideoToolbox` (`Macap`), with acceptable HUD/motion-edge stability.

### Stage 2 — Full Open-Source macOS App (Only After Stage 1 Passes)
- Clean SwiftUI/AppKit chrome (native rounded corners, aspect-ratio lock, fullscreen, window persistence, live split-screen compare toggle).
- Configurable HUD / static-region protection masks (e.g., minimap/crosshair rectangles + pixel-difference static guard).
- Color pipeline controls (Limited vs. Full YCbCr range auto-detection + override, Rec.709 / sRGB / Display P3, optional EDR Auto-HDR tone-expansion).
- `CoreAudio` low-latency audio passthrough with **automatic audio delay alignment** to match video interpolation latency, hot-plug UID recovery, and selectable multi-channel downmix.
- Explicit hardware-tier presets (Pro/Max/Ultra 4K native warp vs. lighter 1440p/1080p or optional system fallback for base M-series chips).
- Reproducible build, open-source license, model conversion scripts, and side-by-side benchmark documentation for GitHub release.

## 5. Engineering Invariants & Guardrails

- **Apple Silicon Native Only**: Pure `arm64` Swift + Metal + CoreML + AVFoundation + CoreAudio. No x86_64 binaries, no Electron/Qt bloat, no external runtime dependencies for end users.
- **No Silent Quality Fallback**: Never silently downscale input frames, drop to bilinear scaling, or swallow Metal/CoreML errors behind catch-all handlers. Every active resolution, pixel format (`420v`/`yuvs`), compute unit, and scaler path must be explicitly reported in logs and the HUD.
- **Zero-Copy Discipline**: Keep `CVPixelBuffer` → `CVMetalTexture` → `MLMultiArray`/`CVPixelBuffer` (IOSurface-backed) → `MTLTexture` on unified memory; avoid CPU readbacks (`getBytes` / `memcpy`) on the hot video path.
- **Color Range Correctness**: Default to **Limited (VideoRange 16–235)** decoding for `420v`/`yuvs` UVC inputs; never apply Full-range decoding to VideoRange buffers without explicit user override.
- **Git & Workspace Hygiene**: Do not commit large model weights directly to Git (provide reproducible PyTorch → CoreML conversion scripts or GitHub Release asset downloads). Create clean, scoped `git commit` checkpoints and non-force `git push` autonomously at verified milestones; never run `git amend`, `rebase`, `reset`, `stash`, or `push --force` without explicit user instruction.
