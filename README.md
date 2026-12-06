# Vaelis

**English** | [简体中文](README.zh-CN.md)

Play an HDMI console in a native macOS window, with optional frame generation for 30, 40 and 60 FPS games. Vaelis estimates motion on a smaller grid, then warps the **original capture-resolution pixels**. A stationary detail in a 4K frame never makes a round trip through a 1080p image. This avoids both the low-latency VideoToolbox interpolator's 1080p ceiling and the need to split the picture into tiles.

Vaelis targets **Apple Silicon (arm64), macOS 27+, and Metal 4**. The tested GC553G2 delivers **8-bit SDR** on macOS. *EDR Auto-HDR (Inverse Tone Mapping)* lifts highlights on a compatible display; it does not recover an HDR10 signal from the console.

## Build and launch

Build with the Swift 6.4 toolchain and macOS 27 SDK. The runtime uses Apple frameworks; Python is needed only to export models. For hybrid and Core ML GPU playback, generate the split and compact-batch packages from the verified RIFE v4.26 checkpoint:

```sh
cd tools/rife_export
uv sync --locked --python 3.11
uv run --locked acquire.py --version v4.26
uv run --locked export_ane_split.py --scale all
uv run --locked variants.py v426 4k compact_batch
uv run --locked variants.py v426 4k-scale033 compact_batch
uv run --locked variants.py v426 4k-scale05 compact_batch
uv run --locked variants.py v426 1440p compact_batch
cd ../..
swift build -c release
./tools/package_app.sh .build/release/VaelisMVP
open Vaelis.app
```

Alternatively, `./tools/package_app.sh` builds Release before packaging. It generates the Mac icon, bundles only installed production RIFE v4.26 models (4K Core ML at ¼, ⅓ and ½ scale; 1440p Core ML at ¼; 4K and 1440p Metal 4 at ¼; 4K ANE-split bundles at ⅓, ⅜ and ½) and ad-hoc signs the bundle for local use. Pass `--coreml-only` to omit the two Metal 4 packages. Research weights stay in place. You can skip model export for passthrough. Weights and generated apps are not tracked. See the [export guide](tools/rife_export/README.md) for Metal 4 compact-packed, parity checks, model provenance and license information.

On first launch Vaelis looks for the Live Gamer ULTRA 2.1 and connects directly to live UVC capture (triggering macOS Camera permission when needed). If the capture card is unplugged or permission is denied, Vaelis shows a status card with Retry and Settings buttons instead of playing synthetic test footage. macOS calls video capture permission *Camera* and audio input permission *Microphone*. Denying audio does not stop the video. If a model is missing, Settings shows the paths checked; install that package or explicitly select passthrough.

## Choose a hardware preset

The table assumes a fresh configuration (raw USB transport). Changing presets keeps the selected transport when the card supports it at the new resolution.

| Preset | Capture and processing | When to use it |
|---|---|---|
| Pro / Max / Ultra — 4K | 3840×2160, raw by default; ⅜-scale ANE + Metal flow, native 4K warp, gameplay HUD protection | Start here for 4K on a higher-bandwidth Mac. The measurements below are **M4 Max only**. |
| High frame rate — 1440p | 2560×1440 raw 420v, resolution-specific compact-batch model, 120 Hz pacing | A deliberate trade of capture resolution for throughput. Start at 60 Hz input for 60→120 generation. |
| Lightweight — 1080p | 1920×1080, raw passthrough | Starting point for base M-series hardware; no 4K interpolation performance claim. |
| 4K passthrough | No model, midpoint, or interpolation lookahead; the selected scaler still fits the window | Lowest processing delay; target audio delay is zero before manual trim. |

On the 10 Gb/s GC553G2, **advertised format is not delivered frame rate**. Both raw and macOS-decoded Motion JPEG appear as 4K60 `420v`. In a live test raw delivered about **37–38 capture FPS**; explicit `mjpeg/dmb1` delivered about **60**. Motion JPEG is lossy. Choose it or a lower raw resolution yourself; Vaelis never switches transports to hide missed slots.

## Frame path

```mermaid
flowchart LR
    U[USB HDMI • SDR] --> Y[AVFoundation / CVMetalTextureCache]
    Y --> RGB[Metal YCbCr decode at capture resolution]
    RGB --> D[GPU duplicate detection]
    D --> F[RIFE v4.26 reduced-resolution flow + mask]
    F --> W[Native-resolution Metal warp + HUD guard]
    RGB --> W
    RGB --> P[Original and generated presentation slots]
    W --> P
    P --> S[MetalFX or Lanczos3-AR → window backing pixels]
    S --> L[CAMetalDisplayLink / optional EDR]
    A[HDMI audio / Core Audio] --> T[Downmix + cadence-aligned delay]
    T --> O[Selected audio output]
```

The capture GPU reads the driver's surface, converts to a bounded private RGB texture pool and releases the surface. No CPU pixel copy is needed. Duplicate detection distinguishes paired frames in a 60 Hz carrier from unique 60 FPS content. Flow runs on a padded lower-resolution grid; the warp samples the **unpadded content** and blends both native-resolution endpoints. Both scalers target the actual drawable, up to 5120×2880 on the reference screen. In split compare, the left side shows the unprocessed original, the right the processed presentation; enable EDR separately.

New configurations and hardware presets use **Lanczos3-AR + 15% luma anti-ringing sharpen**, with automatic restoration and FP16 processing. On the [PS5 4K60 clip evaluated at 5K](benchmarks/ps5-clip-quality-report.md), this combination scored **99.96 VMAF-NEG** versus **94.98** for MetalFX with no extra sharpening. Existing saved settings are preserved. In **Settings → Video**, switching scalers keeps your sharpen value; **0%–10%** is a useful starting range for MetalFX, which already sharpens.

EDR is off by default. When enabled, it starts at **2.0× highlight boost and 0% P3 gamut vibrance**. Vibrance only expands color above the EDR knee; below-knee colors and neutral grays do not change with the slider. In **Settings → Video**, the [Studio Display XDR presets](benchmarks/xdr-edr-calibration-report.md) at 3× or more active headroom are **Dim Room (1.6× / 0%)**, **XDR Balanced (recommended, 2.0× / 0%)**, and **Vivid HDR (2.5× / 12%)**. At 2× headroom their boosts drop to 1.5×, 1.8×, and 1.9× respectively.

Audio follows the selected console input (not a room microphone) and defaults to system output. Automatic downmix uses the first stereo pair on a stereo source or averages both stereo pairs on four-channel input. Auto sync combines one source-frame interval (33.3, 25 or 16.7 ms) with smoothed measured flow, warp and display GPU time. Passthrough and sync-off use manual trim only. These are software delay targets, not measured end-to-end A/V offsets. CoreAudio requests 128 frames per callback by default; Settings reports the actual input/output callback sizes separately from the sync target.

## Live gameplay controls

In **Settings → Capture**, select 2×, 3× or 4× (`--multiplier 2|3|4`) for 30→60/90/120 FPS. A 40 FPS game in a 120 Hz carrier automatically uses 3×; native 60 FPS is capped at 2×. A detected shot change presents the new original without blending across the cut. For 4K Core ML input, `--scale 0.25|0.33|0.5` selects a compact-batch model: 960×540 for lowest latency, 1280×720 (exactly one third, padded to 1280×768) for 60→120, or 1920×1080 for maximum detail in 30 FPS games. Saved selections are unchanged. Photometric silhouette snapping compares colors at candidate flow locations near motion boundaries before warping the native pixels. The automatic HUD guard checks temporal stability and local contrast so a stationary background does not cut holes in an object moving across it. These are output targets, not throughput guarantees.

The fresh 4K preset uses `--backend ane-hybrid --scale 0.375` (1440×810 flow, padded to 1472×832). Six Core ML convolution modules target the Neural Engine; Metal resamples features and warps the native image. In the [M4 Max Release benchmark](benchmarks/ane-hybrid-m4max-report.md), ⅓ and ⅜ scale delivered **120.02 and 121.16 offscreen FPS** at 60→120. Half scale delivered **59.73 and 121.17 FPS** at 30→60 and 30→120. All four measured 60 pairs with zero dropped slots; the p95 latency gates were not met.

**Settings → Video → Fast-motion anti-jello fallback (AFMF-style)** is on by default. When extreme motion or inconsistent flow spans much of the frame, Vaelis shows only originals for at least two source intervals, then resumes interpolation once motion settles.

In **Video**, fixed pacing is the default. Optional adaptive VRR allows 48 Hz up to the target rate, while still requesting the full target. Optional Bayer dither removal targets dark checkerboard patterns in UVC input. **General** saves named game profiles; apply them there or via **Capture → Profiles**. Vaelis keeps the display and system awake during live capture and releases the activity when capture ends.

## Measured on M4 Max

**Anti-jello pipeline (M4 Max, 40-core GPU, macOS 27.3).** Each Release run used 60 measured source pairs after four warm-ups: 3840×2160 synthetic input → Core ML GPU compact-batch → native warp with silhouette snapping and automatic HUD protection (no rectangles) → 5120×2880 offscreen MetalFX. Times are p50 / p95 in ms.

| Source → output FPS | Flow scale | Flow | Warp | Pair flow + warp wall | First scaled generated frame wall | Offscreen FPS | Dropped slots |
|---|---|---:|---:|---:|---:|---:|---:|
| 60→120 | 1/3 | 9.56 / 11.48 | 0.58 / 0.64 | 10.77 / 12.79 | 12.03 / 14.11 | 121.17 | 0 |
| 30→60 | 1/2 | 18.74 / 20.58 | 0.73 / 0.83 | 20.38 / 22.30 | 21.88 / 23.48 | 59.91 | 0 |
| 30→120 | 1/2 | 16.86 / 17.76 | 2.22 / 2.31 | 20.66 / 21.64 | 21.71 / 22.70 | 120.10 | 0 |

One third cleared the preset gate (≥119.5 offscreen FPS, zero drops, pair p95 ≤13.5 ms). The original Stage 1 target of <10 ms for the pair was not met. The 4× row renders three generated phases and one original per pair; the first-frame wall time is not the completion time for all four. These measurements do not establish physical display pacing. See the [real-PS5 motion-contour and flicker report](benchmarks/jello-distortion-report.md) for paired LOO and alternating sharpness measurements across 1/4, 1/3, and 1/2 flow scales.

**Earlier quarter-scale baseline.** Reference: 40-core GPU, macOS 27.3; 4K synthetic 60 Hz carrier, quarter-scale v4.26 compact-batch on Core ML CPU + GPU, 5K offscreen MetalFX. Stage medians cannot be added to reconstruct a wall-time percentile.

| Measurement | p50 / p95 (ms) | Offscreen FPS | Dropped slots |
|---|---:|---:|---:|
| Isolated Core ML prediction, 100 warm calls | 5.68 / 7.73 | — | — |
| 4K 30→60, admission through scaled midpoint, 120 pairs | 13.74 / 17.40 | 59.85 | 0 |
| 4K 60→120, admission through flow + warp, matched 120-pair run | 8.67 / 11.86 | 121.17 | 0 |
| 4K 60→120, same metric, later 60-pair run | 7.19 / 8.22 | 119.95 | 0 |
| Native 4K warp, later run | 0.31 / 0.34 | — | — |
| 5K midpoint MetalFX, later run | 0.81 / 0.87 | — | — |

The [isolated model matrix](tools/rife_export/README.md#native-optimization-matrix-m4-max-2026-12-06) times predictions without the rest of the app. The [integrated report](benchmarks/l1-m4max-report.md#release-results) contains the matched 120-pair runs and repeatability results. The later 60-pair check (2026-12-05 17:10:35 UTC) measured 6.45/7.15 ms flow and 8.37/9.55 ms through the scaled midpoint. It passed the 10 ms pair budget in that run; the earlier 120-pair run missed it. **119.95 offscreen FPS is not a measurement of physical 120 Hz pacing, input-to-photon latency, or motion-edge quality.**

Separate M4 Max component measurements (not end-to-end latency):

| Component | Wave 1 result |
|---|---|
| FP16 4K→5K scaler only, GPU p50 | Lanczos3-AR **0.938 ms** vs MetalFX **1.535 ms**, 11 warm samples each |
| 4K MJPEG restoration to FP16, GPU p50 | **1.855 → 0.493 ms**; the test patterns showed 93.6% less block-edge contrast and 93.3% smaller sky-band steps |
| Core ML and warp | Adjacent-frame FP16 preprocessing **0.276 → 0.142 ms**; maximum two-pixel step in the HUD contour test **0.2998 → 0.0146** |
| GC553G2 → Studio Display XDR speakers | Muted passthrough, 128-frame input/output callbacks: **2.71 ms** software buffer depth, no underruns or overruns during the check |

Reproduce the later run (the first four completed pairs are warm-ups):

```sh
./Vaelis.app/Contents/MacOS/VaelisMVP --benchmark --cadence 60native \
  --backend coreml-gpu --scale 0.25 --frames 60 --report-json /tmp/vaelis-4k120.json
```

## Settings and keyboard

Capture settings use the selected card’s advertised modes: resolution filters USB transport, transport filters pixel format, and the resulting combination determines capture rates. For example, GC553G2 offers 120 Hz at 1440p with raw `420v`, but not with raw `yuvs` or at 4K. Review the selections, then choose **Apply capture settings**; editing the pickers does not change the live transport. Video and audio controls apply immediately. The window frame and interactive choices are saved locally. Command-line options override saved choices; device enumeration and benchmarks ignore them entirely.

The 2 Hz JSONL log (`~/Library/Logs/Vaelis/latest.jsonl`) records the active `scalerPath`. The legacy `metalFXMs` measures the selected scaler pass; `displayGpuMs` covers the whole display submission and already includes that pass. Each sample also reads the latest capture gaps, rejected output slots, cadence luma difference and actual audio callback sizes. Display counters separate discarded pending slots and unpresented drawables from deferred submissions (not drops). Input readings may be newer than the completed display frame.

| Shortcut in preview | Action |
|---|---|
| H | Show or hide telemetry |
| / | Compare original (left) with processed (right) |
| [ / ] or drag divider | Move the comparison boundary |
| E | Toggle EDR Auto-HDR (Inverse Tone Mapping) |
| C | Cycle Rec.709, sRGB and Display P3 (EDR uses linear Display P3) |
| R | Switch UVC limited/full decoding |
| M | Toggle HUD/static-region protection |
| A | Mute or unmute audio |
| F | Toggle fullscreen |
| ⌘S | Save a PNG at the window’s physical pixel size (up to 5K; SDR or EDR-derived HDR PQ) in `~/Pictures/Vaelis/` |
| ⌘⇧V | Start/stop capture-resolution hardware HEVC Main10 MOV in `~/Movies/Vaelis/` (generated frames included, SDR BT.709, video only; drops under encoder pressure) |
| ⌘⇧H | Edit HUD protection boxes on the preview |
| ⌘, | Open Settings |

```sh
app=./Vaelis.app/Contents/MacOS/VaelisMVP
"$app" --list-devices
"$app" --mode uvc --preset proMaxUltra4K --uvc-transport mjpeg --audio on --downmix 4to2
"$app" --mode synthetic --preset zeroLatencyPassthrough
"$app" --help
swift test
```

Audio is on by default for UVC (routing channels 1–2 HDMI stereo at unity gain; select `--downmix 4to2` only when mixing a 3.5 mm AUX/party-chat feed on channels 3–4) and off for synthetic input. Use `--audio-input` and `--audio-output` with a UID or unambiguous device name, and `--audio-trim-ms` for a manual offset. Headless benchmarks have no audio or display window; the HUD protection shader path is disabled unless `--hud-protect` is supplied. Static-detail protection works even when the mask layout is Off; use `--hud-protect --hud-mask none` to test it alone in a clip export. `--model PATH` selects exactly that package. Otherwise Vaelis checks, in order, `models/weights/` under the current directory, the app's `Contents/Resources/models/weights/`, and `~/Library/Application Support/Vaelis/models/`.

## Record and score a PS5 clip

With live UVC preview running, press **⌘⇧R** or use **Settings → Capture → Raw Clip Recording**. Recording stops after 5 seconds by default (3/5/8 s, 2.8 GB cap); press the shortcut again to stop early. **Open Clips Folder** reveals the losslessly stored, pre-shader capture samples in `~/Movies/Vaelis/`.

For a 4K clip and the matching RIFE v4.26 model, replace the filename below and use new or empty export/report directories. All four runs use the same 5K SDR sRGB grid. The baseline defaults to Lanczos3-AR and 0% sharpening.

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

LOO predicts the held-out odd frames from neighboring even frames. For motion tests, choose gameplay with genuinely distinct source frames; a 60 Hz HDMI signal alone does not establish 60 fps content. See [quality metrics](docs/QUALITY_METRICS.md) and [scoring dependencies](tools/quality_eval/README.md).

[MIT license](LICENSE) · [Pipeline contract](docs/INTERFACE_CONTRACT.md)
