# RIFE flow and mask export

This is a **quality baseline** for Vaelis, not a synthesized-frame model. It runs all five trained IFBlocks at a fixed midpoint and returns their final displacement and sigmoid mask. Eight internal feature warps (two inputs × four refinement stages) remain necessary for flow estimation. The final RGB warp and blend are **not** in either exported network.

## Reproduce on an Apple Silicon Mac

From this directory:

```sh
uv sync --locked --python 3.11
uv run --locked acquire.py --version v4.26
uv run --locked export.py --scale 0.25
uv run --locked export.py --scale 0.5
uv run --locked validate_export.py --scale 0.25
uv run --locked validate_export.py --scale 0.5
./build_mtlpackage.sh
uv run --locked validate_export.py --scale 0.25 --units METAL4
uv run --locked validate_export.py --scale 0.5 --units METAL4
```

Checkpoint, verified upstream code, Core ML packages and Metal packages belong in the gitignored `models/weights/` directory. The default exports are `rife_v426_scale025.mlpackage` and `rife_v426_scale05.mlpackage`; the builder writes the corresponding `.mtlpackage` names beside them. The validator accepts `--warmup`, `--runs` and `--units CPU_AND_NE CPU_AND_GPU ALL`. Each JSON line contains full-precision errors and timings. Re-running the exporter replaces its generated package. Python 3.11, PyTorch 2.7.0, coremltools 9.0 and NumPy 1.26.4 are locked for darwin/arm64. No Python dependency is needed by the Swift app.

The converter uses static FP16 MultiArray I/O, ML Program format and a `macOS15` minimum target, the highest of the tested targets accepted by both toolchains. The baseline exporter is v4.26-only; the optimization matrix below uses each verified Lite release’s own IFNet. The midpoint is baked in; there is no third tensor or dynamic shape.

## ANE-split 4K bundles

From this directory, export all three scales or select `--scale 0.33`, `0.375`, or `0.5`:

```sh
uv run --locked export_ane_split.py --scale all
uv run --locked validate_ane_split.py --scale all --clip path/to/gameplay.vaelisclip --pair-starts 0 50 100
```

The exporter verifies the official v4.26 files, folds each ResConv in FP32, and retains 20 channels before the final pixel shuffle (five after it). It reads back the static FP16 interfaces of all six packages before publishing each bundle by atomic directory rename or exchange.

| Bundle under `models/weights/` | 3840×2160 content resized to | Zero-padded grid (right/bottom) |
|---|---:|---:|
| `rife_v426_scale033_ane_split/` (exactly ⅓) | 1280×720 | 1280×768 |
| `rife_v426_scale0375_ane_split/` (⅜) | 1440×810 | 1472×832 |
| `rife_v426_scale05_ane_split/` (½) | 1920×1080 | 1920×1088 |

Each directory contains `manifest.json` (schema version 1) and six sibling `.mlpackage` directories. The manifest records the model version, scale tag, native/content/padded dimensions, and pyramid. Its `subgraphs` object is keyed by module name; each entry has a relative `package` filename and singular `input` and `output` objects with `name`, `dtype` and static NCHW `shape`.

| Module | Input → output | Spatial grid |
|---|---|---|
| `encode_single` | `img` (3) → `features` (4) | Full padded grid, one frame per call |
| `block0` | `x` (15) → `raw` (13) | Padded grid / 16 |
| `block1`, `block2`, `block3` | `x` (28) → `raw` (13) | Padded grid / 8, / 4, / 2 respectively |
| `block4` | `x` (28) → `raw` (5) | Full padded grid |

Block input order is earlier/later RGB (3+3), earlier/later encoder features (4+4), and midpoint time (1). Refinements use warped RGB/features and append previous mask logit (1), private features (8), and flow in block-grid pixels (4). Raw channels are delta flow (4), mask logit (1), then features (8, absent in block4). Outside Core ML, upsample each delta to the padded grid, multiply by its pyramid factor and add to accumulated flow; replace the logit/features and apply sigmoid only to the final logit.

On M4 Max, the CPU+Neural Engine compute plan preferred the ANE for **117/117 executable ops at each scale** (encoder 7; five blocks × 22; constants excluded). This is placement, not measured utilization. The validator runs the on-disk models with that policy, using PyTorch for inter-stage resampling and FP16 storage boundaries. It compares content-region flow, mask and FP32 midpoint RGB with unmodified FP32 IFNet on identical FP16-rounded inputs, checks padded outputs for NaN/Inf, and requires RGB parity ≥55 dB. It tests model agreement, not Swift/Metal integration or native 4K render quality.

Recorded 4K PS5 pairs, in order: 27704→27705, 27754→27755, 27804→27805. All nine comparisons returned zero NaN/Inf.

| Scale tag | Flow MAE (grid pixels) | Mask MAE | RGB PSNR (dB) |
|---|---|---|---|
| 033 | 0.00335 / 0.00358 / 0.00330 | 0.00402 / 0.00400 / 0.00307 | 67.81 / 62.76 / 62.76 |
| 0375 | 0.00337 / 0.00371 / 0.00368 | 0.00428 / 0.00450 / 0.00328 | 68.76 / 67.60 / 61.21 |
| 05 | 0.00399 / 0.00380 / 0.00399 | 0.00420 / 0.00479 / 0.00371 | 66.32 / 73.08 / 58.07 |

## Model provenance

The [official Practical-RIFE model list](https://github.com/hzwer/Practical-RIFE/blob/bbfd2ea90910789a860ea3e2b32a240cd577b75e/README.md#trained-model) identifies the [September 21, 2024 v4.26 release](https://drive.google.com/file/d/1gViYvvQrtETBgU1w8axZSsr7YUuw31uy/view) and applies the repository's MIT license to its model links. The baseline uses the original checkpoint, not a mirror or converted model. The archive's `RIFE_HDv3.py` still says `self.version = 4.25`; v4.26 is identified by the published release and checkpoint, not this stale attribute.

| Source / member | SHA256 |
|---|---|
| [Official archive, RIFEv4.26_0921.zip](https://drive.usercontent.google.com/download?id=1gViYvvQrtETBgU1w8axZSsr7YUuw31uy&export=download&confirm=t) | `c2452dd2b244947d4be580156bbead60d6b72af5736860f7d6b3f99648c9c4cc` |
| `train_log/flownet.pkl` | `45c7f74156704769dc9f85cfcaf8552e1e926f9399dcfa3a553dee88fac6f53f` |
| `train_log/IFNet_HDv3.py` | `655b4c772b037967b86c2dd31c8fa3b5323b79dd9a0e0088708d89149bbc8a32` |
| `train_log/RIFE_HDv3.py` | `81bbd0648e499de79e44768d284005d9d57d0f6eb7c30adae407f22675055730` |
| [Upstream model/warplayer.py, pinned commit](https://raw.githubusercontent.com/hzwer/Practical-RIFE/bbfd2ea90910789a860ea3e2b32a240cd577b75e/model/warplayer.py) | `feb3af9475b724749b023d1913c3b135431eff13d0045b8efb472a699058385f` |

The downloader checks these observed digests before importing any release code or loading weights. It permits only the named archive members. PyTorch uses `weights_only=True` and a strict state-dict load after removing the distributed prefix and the two release training-only branches (`teacher`, `caltime`).

## Tensor and Metal sampling contract

| Scale | RGB content W×H | Padded W×H | Bottom padding |
|---|---|---|---:|
| 0.25 | 960×540 | 960×576 | 36 |
| 0.5 | 1920×1080 | 1920×1088 | 8 |

Resize native RGB to **content** dimensions, then zero-pad at the right/bottom, preserving the top-left origin. The two release shapes need no right padding. Vaelis `--scale` changes the input grid, **not** RIFE's internal stage scales; the release inference schedule is always `[16, 8, 4, 2, 1]` on that grid.

| Name | Static layout | Semantics |
|---|---|---|
| `img0`, `img1` | FP16 [1, 3, H_pad, W_pad] | Earlier and later RGB; each channel in [0, 1] |
| `flow` | FP16 [1, 4, H_pad, W_pad] | [dx₀, dy₀, dx₁, dy₁] in pixels at the padded model grid |
| `mask` | FP16 [1, 1, H_pad, W_pad] | Already sigmoid-activated weight of frame 0 |

At a midpoint output pixel center `p=(x,y)`, sample the **earlier** image at `p + flow[:2]` and the **later** image at `p + flow[2:4]`. Positive dx reads to the right and positive dy reads downward. The contract labels `flow_01` / `flow_10` identify these two channel pairs; neither is an endpoint-to-endpoint forward tracking vector. For a uniform object moving eight pixels right from frame 0 to 1, ideal midpoint offsets are (−4,0) and (+4,0). Do **not** multiply them by 0.5 again.

The upstream `warp()` adds offsets to an align-corners grid (normalized displacement `2*dx/(W-1), 2*dy/(H-1)`) and uses bilinear sampling with border replication. In pixel coordinates the same rule is simply `source = p + offset`. The original final image is `warped0 * mask + warped1 * (1 - mask)`. The source returns raw mask logits alongside `merged`; it applies sigmoid once inside this blend. The exported head returns that **activated** mask.

For the native 4K Metal warp, sample the **unpadded content** region of the field and mask. Map native pixel index `p` to field index `(p + 0.5) * contentSize / nativeSize - 0.5`, clamped to the content edges before filtering. Scale displacement per axis by `nativeSize / contentSize` (2× or 4× here), add to `p` in FP32, and sample the native image. A normalized Metal texture sampler takes `(sourcePixel + 0.5) / nativeSize` with linear filtering and clamp-to-edge. Do not stretch the padded rows into the image, scale dy by 2160/576, or use the model's normalized align-corners coordinates directly as normalized Metal UVs.

## Verification

The deterministic fixture combines translated fine texture and a two-pixel checkerboard with an independently moving occluder and a static, sharp crosshair. Both paths see the same input values (rounded once to FP16); the reference runs the unmodified IFNet and warp in PyTorch FP32 on CPU. The validator checks the wrapper against the upstream final flow and sigmoid mask, then independently reconstructs RGB using integer texel indices and four bilinear taps. RGB MAE and PSNR (peak 1) are measured over content only, against upstream `merged[-1]`; flow/mask errors and finite/range checks include the full padded grid. PSNR is **export parity**, not interpolation quality against a true intermediate exposure.

### Metal 4 compatibility

The same ML Program is the input for both backends. All 63 convolution/deconvolution weight tensors and all four interface tensors are FP16. Conversion uses FP16 compute with a targeted exception for residual additions in blocks 2 and 3; preserving these sums improved the repetitive-texture parity under the CPU+NE policy. The sampler computes integer texel addresses and interpolates the four samples using the fractional part of the displacement, avoiding an absolute FP16 coordinate grid. Its 32 MIL gather operations are the eight internal bilinear warps, not 32 image synthesis passes.

Two toolchain failures matter when reproducing this build:

- With coremltools 9.0's highest target, macOS26, Xcode 27.2's Metal package builder rejected `ios19.slice_by_index`. The macOS15 ML Program opset works; the **Metal 4 runtime still requires macOS 26+**. A second issue was invisible at build time: the package containing dynamic `resample` was created and opened as a Metal library, but constructing the M4 ML pipeline state failed at `mps.sample_grid`. Changing the grid to FP16 alone did not fix it. The canonical graph therefore uses four border-clamped gathers per warp.
- Xcode 27B47's separately mounted Metal component searched for `coremlcompiler` in a nonexistent sibling toolchain. The build script tries [Apple's standard invocation](https://developer.apple.com/documentation/metal/running-a-machine-learning-model-on-the-gpu-timeline) first. Only for this exact missing-compiler diagnosis does it stage an unchanged copy of the Apple builder with links to the two active toolchains; it changes no Xcode or system installation. Compiler and graph failures remain errors.

On this host both `.mtlpackage` directories load directly through `MTLDevice.makeLibrary(URL:)`. Their `main` functions compile to real Metal 4 ML pipeline states. Reflection gives tensor bindings `img0=0, img1=1, flow=2, mask=3`; query reflection rather than depending on that ordering. The optional `--units METAL4` check dispatches each network, waits for command completion and evaluates the actual returned tensors against the same PyTorch reference. Its file I/O and CPU readback exist **only** in the offline validator.

### M4 Max baseline

M4 Max (40-core GPU, 128 GB), macOS 27.3 (26C5056a), Xcode 27.2 (27B52), Metal Toolchain 27B47. Run begun 2026-12-05, Asia/Shanghai. Core ML timings are wall-clock latency around synchronous Python `MLModel.predict` (3 warm-ups, 10 measured calls per row); compile/load are excluded, while Python tensor bridging and returning full outputs are included. They are not native GPU/ANE kernel timings. Compute-unit settings are allowed-device policies, not measured placement or utilization. The Metal 4 rows are independent dispatch parity checks, not timing estimates. Full-precision results and individual timed samples are in [m4max-baseline.json](m4max-baseline.json).

| Scale | Execution | Flow MAE (px) | Flow max (px) | Mask MAE | RGB MAE | RGB PSNR (dB) | Predict p50 / p95 (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| 0.25 | CPU + NE | 0.004937 | 0.614896 | 0.002529 | 0.001169 | 43.71 | 149.55 / 154.12 |
| 0.25 | CPU + GPU | 0.001965 | 0.160723 | 0.000721 | 0.000470 | 52.79 | 18.35 / 19.25 |
| 0.25 | ALL | 0.004121 | 0.585500 | 0.002201 | 0.000997 | 45.32 | 46.23 / 47.26 |
| 0.25 | Metal 4 | 0.001965 | 0.160723 | 0.000721 | 0.000470 | 52.79 | — |
| 0.5 | CPU + NE | 0.008340 | 1.430544 | 0.002680 | 0.002373 | 36.72 | 643.05 / 665.24 |
| 0.5 | CPU + GPU | 0.005725 | 1.187550 | 0.000910 | 0.001913 | 39.26 | 60.26 / 63.11 |
| 0.5 | ALL | 0.007659 | 1.414919 | 0.001717 | 0.002272 | 37.08 | 145.95 / 148.98 |
| 0.5 | Metal 4 | 0.005725 | 1.187550 | 0.000910 | 0.001913 | 39.26 | — |

All eight rows had **zero NaNs/Infs** and mask min/max **0.0 / 1.0**. The independent pixel-space warp/blend, fed the original **FP32** field/mask, differed from the original final merge by RGB MAE **0.000001766** (quarter) and **0.000003911** (half). The FP32 four-tap head itself differed from upstream by flow MAE **0.00000808 / 0.00002606 px**, respectively. The upstream grid normalizes and denormalizes absolute coordinates; the explicit texel taps are algebraically equivalent but do not reproduce that FP32 rounding bit for bit. Average errors do not erase the half-scale local flow outliers.

The fastest measured canonical Core ML path is CPU + GPU. At half scale, 60.26 ms for inference plus bridging alone exceeds Track A's 20 ms total budget. Quarter scale's 18.35 ms already exceeds Track B's 10 ms flow+warp budget. Neither is a measurement of a live 4K/5K pipeline; native command-buffer timing and optical latency on real captures remain open. A diagnostic Core ML-only `grid_sample` graph had lower Python GPU medians (9.82 / 30.70 ms for quarter / half) but **failed** Metal 4 pipeline creation, so it was not published under either production name.

| Artifact under models/weights/ | Package payload bytes (sum of files) |
|---|---:|
| rife_v426_scale025.mlpackage | 11,598,720 |
| rife_v426_scale05.mlpackage | 11,604,730 |
| rife_v426_scale025.mtlpackage | 11,370,100 |
| rife_v426_scale05.mtlpackage | 11,376,003 |


## Native optimization matrix (M4 Max, 2026-12-06)

The fastest parity-preserving 4K inference graph in the comparison is **v4.26 compact-batch on Core ML CPU + GPU: 5.677 ms median, 7.729 ms p95**. It retains the full trained model’s midpoint mapping. Its exported field differs from the official FP32 field by **0.001894 px MAE**, and its synthesized midpoint agrees at **54.81 dB PSNR** on the fixed fixture. The best directly dispatchable Metal 4 graph is **v4.26 compact-packed: 7.020 / 9.124 ms GPU time**. Neither isolated result certifies the full 120 Hz pipeline.

### Same weights, faster refinement

- **Grid sample:** The official IFNet uses flow-dependent bilinear coordinates. On Core ML, retaining FP32 coordinates is essential: casting the absolute sampling grid to FP16 gave only 31.56 dB at 4K, although all outputs were finite. The published `_gridsample.mlpackage` keeps the checkpoint and all five stages, with 52.60 dB agreement. We did not find bitwise FP32 equivalence; “same weights” is not “zero numerical error.”
- **Packed gather:** Store the four border-replicated feature neighbors together once per input. One dynamic gather then supplies all four taps for each refinement warp (8 feature gathers instead of 32 for v4.26). This algebraic rewrite runs on the real Metal 4 ML encoder. No tiling or lower flow scale is involved.
- **Compact graph:** At an even integer bilinear reduction, only the central 2×2 texels in each source cell contribute. Evaluate precisely those warped locations before decimation; fold each ResConv’s learned channel scale and identity connection into its 3×3 kernel; omit the final block’s eight unused refinement channels. `_compact_batch` also runs the two input encoders and paired feature samplers as batches of two **inside** the graph; both external inputs remain batch one. `_compact_packed` applies sparse evaluation to packed gathers for Metal. Official forward vs. wrapper FP32 MAE is checked before benchmarking.
- **Metal runtime limit:** Xcode 27.2 built the dynamic Core ML resample into a Metal package, but the actual M4 pipeline-state compiler rejected `mps.sample_grid`: “Operation is not supported because non constant parameters are used.” The working single-graph alternative is the packed-gather lowering, not a faster dynamic resample opcode. Splitting the five blocks and inserting native texture warps remains an unmeasured option for moving more work onto a single GPU timeline; this matrix does not assign it a latency.

### Native Swift timing and fixture results

Both image inputs and both outputs are FP16, fixed NCHW. “4K” is a 960×576 flow tensor (540 content rows); “1440p” is 640×384 (360 content rows). Each cell below is **warm p50 / p95 ms** in a separate 100-call run after 12 warm-ups. Metal 4 uses hardware commit-feedback timestamps; Core ML uses native synchronous Swift prediction wall time with preallocated output backings and the `.cpuAndGPU` policy. Those clocks are different. The [JSON matrix](optimization-matrix.json) includes Metal host wall times too, every native timing sample, exact errors, reference comparisons, and offscreen pipeline trials. No Python prediction or tensor I/O is in either timed loop.

| Model / graph | Backend | 4K p50 / p95 | 1440p p50 / p95 | 4K flow MAE (px) | 4K own / v4.26 RGB PSNR (dB) |
|---|---|---:|---:|---:|---:|
| 4.26 four-tap | Metal 4 | 22.974 / 27.895 | 7.093 / 9.196 | 0.001965 | 52.79 / 52.79 |
| 4.26 four-tap | Core ML GPU | 24.457 / 29.372 | 8.428 / 10.477 | 0.001965 | 52.79 / 52.79 |
| 4.26 FP32 grid | Core ML GPU | 8.695 / 11.203 | 4.136 / 6.257 | 0.001990 | 52.60 / 52.60 |
| 4.26 FP16 grid (diagnostic) | Core ML GPU | 6.866 / 9.386 | 3.973 / 5.984 | 0.034127 | 31.56 / 31.56 |
| 4.26 packed | Metal 4 | 9.648 / 12.083 | 4.774 / 6.783 | 0.001965 | 52.79 / 52.79 |
| 4.26 packed | Core ML GPU | 10.891 / 12.285 | 5.441 / 7.476 | 0.001965 | 52.79 / 52.79 |
| 4.26 compact-packed | Metal 4 | 7.020 / 9.124 | 3.918 / 5.791 | 0.001907 | 54.32 / 54.32 |
| 4.26 compact-packed | Core ML GPU | 8.321 / 10.251 | 4.533 / 6.413 | 0.001907 | 54.32 / 54.32 |
| 4.26 folded grid | Core ML GPU | 6.614 / 8.602 | 3.871 / 13.968 | 0.001903 | 54.60 / 54.60 |
| 4.26 compact | Core ML GPU | 5.909 / 8.024 | 4.074 / 5.567 | 0.001894 | 54.81 / 54.81 |
| 4.26 compact-batch | Core ML GPU | 5.677 / 7.729 | 3.973 / 5.777 | 0.001894 | 54.81 / 54.81 |
| 4.25-lite four-tap | Metal 4 | 17.181 / 18.945 | 7.035 / 8.957 | 0.003572 | 59.07 / 18.30 |
| 4.25-lite four-tap | Core ML GPU | 17.694 / 19.377 | 7.852 / 9.438 | 0.003572 | 59.07 / 18.30 |
| 4.25-lite FP32 grid | Core ML GPU | 8.229 / 9.511 | 3.828 / 5.887 | 0.003447 | 59.78 / 18.30 |
| 4.25-lite FP16 grid (diagnostic) | Core ML GPU | 7.669 / 8.946 | 3.696 / 5.708 | 0.061264 | 33.41 / 18.28 |
| 4.22-lite four-tap | Metal 4 | 12.747 / 14.469 | 7.051 / 9.590 | 0.001413 | 70.38 / 16.07 |
| 4.22-lite four-tap | Core ML GPU | 13.433 / 14.416 | 8.483 / 10.744 | 0.001413 | 70.38 / 16.07 |
| 4.22-lite FP32 grid | Core ML GPU | 6.683 / 8.704 | 4.538 / 7.419 | 0.001405 | 70.44 / 16.07 |
| 4.22-lite FP16 grid (diagnostic) | Core ML GPU | 6.286 / 8.326 | 3.997 / 6.216 | 0.035631 | 42.61 / 16.07 |

All 38 native backend/shape measurements returned **zero NaNs and zero infinities**. Reject the six FP16-grid diagnostic rows: each missed the established mask or RGB parity gate. All 32 other rows passed. RGB PSNR is on **unpadded model-grid RGB** synthesized with the reported backward flow and image-0 sigmoid weight, not a captured 4K display or a ground-truth motion score. The Lite FP32 models themselves agree with v4.26 FP32 at 18.29 / 16.07 dB (4.25-lite / 4.22-lite; 4K setting); their high *own*-reference PSNR measures conversion fidelity, not superiority. This is one deterministic texture/checkerboard/occluder/static-HUD fixture.

### Official Lite releases and reproducibility

The [release list at the pinned Practical-RIFE revision](https://github.com/hzwer/Practical-RIFE/blob/bbfd2ea90910789a860ea3e2b32a240cd577b75e/README.md#trained-model) links both archives. The loader verifies the archive and selected members before importing each release’s **own IFNet**, loads its inference weights with `strict=True`, and uses the release wrapper’s inference pyramid (not the default in the IFNet signature). [lite-releases.json](lite-releases.json) records the exact download URLs and archive, IFNet, wrapper, and checkpoint SHA256s.

| Release | Official checkpoint SHA256 | Inference pyramid |
|---|---|---|
| [4.25-lite](https://drive.google.com/file/d/1zlKblGuKNatulJNFf5jdB-emp9AqGK05/view) | `81cdba223fe72a120130cc8552e5d2ecac824259d406f0c15323b3decf96b8b1` | 32, 16, 8, 4, 1 |
| [4.22-lite](https://drive.google.com/file/d/1Smy6gY7BkS_RzCjPCbMEy-TsX8Ma5B0R/view) | `8f6fb9105ba9e946762ee7190acbca3ca1cf14193eb81ca0955d492fb8558692` | 8, 4, 2, 1 |

4.25-lite’s first block needs a 128-aligned internal extent. For the 960×576 ABI the graph pads to 1024×640 with zeros and returns cropped fields in the unchanged coordinate system; 640×384 already meets its alignment. The independent FP32 reference uses the same extra boundary. v4.26 and 4.22-lite need no extra pad at either size.

From this directory, after installing the locked environment and with the existing v4.26 quarter-scale baseline available:

```sh
# Rebuild the optimization candidates, run Swift timing, and check actual returned tensors.
OMP_NUM_THREADS=4 uv run --locked measure_variants.py --export

# Remeasure without exporting; additionally check the integrated synthetic pipeline.
OMP_NUM_THREADS=4 uv run --locked measure_variants.py --pipeline-binary /path/to/release/VaelisMVP

# Reproduce just the fastest 4K candidate.
uv run --locked variants.py v426 4k compact_batch
```

All generated packages remain under gitignored `models/weights/`; `--export` skips the protected quarter-/half-scale baseline builds. The six rejected FP16 grids and failed Metal resample probe are isolated in `models/weights/diagnostics/`, not alongside the usable packages.

### Deployment decision

The graph result and the application result differ. The Swift microbenchmark dispatches the next prediction only after the preceding one completes. The live-rate synthetic runner admits up to two pairs, preprocesses the frames, packs tensors, warps the midpoint, and runs 5K MetalFX on both midpoint and original. Its Track A gate uses **p95 admission-to-scaled-midpoint**; Track B uses **p95 pair flow+warp wall**. Do not add independent p95 stage times or call offscreen completions VSync presentations.

| Track | Pairing to retain | Native inference p50 / p95 (ms) | 300-pair integrated result | Decision |
|---|---|---:|---|---|
| A: 4K 30→60 | v4.26 compact-batch / Core ML GPU | 5.677 / 7.729 | Scaled midpoint p95 **24.61 ms**, 58.96 offscreen FPS, 10 dropped slots | Quality-first model; the integrated path misses both 20 ms and 12 ms. No tested pairing qualifies for release. |
| B: 4K 60→120 | v4.26 compact-packed / Metal 4 | 7.020 / 9.124 GPU | Pair flow+warp p95 **13.19 ms**, 120.02 offscreen FPS, zero drops | Best 300-pair throughput with full v4.26; misses the 10 ms latency gate. Core ML compact-batch was faster in isolation but gave 15.37 ms p95 and 16 drops in the runner. |
| B fallback: 1440p 60→120 | v4.26 compact-batch / Core ML GPU; compact-packed if a Metal timeline is required | 3.973 / 5.777; Metal 3.918 / 5.791 | Pair flow+warp p95 **13.20 ms** (Core ML) / **17.51 ms** (Metal); 12 / 2 drops | Both meet the 7 ms **inference** target at p95; neither passes the integrated gate. Expose the resolution explicitly. |

The native GPU timeline is a real alternative to the 32-gather baseline. The next integration question is where time accumulates **between** the model and the pair completion: e.g., at 4K Track B, Metal compact-packed reported 10.15 ms flow-stage p95 versus 13.19 ms pair wall p95. The 120-pair 4K Track B identity control itself lost eight slots despite a 2.47 ms pair-wall p95, so not every dropped slot can be attributed to IFNet. The 1440p identity control lost none (1.38 ms p95). Neither control measures input-to-photon latency.

The complete matrix includes independent 120-pair trials of compact, compact-batch, compact-packed, unmodified-weight grid-sample and identity, plus 300-pair repeats of the two finalists. The machine was in normal desktop use. An earlier isolated pass (also in JSON) illustrates the spread: the canonical 4K Metal four-tap graph measured 13.66 ms GPU median then 22.97 ms on the confirmation pass. Use the native results to choose graphs, not as a desktop scheduling guarantee. The Core ML compute plans for canonical grid-sample and compact-batch prefer the GPU for convolution and resampling; they do not supply hardware timestamps or utilization.
