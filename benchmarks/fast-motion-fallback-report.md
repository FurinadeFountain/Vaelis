# Fast-motion fallback and production bundle verification

M4 Max, macOS 27.3, 2026-12-06. The two requested PS5 recordings yielded **0 fallback intervals out of 598**. Six controlled pans induced from those same scenes yielded **6/6**. The locally signed Release application shrank from **468M to 111M** (`du -sh`).

## Flow calibration

Each recording supplied 300 decoded 3840×2160 frames. All 299 adjacent pairs, including duplicates, were evaluated in order using the Core ML GPU ⅓-scale compact-batch model, FP16 capture restoration (auto), native warp, and no HUD protection for this isolated measurement. Fractions are shares of *unpadded* grid cells, not percentages. Percentiles use nearest rank; timing is the fused GPU interval around boundary preparation and native warp, without presentation.

| Clip | Measure | p50 | p90 | p95 | p99 | Max |
|---|---|---:|---:|---:|---:|---:|
| 131611 | Extreme fraction | 0 | 0.00032118056 | 0.00053927954 | 0.0015136718 | 0.0032649739 |
| 131611 | Collapse fraction | 0.0002766927 | 0.0007996962 | 0.0011740451 | 0.0017686632 | 0.0032617187 |
| 131611 | Warp (ms) | 0.493500 | 0.646583 | 0.667208 | 0.675542 | 0.685208 |
| 145752 | Extreme fraction | 0 | 0 | 0.00015407985 | 0.0057986113 | 0.0076215276 |
| 145752 | Collapse fraction | 0.00013671875 | 0.0008409288 | 0.0010904948 | 0.0016623264 | 0.0017740886 |
| 145752 | Warp (ms) | 0.493208 | 0.515792 | 0.665333 | 0.684292 | 0.685500 |

Keep the proposed entry thresholds (extreme ≥0.35 **or** collapse ≥0.15) and exit thresholds (extreme ≤0.22 **and** collapse ≤0.08). Neither clip crossed either entry threshold (0/299 each). These negatives do not establish sensitivity to naturally occurring flow failures. As a separate positive control, the first decoded scene from each clip was translated horizontally by successive native displacements of 128, 160, and 192 px with horizontal wrapping, then held still twice. The *predicted* extreme fractions were 0.9514931 / 0.96615666 / 0.9818392 for 131611 and 1 / 1 / 1 for 145752. Every pan exceeded the entry threshold independently; both sequences held the first stationary interval and resumed interpolation on the second. A synthetic one-directionally inconsistent field, independently of the pan tests, gave collapse fraction 1 and triggered fallback.

The worst-case boundary microbenchmark (4K, ⅓ grid, FP16, all cells both extreme and collapsed) alternated the same mask-packing code with and without the reduction, reversing order each pair. After 12 warmup pairs and 60 measured pairs, baseline p50/p95 were 0.026542/0.027208 ms; with health counting 0.028667/0.029250 ms. Deltas: **+0.002125/+0.002042 ms**. This is GPU execution time, not camera-to-display latency.

## Packaging and validation

The default bundle measured 113392 KiB allocated, with exactly these six top-level weight packages:

```text
rife_v426_scale025_compact_batch.mlpackage
rife_v426_scale033_compact_batch.mlpackage
rife_v426_scale05_compact_batch.mlpackage
rife_v426_1440p_scale025_compact_batch.mlpackage
rife_v426_scale025_compact_packed.mtlpackage
rife_v426_1440p_scale025_compact_packed.mtlpackage
```

- The Core ML-only package measured **87M** with exactly the four Core ML entries. Both flag positions were exercised; an empty-weights staging tree produced an individually named warning for each missing selected model and a valid model-free bundle.
- The on-disk default bundle passed `lipo -archs` (arm64 only), `plutil -lint` (OK), and `codesign --verify --deep --strict` (exit 0; ad hoc local signature). Before/after SHA-256 inventories of all 236 files in the local weights tree matched, with all 36 research and production model packages retained.
- A separate copy of the default app ran from a temporary directory, with working directory `/tmp`, no model override, and 12 measured synthetic pairs per model. All six rows completed inference and resolved a path inside the copied app. These were model-load smoke tests: the independent L1 throughput/latency gate reported FAIL on four rows (4K Core ML ⅓ and ½; both Metal 4 rows), UNVERIFIED on the two Core ML ¼ rows. No physical display-rate claim follows from them.
- Release build passed. Full hardware-enabled suite: **132 passed, 0 failed** (Core 13, Flow 25, Capture 28, Display 41, Audio 25). The live muted GC553G2 → headphones AUHAL test ran at 512, 256 and 128 callback frames with zero underruns/overruns.

Reproduce the full run with the opt-in replay and real audio test enabled:

```sh
VAELIS_FLOW_HEALTH_CLIP="$HOME/Movies/Vaelis/raw-20261206-131611.vaelisclip" \
  VAELIS_AUDIO_HARDWARE_TEST=1 swift test --disable-sandbox
VAELIS_FLOW_HEALTH_CLIP="$HOME/Movies/Vaelis/raw-20261206-145752.vaelisclip" \
  swift test --disable-sandbox --filter FlowTests.replayFlowHealth
swift build -c release --disable-sandbox
./tools/package_app.sh .build/release/VaelisMVP
```

## Files changed

- Packaging: `tools/package_app.sh`; regenerated local artifact `Vaelis.app/`.
- Shared result: `Sources/VaelisCore/Telemetry.swift`.
- Flow: `Sources/VaelisFlow/FlowShaders.swift`, `FlowGPU.swift`, `Metal4FrameWarper.swift`, `FusedFlow.swift`, `Estimators.swift`, `CoreMLFlowEstimator.swift`, `AsyncFlowPipeline.swift`, `FastMotionFallback.swift` (all in the same directory).
- App: `Sources/VaelisMVP/Options.swift`, `VaelisPipelineRunner.swift`, `LiveApp.swift`, `Settings.swift` (same directory). Preferences and game profiles already embed `DesktopControls`.
- Tests: `Package.swift`, `Tests/VaelisFlowTests/FlowHealthTests.swift`, `Tests/VaelisFlowTests/FlowHealthTimingTests.swift`.
- Documentation: `README.md`, `README.zh-CN.md`, `benchmarks/fast-motion-fallback-report.md`.
