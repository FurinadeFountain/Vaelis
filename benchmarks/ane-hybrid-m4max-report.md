# ANE + Metal on M4 Max

The new Pro / Max / Ultra 4K preset uses **ANE + Metal at ⅜ scale**. It met the preset-selection threshold (≥119.5 offscreen FPS and zero dropped slots) at higher flow resolution than ⅓. Existing selections are not migrated. **None of the four rows passed its L1 p95 latency gate.**

## Release benchmark

Apple M4 Max, macOS 27.3 (26C5056a), 2026-12-06. Locally signed arm64 Release app copied under `/tmp`, one VaelisMVP process at a time; 3840×2160 synthetic 60 Hz BGRA8 input, native warp, 5120×2880 offscreen MetalFX. Each row excludes four warm-up pairs and measures the next 60. Flow is host-observed wall time, not ANE busy time.

| Scale | FPS target | Measured FPS | Drops | Flow p50 / p95 (ms) | Warp p95 (ms) | Pair flow + warp p95 (ms) | First scaled generated frame p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0.33 | 60→120 | 120.0216 | 0 | 8.788 / 10.937 | 0.714 | 11.822 | 13.733 |
| 0.375 | 60→120 | 121.1577 | 0 | 11.117 / 11.512 | 0.386 | 12.106 | 13.233 |
| 0.5 | 30→60 | 59.7327 | 0 | 17.855 / 21.833 | 0.852 | 22.856 | 24.673 |
| 0.5 | 30→120 | 121.1691 | 0 | 15.996 / 17.382 | 1.577 | 19.396 | 20.645 |

The pre-packaging Release run measured 119.53, 121.71, 59.93 and 120.18 FPS in the same row order, also with zero drops.

Track B requires pair flow + warp p95 <10 ms. Track A requires first scaled generated frame p95 <20 ms. The rate counts completions between warm-up and final delivery, so a short run can exceed the nominal rate; it does not measure physical VSync pacing, input-to-photon latency, or GPU occupancy.

To reproduce, run the Release executable with `--benchmark --backend ane-hybrid --frames 60`. Use `--cadence 60native --multiplier 2` for the first two rows, and `--cadence 30in60 --multiplier 2|4` for the last two; pass the scale from the table.

## Numerical and integration checks

| Scale | Full padded grid | Flow MAE (grid pixels) | Mask MAE |
|---|---|---:|---:|
| ⅓ | 1280×768 | 0.008592 | 0.002772 |
| ⅜ | 1472×832 | 0.011291 | 0.003596 |

Compared with the matching compact-batch GPU model on identical 4K inputs: a moving textured background, counter-moving occluder and stationary crosshair. The ⅜ control was exported separately at its own shape, used only in tests, and not bundled. Both estimates contained no NaN/Inf; every mask value was in [0, 1]. These errors characterize this pair, not all possible scenes. In development, a deliberately aliased binary-stripe scene also exposed disagreement between the independent Python/ANE split oracle and the GPU monolith (⅓: about 0.148 grid px / 0.032 mask MAE).

At both scales the first pair encoded two frames; the adjacent pair added one; a fresh capture wrapper around a recycled texture added two. A retained estimate stayed bit-identical across native 2× and 4× warps. Holding both output leases rejected a third estimate without overwriting either. The signed executable also exported two leave-one-out frames from five frames of a recorded PS5 clip at ⅜.

The full suite ran with the real audio device, recorded-clip health replay, and same-shape ⅜ control enabled: **134 passed, none skipped** (Core 13, Flow 27, Capture 28, Display 41, Audio 25). Muted GC553G2 audio passthrough reported zero underruns/overruns at 512, 256 and 128 callback frames.

## Local application

Default `du -sh`: **144M**, with four compact-batch Core ML packages, two compact-packed Metal packages and three ANE-split directories. `--coreml-only`: **120M**, retaining all seven Core ML entries. Native `arm64` only; plist lint and deep-strict ad-hoc signature verification passed. From a copy under `/tmp`, each split scale completed six benchmark pairs with no model override; the reported model path was inside the copied app in all three cases.

```text
rife_v426_1440p_scale025_compact_batch.mlpackage
rife_v426_1440p_scale025_compact_packed.mtlpackage
rife_v426_scale025_compact_batch.mlpackage
rife_v426_scale025_compact_packed.mtlpackage
rife_v426_scale033_ane_split
rife_v426_scale033_compact_batch.mlpackage
rife_v426_scale0375_ane_split
rife_v426_scale05_ane_split
rife_v426_scale05_compact_batch.mlpackage
```

## Step 2 files

- `README.md`
- `README.zh-CN.md`
- `Sources/VaelisCore/FlowModel.swift`
- `Sources/VaelisCore/Telemetry.swift`
- `Sources/VaelisDisplay/Metal4DisplayPresenter.swift`
- `Sources/VaelisFlow/ANEHybridFlowEstimator.swift`
- `Sources/VaelisFlow/ANEHybridModules.swift`
- `Sources/VaelisFlow/ANEHybridShaders.swift`
- `Sources/VaelisFlow/FlowGPU.swift`
- `Sources/VaelisFlow/FlowPreprocessor.swift`
- `Sources/VaelisFlow/Metal4FrameWarper.swift`
- `Sources/VaelisMVP/Benchmark.swift`
- `Sources/VaelisMVP/Options.swift`
- `Sources/VaelisMVP/Settings.swift`
- `Sources/VaelisMVP/TelemetryRecorder.swift`
- `Tests/VaelisCoreTests/ContractTests.swift`
- `Tests/VaelisFlowTests/ANEHybridTests.swift`
- `Tests/VaelisFlowTests/FlowTests.swift`
- `benchmarks/ane-hybrid-m4max-report.md`
- `tools/package_app.sh`

Generated local artifact: `Vaelis.app/`. Step 1 exporter changes and weights were not modified.
