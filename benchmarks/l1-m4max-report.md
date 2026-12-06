# Vaelis L1: integrated M4 Max benchmark

Apple M4 Max | Version 27.3 (Build 26C5056a) | 2026-12-05T16:36:43Z

**Metal fusion removed one host round-trip, but did not eliminate Metal ML graph encoding in the driver.** 4K Core ML passed the 30→60 offscreen gate; neither 4K backend passed 60→120. The 1440p Core ML fallback passed two of three runs, so it is not a reliable pass. A throughput result near 120 offscreen FPS is not a per-pair latency pass. No physical pacing or visual-quality pass is claimed.

## Release results

Live 60 Hz synthetic BGRA8/full-range input; GPU cadence detection; at most two active compute pairs and four total outstanding batches; ordered offscreen MetalFX on both midpoint and original. Four completed warmup pairs excluded per configuration. Nearest-rank p50/p95/p99. For fused runs, warp is the GPU timestamp interval around native warp. Metal flow is commit GPU duration minus warp; Core ML flow includes host-observed prediction plus GPU prep and pack. Core ML settings name allowed devices, not measured placement. Midpoint wall is admission to scaled midpoint completion (includes FIFO wait); pair flow+warp wall covers admission through compute return, before FIFO delivery. FPS counts both offscreen completions per measured pair over elapsed monotonic time. Drops are missing output opportunities across the measured source-index span, including capture gaps, loss of cadence lock and admission drops. Real and midpoint are rendered back-to-back offscreen, not physical VSync presentations.

Times are milliseconds, nearest-rank p50/p95/p99. A requires midpoint wall p95 <20 ms (stretch <12); B requires pair wall p95 <10 ms (stretch <7). The offscreen verdict also requires ≥99% of target rate and zero missing output slots. Identity is a pipeline control, not RIFE. Trace disabled. Desktop left unchanged, with ConsoleLink running.

|Track / input → 5K|Backend|Flow|Warp|Midpoint MetalFX|Midpoint wall|Flow + warp wall|FPS|Drops|Offscreen / stretch|Full L1|
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|
|A / 3840x2160|metal4|8.32/9.61/10.39|0.31/0.36/0.73|0.82/1.01/1.78|20.62/24.23/26.91|19.18/22.79/25.23|59.79|0|FAIL / miss|FAIL|
|A / 3840x2160|coreml-gpu|10.64/13.65/15.12|0.32/0.48/0.64|0.94/1.41/3.07|13.74/17.40/19.04|12.09/15.43/16.57|59.85|0|PASS / miss|UNVERIFIED|
|A / 3840x2160|identity|0.00/0.00/0.00|0.53/1.19/1.43|1.65/2.07/4.20|3.58/4.96/5.94|1.15/1.84/2.96|60.00|0|PASS / met|UNVERIFIED|
|B / 3840x2160|metal4|8.48/10.11/10.75|0.31/0.59/0.75|0.77/1.50/2.19|12.40/14.78/17.19|11.24/13.59/15.88|119.99|0|FAIL / miss|FAIL|
|B / 3840x2160|coreml-gpu|7.66/10.71/14.77|0.31/0.80/1.15|0.82/1.58/2.02|10.53/14.41/20.33|8.67/11.86/17.32|120.18|0|FAIL / miss|FAIL|
|B / 3840x2160|identity|0.00/0.00/0.00|0.27/0.72/1.16|1.45/2.40/2.67|2.19/3.23/3.54|0.47/0.95/1.47|119.85|0|PASS / met|UNVERIFIED|
|B / 2560x1440|metal4|4.12/5.50/6.31|0.14/0.16/0.18|0.80/1.46/2.60|8.65/16.62/19.06|7.51/15.40/17.70|119.96|0|FAIL / miss|FAIL|
|B / 2560x1440|coreml-gpu|6.23/8.86/9.87|0.16/0.20/0.38|0.93/1.48/2.10|8.83/11.60/13.94|7.16/9.84/10.66|120.00|0|PASS / miss|UNVERIFIED|

**Track B repeatability.** Two additional 120-pair Core ML runs on the same final build, with the same settings and no tracing, gave 4K pair-wall p95 **12.32 and 11.97 ms** (both FAIL), and 1440p **8.88 and 10.56 ms** (PASS, FAIL). All four had zero drops. The main table is the original matched run, not the best of three.

## Matched before/after

Side-by-side runs of the existing unfused Release binary and final Release binary used identical compact models, cadence, sizes, four warmups and 120 measured pairs. Order alternated per row; no simultaneously running benchmarks. The new pair-wall clock starts at runner admission (the old clock began on pipeline entry), making the new measurement slightly stricter. Each value is one finite run, not an estimate of run-to-run variance. Full baseline percentiles are in JSON.

|Track / input|Backend|Gate p95 before → after (ms)|Offscreen FPS before → after|Drops before → after|
|---|---|---:|---:|---:|
|A / 3840x2160|metal4|30.06 → 24.23|58.89 → 59.79|4 → 0|
|A / 3840x2160|coreml-gpu|22.12 → 17.40|55.74 → 59.85|18 → 0|
|A / 3840x2160|identity|5.42 → 4.96|59.94 → 60.00|0 → 0|
|B / 3840x2160|metal4|12.69 → 13.59|120.02 → 119.99|0 → 0|
|B / 3840x2160|coreml-gpu|12.16 → 11.86|118.23 → 120.18|2 → 0|
|B / 3840x2160|identity|1.64 → 0.95|120.03 → 119.85|0 → 0|
|B / 2560x1440|metal4|16.84 → 15.40|119.68 → 119.96|0 → 0|
|B / 2560x1440|coreml-gpu|12.94 → 9.84|118.80 → 120.00|2 → 0|

## Where the extra milliseconds went

In the traced unfused reproduction, A measured 19.53 ms pair wall against 8.16 ms flow and 0.31 ms warp at p50; B measured 11.80 against 8.74 and 0.30 ms. The historical 19.46 / 11.38 ms readings were aggregates; the following phase measurements are from new runs. MetalFX is downstream and must not be subtracted from pair wall. Percentiles are per column, not additive.

|Unfused phase, ms (p50/p95/p99)|4K A|4K B|
|---|---:|---:|
|Capture host time → delivery (before admission)|1.41/2.42/3.01|0.58/1.18/1.34|
|Delivery → cadence decision (before admission)|1.35/1.98/2.58|0.57/0.91/1.16|
|Admission → flow commit entry|0.80/1.35/2.11|0.24/0.29/0.71|
|Field/output texture creation inside that interval|0.08/0.18/0.24|0.02/0.02/0.10|
|Flow commit entry → GPU start|9.23/14.08/23.62|2.03/2.43/3.01|
|Flow GPU interval|8.16/9.41/11.05|8.74/10.09/10.73|
|Flow GPU end → feedback callback|0.12/0.48/1.16|0.10/0.14/0.23|
|Flow callback → actor resumes|0.04/1.03/5.45|0.02/0.02/0.06|
|Flow resume → warp commit entry|0.13/0.48/6.27|0.04/0.05/0.13|
|Warp commit entry → warp GPU start|0.14/0.46/0.65|0.09/0.15/0.21|
|Warp GPU interval|0.31/0.56/1.30|0.30/0.33/1.07|
|Warp GPU end → feedback callback|0.10/0.40/0.47|0.09/0.15/0.24|
|Warp callback → actor resumes|0.03/0.17/0.43|0.01/0.02/0.03|

The W2 isolated reference already distinguishes GPU time from request time: for 4K compact-packed Metal, GPU p50/p95 was **7.02/9.12 ms**, but standalone host wall was **9.14/11.08 ms**, before capture, warp or MetalFX. The corresponding Core ML 5.68/7.73 ms is prediction wall, not a GPU timestamp. Source: `models/weights/matrix-in-progress.json`. The same fixture reports 54.32 dB (Metal) and 54.81 dB (Core ML) against v4.26 FP32 at 4K; the fused parity test below is a separate full-image comparison.

The largest interval is **inside the host submission call**. With redundant signaled-event waits skipped, thread CPU measured around commit, and a high-priority submission task, the unfused first commit had the following medians. A separate 3-second sampling profile found the driver stack below; it was not collected during the gate runs.

|Unfused commit detail, p50 ms|4K A|4K B|
|---|---:|---:|
|Host inside queue.commit|8.534|2.272|
|Submitting thread CPU|7.587|2.265|
|Return → GPU start|0.298|0.045|

AGXG16XFamilyCommandQueue_mtlnext commit:count:options: → _MTL4CommandQueue preCommit → _MTL4MachineLearningCommandEncoder encodeToCommandQueue: → MPSGraphExecutable runAsync → MPSRuntime::evaluateOps → GPURegionRuntime::encodeOp.

**Why the cadence matters:** the same graph runs fewer times per second on A (one unique pair per 33.33 ms vs 16.67 ms). The process counters bracketing commit show similar instruction counts but a different distribution on performance cores. The thread CPU cost, not a wait for a sleeping GPU, accounts for most of the difference. These are process deltas during each commit, not a direct GPU-clock measurement; the kernel’s core-selection policy is not under app control.

|Final fused trace, p50|4K A|4K B|
|---|---:|---:|
|Host in fused commit (ms)|8.947|1.872|
|Submitting thread CPU (ms)|8.058|1.872|
|Return → GPU start (ms)|0.189|0.051|
|Process instructions (million)|20.697|19.848|
|Fraction of instructions on P cores|0.000|1.000|
|App-level flow/warp commits per pair|1.000|1.000|
|Flow-path texture allocations per warm pair|0.000|0.000|

The 1440p Metal fallback also shows a host limit: in its 80-pair diagnostic, the fused commit call alone took 4.78/8.00 ms p50/p95, despite native warp at 0.15/0.16 ms. Lower resolution cuts GPU work but does not remove per-network encoding.

Ablations: explicitly requesting persistent ML heap/tensor residency left the pre-GPU medians at 9.23/2.06 ms (A/B), essentially unchanged from 9.23/2.03. Already-signaled waits, higher task QoS and a dedicated deadline-thread diagnostic did not eliminate driver encoding. Only a serial interactive submission executor is retained; the deadline policy is not shipped. Slot-local queues were created lazily a handful of times, not once per pair. Cooperative resume delay occasionally contributes to tails, not the median gap.

**Identity’s eight lost slots:** in the unfused reproduction, 79 → 81 skipped source index 80. The cadence detector reset, returned unknown for 81–83 and recovered at 84. One missing source opportunity plus three unlocked pairs × two output slots = eight losses; no admission rejection occurred. The prior aggregate alone cannot identify its individual lost frames. Independently, the old runner held compute permits through ordered sink rendering, which could reject valid pairs. Now it releases on compute completion; at most two computations and four total batches are retained. A saturated bound rejects and counts incoming slots; the capture mailbox remains latest-only. Synthetic generation and cadence detection remain enabled.

Slow-sink control: first sink held 160 ms: admitted before release=4, cumulative rejected/capture slots by fifth=12, indices=[3, 4, 5, 6, 13].

## What changed and what remains

Metal: both preprocess dispatches, ML barrier/network, pack barrier and native warp execute in one app command buffer, with one commit and ready point. Core ML: GPU prep retires before prediction; pack and warp share one following submission. Both keep model tensors/backings and packed fields per scratch slot, and preserve immutable standalone outputs via leased views. Fused paths avoid frame-by-frame GPU texture creation; this is not a claim that the SDK or Swift performs no host allocations. The SDK still encodes the full network in every Metal ML commit. The GPU warp timer brackets the same shader in both paths. Defaults select the compact full-weight v4.26 packages for 4K/1440p at quarter scale; explicit compatible models still override.

Physical VSync intervals, capture-card-to-screen latency, motion-edge/HUD quality and direct 5K comparison with VT/tiled VT remain unverified. Synthetic BGRA is not a UVC 420v benchmark. Do not advance to Stage 2 on offscreen throughput alone.

## Verification and reproduction

From repository root:

```sh
swift test --build-path .build/w2b-opt --filter VaelisFlowTests
swift build -c release --build-path .build/w2b-opt
.build/w2b-opt/release/VaelisMVP --benchmark --backend metal4 --cadence 30in60 --frames 120 --output-width 5120 --output-height 2880
```

Use 60native for B, --width 2560 --height 1440 for fallback, or --backend coreml-gpu / identity as listed. VAELIS_TRACE=1 enables per-pair timestamps/thread CPU/counter diagnostics; leave it unset for gates. The test compares all four channels of all 8,294,400 pixels, including a standalone field retained across scratch reuse. No model or kernel weights changed.

```text
4K motion oracle: 0 differing / 8294400 pixels
4K motion oracle: 0 differing / 8294400 pixels
4K compact_packed.mtlpackage fused vs unfused: 0 differing / 8294400 pixels
4K compact_batch.mlpackage fused vs unfused: 0 differing / 8294400 pixels
✔ Test fusedMidpointMatchesSeparateSubmissions(backend:) with 2 test cases passed after 1.029 seconds.
✔ Suite FlowTests passed after 6.538 seconds.
✔ Test run with 10 tests in 1 suite passed after 6.538 seconds.
Build complete! (4.93秒)
```

<details><summary>Exact VaelisFlowTests output</summary>

```text
◇ Test run started.
↳ Testing Library Version: 2403
↳ Target Platform: arm64e-apple-macos14.0
◇ Suite FlowTests started.
◇ Test nativeYUVRangeAndChannelOrder() started.
✔ Test nativeYUVRangeAndChannelOrder() passed after 0.053 seconds.
◇ Test fractionalOffsetsAtFar4KEdge() started.
✔ Test fractionalOffsetsAtFar4KEdge() passed after 0.016 seconds.
◇ Test exactMotionAt4KIncludingPaddedEdges() started.
4K motion oracle: 0 differing / 8294400 pixels
4K motion oracle: 0 differing / 8294400 pixels
✔ Test exactMotionAt4KIncludingPaddedEdges() passed after 0.011 seconds.
◇ Test maskEndpointsAndOutputLease() started.
✔ Test maskEndpointsAndOutputLease() passed after 0.011 seconds.
◇ Test paddedPreprocessAnd4KWarpBenchmark(format:) started.
◇ Test case passing 1 argument format → .bgra8Unorm to paddedPreprocessAnd4KWarpBenchmark(format:) started.
4K bgra8Unorm GPU ms (30 warm samples): preprocess pair p50 0.161, warp p50 0.275, sum p50 0.437 p95 1.361
◇ Test case passing 1 argument format → .nv12VideoRange420v to paddedPreprocessAnd4KWarpBenchmark(format:) started.
4K 420v GPU ms (30 warm samples): preprocess pair p50 0.065, warp p50 0.286, sum p50 0.352 p95 0.772
✔ Test paddedPreprocessAnd4KWarpBenchmark(format:) with 2 test cases passed after 1.884 seconds.
◇ Test fusedMidpointMatchesSeparateSubmissions(backend:) started.
◇ Test case passing 1 argument backend → .metal4ML to fusedMidpointMatchesSeparateSubmissions(backend:) started.
4K compact_packed.mtlpackage fused vs unfused: 0 differing / 8294400 pixels
◇ Test case passing 1 argument backend → .coreMLANE(VaelisCore.FlowComputeUnits.cpuAndGPU) to fusedMidpointMatchesSeparateSubmissions(backend:) started.
4K compact_batch.mlpackage fused vs unfused: 0 differing / 8294400 pixels
✔ Test fusedMidpointMatchesSeparateSubmissions(backend:) with 2 test cases passed after 1.029 seconds.
◇ Test missingArtifactsThrowLoaderErrors() started.
✔ Test missingArtifactsThrowLoaderErrors() passed after 0.005 seconds.
◇ Test installedQuarterScalePackages(backend:) started.
◇ Test case passing 1 argument backend → .metal4ML to installedQuarterScalePackages(backend:) started.
metal4ML quarter 4K RIFE (10 warm samples, median ms): flow 15.574, warp 0.319, wall 18.655, sample mask 0.042
◇ Test case passing 1 argument backend → .coreMLANE(VaelisCore.FlowComputeUnits.cpuAndNeuralEngine) to installedQuarterScalePackages(backend:) started.
coreMLANE(VaelisCore.FlowComputeUnits.cpuAndNeuralEngine) quarter 4K RIFE (10 warm samples, median ms): flow 153.952, warp 0.306, wall 154.811, sample mask 0.042
◇ Test case passing 1 argument backend → .coreMLANE(VaelisCore.FlowComputeUnits.cpuAndGPU) to installedQuarterScalePackages(backend:) started.
coreMLANE(VaelisCore.FlowComputeUnits.cpuAndGPU) quarter 4K RIFE (10 warm samples, median ms): flow 16.679, warp 0.312, wall 17.476, sample mask 0.042
◇ Test case passing 1 argument backend → .coreMLANE(VaelisCore.FlowComputeUnits.all) to installedQuarterScalePackages(backend:) started.
coreMLANE(VaelisCore.FlowComputeUnits.all) quarter 4K RIFE (10 warm samples, median ms): flow 26.260, warp 0.284, wall 27.027, sample mask 0.043
✔ Test installedQuarterScalePackages(backend:) with 4 test cases passed after 3.500 seconds.
◇ Test oddNativeSizeMapsToUnpaddedCenters() started.
✔ Test oddNativeSizeMapsToUnpaddedCenters() passed after 0.016 seconds.
◇ Test twoPairsOverlapAndThirdDrops() started.
✔ Test twoPairsOverlapAndThirdDrops() passed after 0.007 seconds.
✔ Suite FlowTests passed after 6.538 seconds.
✔ Test run with 10 tests in 1 suite passed after 6.538 seconds.
```

</details>

<details><summary>Earlier Stage 1 hardware report (historical packages and smoke runs)</summary>

# Vaelis Stage 1 hardware falsification

Apple M4 Max | Version 27.3 (Build 26C5056a) | 2026-12-05T16:14:31Z

**4K L1: FAIL on both tracks with the tested RIFE v4.26 packages.** At quarter scale, the two GPU paths delivered approximately 60 offscreen FPS with no missing slots on Track A, but their midpoint-wall p95 was 21.08–22.12 ms (limit 20). On Track B, flow alone took 24.51–28.78 ms at p95, already over the 10 ms flow-plus-warp limit; both 4K runs lost slots. Native 1440p recovered ~120 offscreen FPS without drops in this sample but still missed the pair-latency gate. This was a shared desktop with ConsoleLink running, not an isolated maximum-performance test.

Live 60 Hz synthetic BGRA8/full-range input; GPU cadence detection; at most two concurrently admitted pairs; ordered offscreen MetalFX on both midpoint and original. Four completed warmup pairs excluded per configuration. Nearest-rank p50/p95/p99. Flow and warp are stage-reported times; Core ML settings name allowed devices, not measured placement. Midpoint wall is admission to scaled midpoint completion (includes FIFO wait); pair flow+warp wall excludes display. FPS counts both offscreen completions per measured pair over elapsed monotonic time. Drops are missing output opportunities across the measured source-index span, including capture gaps, loss of cadence lock and admission drops. Real and midpoint are rendered back-to-back offscreen, not physical VSync presentations.

Times in ms (p50/p95/p99). A tests midpoint wall p95 <20 (target <12); B tests pair flow+warp wall p95 <10 (target <7). Required throughput: at least 99% of nominal 60/120 FPS over the finite sample, with zero missing output slots. Any missed output or failed time/rate budget falsifies a pass. Queue bound: two pairs. A headless run alone cannot pass physical pacing or visual quality.

|Track / input → output|Backend / scale|Pairs|Flow|Warp|Midpoint MetalFX|Midpoint wall|Flow+warp wall|Offscreen FPS|Drops|Peak pairs|Budget / target|L1|
|---|---|---:|---|---|---|---|---|---:|---:|---:|---|---|
|A 3840x2160 → 5120x2880|metal4 / 0.25|120|16.30/17.33/18.03|0.33/0.35/0.42|0.82/0.86/1.05|20.65/22.12/23.45|19.61/21.00/22.39|59.99|0|2|FAIL / miss|FAIL|
|A 3840x2160 → 5120x2880|coreml-gpu / 0.25|120|17.30/18.90/19.49|0.30/0.51/0.57|0.78/1.05/1.26|19.47/21.08/21.75|18.31/19.94/20.49|60.06|0|2|FAIL / miss|FAIL|
|A 3840x2160 → 5120x2880|coreml-ane / 0.25|12|156.55/165.73/165.73|0.31/1.09/1.09|1.45/1.78/1.78|159.78/169.67/169.67|158.04/167.62/167.62|23.18|38|2|FAIL / miss|FAIL|
|A 3840x2160 → 5120x2880|coreml-all / 0.25|12|28.36/30.22/30.22|0.32/0.51/0.51|1.03/1.69/1.69|30.71/33.55/33.55|29.38/31.58/31.58|59.41|0|2|FAIL / miss|FAIL|
|A 3840x2160 → 5120x2880|metal4 / 0.5|120|78.79/196.94/226.88|0.40/1.21/1.38|0.92/18.55/40.29|94.19/212.51/285.19|86.72/204.99/244.35|24.57|350|2|FAIL / miss|FAIL|
|A 3840x2160 → 5120x2880|coreml-gpu / 0.5|120|91.80/104.46/106.74|0.39/0.82/2.47|2.04/4.29/4.94|96.16/110.60/113.53|93.27/106.66/111.02|34.27|182|2|FAIL / miss|FAIL|
|B 3840x2160 → 5120x2880|metal4 / 0.25|120|19.02/24.51/25.74|0.36/1.01/1.27|1.57/6.21/7.85|26.27/33.27/34.95|22.41/28.01/29.37|105.15|34|2|FAIL / miss|FAIL|
|B 3840x2160 → 5120x2880|coreml-gpu / 0.25|120|24.60/28.78/29.35|0.35/0.52/0.62|1.46/3.25/3.53|27.77/31.70/32.72|26.09/29.69/30.35|115.13|10|2|FAIL / miss|FAIL|
|B 2560x1440 → 5120x2880|metal4 / 0.25|120|8.35/9.45/10.06|0.15/0.24/0.55|0.72/0.92/1.09|12.22/20.19/25.89|11.13/19.11/24.69|120.02|0|2|FAIL / miss|FAIL|
|B 2560x1440 → 5120x2880|coreml-gpu / 0.25|120|9.79/12.89/14.93|0.15/0.17/0.69|0.78/1.17/1.47|12.21/15.95/18.28|11.06/14.11/16.19|119.87|0|2|FAIL / miss|FAIL|

Physical 16.67/8.33 ms pacing, input-to-photon latency, HUD/motion-edge stability and blinded visual comparison against 1080p VT / tiled VT: **not measured**. No Stage 2 clearance.

## Explicit model comparison: RIFE v4.22-lite

Same runner and warmup policy, using user-selectable native Core ML packages. The 4K B run sustained 120 offscreen FPS without missing slots, but flow+warp wall p95 remained 18.39 ms. The 1440p B run reduced that to 11.29 ms; neither met the 10 ms limit. These runs use a different model and do not establish relative image quality.

|Track / input → output|Backend / scale|Pairs|Flow|Warp|Midpoint MetalFX|Midpoint wall|Flow+warp wall|Offscreen FPS|Drops|Peak pairs|Budget / target|L1|
|---|---|---:|---|---|---|---|---|---:|---:|---:|---|---|
|A 3840x2160 → 5120x2880|coreml-gpu / 0.25|120|13.63/25.11/46.80|0.31/0.55/1.14|0.84/2.18/3.03|15.90/30.58/51.84|14.76/29.35/48.89|59.94|0|2|FAIL / miss|FAIL|
|B 3840x2160 → 5120x2880|coreml-gpu / 0.25|120|14.59/17.46/21.19|0.32/0.39/0.54|1.01/3.13/4.02|17.16/22.13/26.30|15.81/18.39/23.83|120.14|0|2|FAIL / miss|FAIL|
|B 2560x1440 → 5120x2880|coreml-gpu / 0.25|120|6.47/10.19/10.49|0.15/0.61/0.74|0.80/1.58/2.00|8.94/12.43/13.00|7.68/11.29/11.88|119.94|0|2|FAIL / miss|FAIL|

## Reproduction and verification

Run from the repository root with the installed model packages. The matrix command used was:

```sh
.build/w2-integrate/release/VaelisMVP --benchmark --frames 120 --output-width 5120 --output-height 2880 --report-json benchmarks/l1-m4max-report.json --report-md benchmarks/l1-m4max-report.md
```

The optional v4.22-lite rows were measured separately using --backend coreml-gpu, --model as recorded in JSON, --cadence 30in60 or 60native, --width / --height as listed, and --frames 120.

<details><summary>Exact Release build and USB-device enumeration output</summary>

```text
$ swift build -c release --build-path .build/w2-integrate
Building for production...
[1 / 4]
[2 / 5] VaelisMVP-product
[3 / 6] VaelisMVP-product
[5 / 6] VaelisMVP-product
[6 / 6] VaelisMVP-product
Build complete! (2.61秒)
$ .build/w2-integrate/release/VaelisMVP --list-devices
Live Gamer Ultra 2.1-Video [GC553G2] uid=0x120000007ca2553
  1280x720 420v: 29.970, 30.000, 50.000, 59.940, 60.000 Hz
  1280x720 yuvs: 29.970, 30.000, 50.000, 59.940, 60.000 Hz
  1280x800 420v: 59.940, 60.000 Hz
  1280x800 yuvs: 59.940, 60.000 Hz
  1920x1080 420v: 29.970, 30.000, 50.000, 59.940, 60.000, 120.000, 240.004 Hz
  1920x1080 yuvs: 29.970, 30.000, 50.000, 59.940, 60.000, 120.000 Hz
  1920x1200 420v: 60.000 Hz
  1920x1200 yuvs: 60.000 Hz
  2560x1080 420v: 30.000, 59.940, 60.000, 120.000 Hz
  2560x1080 yuvs: 30.000, 59.940, 60.000, 120.000 Hz
  2560x1440 420v: 29.970, 30.000, 50.000, 59.940, 60.000, 120.000, 144.001 Hz
  2560x1440 yuvs: 29.970, 30.000, 50.000, 60.000 Hz
  3440x1440 420v: 60.000 Hz
  3440x1440 yuvs: 60.000 Hz
  3840x2160 420v: 29.970, 30.000, 50.000, 59.940, 60.000 Hz
  3840x2160 yuvs: 29.970, 30.000, 50.000 Hz
  640x480 420v: 30.000, 59.940, 60.000 Hz
  640x480 yuvs: 30.000, 59.940, 60.000 Hz
  720x480 yuvs: 29.970, 30.000, 59.940, 60.000 Hz
  720x576 yuvs: 29.970, 50.000 Hz
Studio Display XDR相机 uid=0x13000015be0000
  1280x720 420v: 30.000 Hz
  1552x1552 420v: 30.000 Hz
  1760x1328 420v: 30.000 Hz
  1920x1080 420v: 30.000 Hz
  2704x1520 420v: 30.000 Hz
  640x480 420v: 30.000 Hz
```

</details>

**Window smoke:** Synthetic 4K, identity, HUD and telemetry enabled. The 12-second run initialized the display, locked 30-in-60 and rendered MetalFX to the actual 2560×1440 drawable without an exception. AppKit reported the window fully occluded throughout: zero confirmed screen presentations, so this is not a live pacing result. The process was terminated after sampling. Last observed telemetry:

```text
capture=60.02fps cadence=fps30In60 present=0.00fps flow=0.00ms warp=0.27ms metalfx=0.87ms total=14.67ms dropped=605 input=3840x2160:bgra8Unorm:fullRange drawable=2560x1440 backend=identitySynthetic model=identity scale=0.25 scaler=MTL4FXSpatialScaler(3840x2160->2560x1440)+DrawableBlit windowUnoccluded=false
```

</details>
