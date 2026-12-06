# Stage 1 interface contract

`VaelisCore` is the only shared dependency. Swift tools 6.4, Swift 6 language mode, `.macOS(.v27)`, arm64 only. The runtime requires `device.supportsFamily(.metal4)`; no alternate renderer or model is selected on error. The baseline machine runs macOS **27.3**; its Command Line Tools **SDK is 27.2**, not 27.3.

## Ownership and module entry points

| Owner | Directory | Implements |
|---|---|---|
| Foundation | `Sources/VaelisCore`, `Tests/VaelisCoreTests`, `Package.swift`, this contract | Interfaces, loaders and shared tests |
| Capture | `Sources/VaelisCapture` | UVC and synthetic `FrameSource`, luma `CadenceDetector` |
| Flow | `Sources/VaelisFlow` | `FlowEstimator` and `FrameWarper` |
| Display | `Sources/VaelisDisplay` | `DisplayPresenter`, display-link pacing, MetalFX and HUD |
| MVP integration | `Sources/VaelisMVP` | Select and connect modules; propagate errors and drops |
| Export | `tools/`, `models/` (outside the skeleton) | Export and verify the named, static model artifacts |

Wave 1 modules may add files inside their own directories; coordinate shared-signature changes with the foundation owner. Capture, Flow and Display do not import one another.

```swift
FrameSource.start() async throws
FrameSource.nextFrame() async throws -> CapturedFrame?
FrameSource.stop() async
CadenceDetector.evaluate(previous: CapturedFrame?, current: CapturedFrame) async throws -> CadenceDecision
CadenceDetector.reset() async
FlowEstimator.backend: FlowBackend { get }
FlowEstimator.spec: FlowModelSpec { get }
FlowEstimator.estimate(previous: CapturedFrame, current: CapturedFrame) async throws -> FlowEstimate
FrameWarper.midpoint(previous: CapturedFrame, current: CapturedFrame, estimate: FlowEstimate) async throws -> CapturedFrame
DisplayPresenter.present(_ frame: CapturedFrame, telemetry: PipelineTelemetrySnapshot) async throws
```

Protocols are `Sendable`. An actor estimator exposes immutable `let` backend/spec. `FrameSource` has one consumer: wait asynchronously for the next available frame, return nil on end/stop, throw on source failure. Stop must release a suspended consumer. Keep capture and presentation queues bounded. Assign source `frameIndex` before dropping; a gap signals loss, not duplication. Reset cadence on discontinuity or source change. Compare **consecutive capture slots** for luma mean absolute difference (normalized luma units). For the first frame: `.unknown`, difference zero, neither duplicate nor interpolation. `shouldInterpolate` requests a midpoint for the latest **two distinct frames**, never for a duplicate pair. `fps30In60` and `fps60Native` refer to content cadence, not the USB delivery rate.

## Frames, clocks and GPU ownership

- `CapturedFrame(pixelBuffer:planeViews:presentationTimeNs:captureHostTimeNs:frameIndex:colorRange:readyPoint:)` retains the original `CVPixelBuffer`, the ordered `CVMetalTexture` plane wrappers **and** their `MTLTexture` views. Supply views from that exact buffer. Width, height and format come from the buffer. `420v` is Y (.r8Unorm), then CbCr (.rg8Unorm); `yuvs` is packed Y0/Cb/Y1/Cr (byte-pair RG8, half-width RGBA8 or GBGR422 view; select the matching shader). The constructor also accepts BGRA8 and half-float RGBA buffers.
- `CapturedFrame(texture:presentationTimeNs:captureHostTimeNs:frameIndex:colorRange:readyPoint:)` retains a single native `.bgra8Unorm` or `.rgba16Float` RGB texture without creating a pixel buffer. Consumers branch on `pixelFormat`. `colorRange` describes the source interpretation; never expand RGB a second time. Default `.videoRange` decodes Rec.709 luma codes 16–235 and chroma 16–240. `.fullRange` is an explicit override.
- Both times are UInt64 nanoseconds. `presentationTimeNs` is media PTS, not necessarily in the host-clock epoch; `captureHostTimeNs` is monotonic host time at acquisition. An interpolated frame has midpoint PTS, and inherits the later source's acquisition time and frame index for provenance. PTS distinguishes original and generated presentations.
- Published frames and estimates are **read-only leases**. The producer cannot overwrite the storage while a consumer holds it or an in-flight submission uses it. The only unchecked Sendable types bridge Core Video/Metal handles under this rule. Hold all backing resources, allocators, argument tables and residency sets through final GPU completion, not just through return from a protocol method.
- Each stage owns its encoders and command buffers; no open encoder crosses an actor boundary. On the same device, begin an `MTL4CommandBuffer` with its slot's allocator, declare residency (including drawable resources where needed), encode dependencies/barriers and work, end encoding and the buffer, then `commandQueue.commit([buffer], options: options)`. Do not reset the allocator until completion. The MetalFX path uses `MTLFXSpatialScalerDescriptor.makeSpatialScaler(device:compiler:)` and `MTL4FXSpatialScaler.encode(commandBuffer:)`.
- A nil `readyPoint` means **already readable**. Otherwise the producer enqueues a shared-event signal after submission, **before** publishing `GPUReadyPoint(event:value:)`. A consuming GPU stage enqueues a wait before reading; for a non-Metal consumer (Core ML), await notification without blocking the display thread. Serialize each queue's wait/commit/signal sequence and advance event values in submission order. Use separate events for independent producers. Retire slots and route asynchronous GPU errors through `MTL4CommitOptions.addFeedbackHandler`; on failure abort dependent frames and report the error, never treat the signal alone as successful processing. Display uses queue drawable waits/signals around final writes and presents through its display link.

## RIFE v4.26 export and warp ABI

`FlowModelSpec(width:height:scale:modelVersion:)` defaults to `"RIFE v4.26"`. `FlowScale.half` = 0.5 and `.quarter` = 0.25. `shape(width:height:)` uses integer ceiling division for content, then rounds each content dimension **up to a multiple of 64**. Scale the source to content size first; keep origin at top-left and zero-pad only right/bottom, matching the exporter's parity fixture. Padding is not a resize.

| Name | Logical type and shape | Meaning |
|---|---|---|
| `img0`, `img1` | FP16 RGB NCHW `[1,3,H_pad,W_pad]` | Earlier/later distinct frames; normalized RGB in [0,1] |
| `timestep` | Scalar 0.5 | Fixed in the exported graph (`FlowModelSpec.timestep`); the only external inputs are `img0` and `img1` |
| `flow` | FP16 `[1,4,H_pad,W_pad]` | `flow_01.x, flow_01.y, flow_10.x, flow_10.y` in padded-grid **pixels**, positive right/down |
| `mask` | FP16 `[1,1,H_pad,W_pad]` | Blend weight in [0,1] for the earlier frame; already activated |

The four channels are **midpoint backward-sampling offsets**: at output location p, read img0 at p + first xy and img1 at p + second xy. Do not halve the offsets again. GPU adapters expose `FlowEstimate(spec:flow:mask:readyPoint:)` with an RGBA16Float field and R16Float mask, both padded size. Exclude right/bottom padding, map native pixel centers to content pixel centers, and multiply offsets by native/content width and height respectively before native-resolution warping. The fusion is `mask * warped0 + (1 - mask) * warped1`. Model quality, padding conventions and channel sign/order must be checked against the exporter reference; a shape-only pass does not validate motion.

At 3840×2160: half 1920×1080 → 1920×1088; quarter 960×540 → 960×576. `.metal4ML` selects the Metal ML artifact and `MTL4MachineLearningCommandEncoder`. `.coreMLANE(.cpuAndNeuralEngine | .cpuAndGPU | .all)` passes that explicit **allowed-unit selection** to Core ML; it is not a measurement of actual ANE utilization. `.identitySynthetic` is opt-in test mode (zero offsets, mask 0.5), never an error recovery path.

## Loaders, telemetry and failure

`Metal4Context(device:)` exposes the device, Metal 4 command queue and compiler. `makeLibrary(source:name:)` compiles MSL 4.0 with an `MTL4LibraryDescriptor` and preserves compiler diagnostics. `CoreMLModelCache(directory:).load(package:computeUnits:)` compiles an immutable input package on cache miss; `compiledModel(at:)` returns its compiled URL. Keys include OS version/build and package file paths/contents, and publication is atomic across processes. Replacing the model contents changes the key. `metalPackage(alongside:)` locates the same-stem sibling .mtlpackage; existence is not proof of a loadable ML pipeline.

`FrameTimings(flowMs:warpMs:metalFXMs:totalMs:)` uses milliseconds; measure total wall-clock processing separately because stages overlap. `PipelineTelemetrySnapshot.description` is the shared HUD/log line: capture and presentation FPS, detected cadence, per-stage and total timing, dropped frames, input and drawable dimensions, pixel format, range, backend and compute selection, model version, scale and scaler path. Report the actual active path. Throw `VaelisError` with the requested format, device, shader diagnostics or model URL as applicable; callers must surface failures rather than silently changing quality.

## Reproduce the foundation checks

```sh
swift build --build-path .build/w0-contract
swift test --build-path .build/w0-contract
```

If testing specifically with CLT 27.2 and SwiftPM reports “plugin for module 'TestingMacros' not found”, point the test compiler at CLT's bundled plugin. This changes neither the selected system developer directory nor the product's dependencies:

```sh
DEVELOPER_DIR=/Library/Developer/CommandLineTools swift test --build-path .build/w0-contract-clt \
  -Xswiftc -plugin-path -Xswiftc /Library/Developer/CommandLineTools/usr/lib/swift/host/plugins/testing
```
