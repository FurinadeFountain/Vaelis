"""Compare exported tensors and pixel-space synthesis with unmodified FP32 IFNet; time predict()."""
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter_ns
import json
import math

import coremltools as ct
import numpy as np
import torch
from torch.nn import functional as F

from flow_head import PYRAMID, RESOLUTIONS, RIFEFlowHead, arguments, load_network, package_path


def fixture(content_h, h, w):
    # Nonperiodic motion, fine texture, a separately moving occluder and fixed HUD.
    rng = np.random.default_rng(426)
    y, x = np.mgrid[:content_h, :w]
    scene = np.stack((0.5 + 0.35 * np.sin(x / 29 + y / 83),
                      0.5 + 0.32 * np.cos(y / 17 + x * x / (270 * w)),
                      0.50 + 0.26 * np.sin((x + y) / 5.3)), axis=0)
    scene += rng.uniform(-0.10, 0.10, scene.shape)
    patch = (x > w // 4) & (x < w // 2) & (y > content_h // 3)
    scene[:, patch] = 0.16 + 0.68 * ((x[patch] // 2 + y[patch] // 2) % 2)
    # Same physical scene displacement on both scales (in native 4K pixels).
    dx, dy = int(32 * w / 3840), int(16 * w / 3840)
    frames = []
    for i in range(2):
        frame = np.roll(scene, shift=(i * dy, i * dx), axis=(1, 2))
        box = (x > w * 0.42 - i * dx) & (x < w * 0.56 - i * dx) & (y > content_h * 0.45) & (y < content_h * 0.73)
        frame[:, box] = np.array([0.84, 0.12, 0.27])[:, None]
        hud = (((abs(x - w // 2) <= 1) & (abs(y - content_h // 2) < 22))
               | ((abs(y - content_h // 2) <= 1) & (abs(x - w // 2) < 22)))
        frame[:, hud] = 1
        # One FP16 quantization at the input. Both paths see identical RGB values.
        frames.append(np.pad(frame.astype(np.float16), ((0, 0), (0, h - content_h), (0, 0)))[None])
    return frames


def synthesize(img0, img1, flow, mask):
    """Independent pixel-center implementation, including clamp-to-edge bilinear taps."""
    h, w = img0.shape[2:]
    y, x = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")

    def sample(img, offset):
        sx = (x + offset[0, 0]).clamp(0, w - 1)
        sy = (y + offset[0, 1]).clamp(0, h - 1)
        x0, y0 = sx.long(), sy.long()
        x1, y1 = (x0 + 1).clamp(max=w - 1), (y0 + 1).clamp(max=h - 1)
        a = torch.lerp(img[:, :, y0, x0], img[:, :, y0, x1], sx - x0)
        b = torch.lerp(img[:, :, y1, x0], img[:, :, y1, x1], sx - x0)
        return torch.lerp(a, b, sy - y0)

    return sample(img0, flow[:, :2]) * mask + sample(img1, flow[:, 2:]) * (1 - mask)


def predict_coreml(package, inputs, units, warmup, runs):
    model = ct.models.MLModel(str(package), compute_units=ct.ComputeUnit[units])
    for _ in range(warmup):
        model.predict(inputs)
    samples = []
    for _ in range(runs):
        start = perf_counter_ns()
        out = model.predict(inputs)
        samples.append((perf_counter_ns() - start) / 1e6)
    timing = dict(warmup=warmup, runs=runs, predict_ms_median=float(np.median(samples)),
                  predict_ms_p95=float(np.percentile(samples, 95)), predict_ms=samples)
    return out, timing


def predict_metal(package, inputs):
    # Temporary CPU fixtures are for offline comparisons only; the production
    # app binds GPU tensors, not these files. No native timing is inferred here.
    h, w = inputs["img0"].shape[2:]
    with TemporaryDirectory(dir=package.parent) as tmp:
        directory = Path(tmp)
        for name, pixels in inputs.items():
            pixels.tofile(directory / (name + ".f16"))
        subprocess.run(["xcrun", "swift", Path(__file__).with_name("verify_metal.swift"),
                        package.with_suffix(".mtlpackage"), directory], check=True)
        return {name: np.fromfile(directory / (name + ".f16"), dtype=np.float16).reshape(1, c, h, w)
                for name, c in [("flow", 4), ("mask", 1)]}


@torch.inference_mode()
def main():
    parser = arguments(__doc__)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--units", nargs="+", choices=["CPU_AND_NE", "CPU_AND_GPU", "ALL", "METAL4"],
                        default=["CPU_AND_NE", "CPU_AND_GPU", "ALL"])
    args = parser.parse_args()
    if min(args.runs, args.warmup) < 1:
        parser.error("--runs and --warmup must be positive")
    content_h, h, w = RESOLUTIONS[args.scale]
    inputs = dict(zip(("img0", "img1"), fixture(content_h, h, w)))
    img0, img1 = [torch.from_numpy(x).float() for x in inputs.values()]
    net = load_network()
    flows, logits, merged = net(torch.cat((img0, img1), 1), scale_list=PYRAMID)
    ref_flow, ref_mask, ref_rgb = flows[-1], logits.sigmoid(), merged[-1][:, :, :content_h]
    del flows, logits, merged
    head_flow, head_mask = RIFEFlowHead(net, h, w)(img0, img1)
    # Non-exported wrapper must reproduce official PyTorch, not merely itself.
    # Integer texel centers avoid the upstream normalized-grid round trip;
    # the two bilinear formulas agree algebraically, not bit-for-bit in FP32.
    for prediction, reference, max_error in [(head_flow, ref_flow, 0.02), (head_mask, ref_mask, 0.005)]:
        error = (prediction - reference).abs()
        if not error.isfinite().all() or error.mean() > 1e-4 or error.max() > max_error:
            raise RuntimeError(f"FP32 lowering mismatch: MAE={error.mean()}, max={error.max()}")
    pixel_rgb = synthesize(img0, img1, ref_flow, ref_mask)[:, :, :content_h]
    pixel_reference_mae = float((pixel_rgb - ref_rgb).abs().mean())
    if pixel_reference_mae > 1e-4:
        raise RuntimeError(f"Pixel-space warp/blend disagrees with upstream: {pixel_reference_mae}")
    results = []
    for units in args.units:
        package = package_path(args.scale)
        if units == "METAL4":
            out, timing = predict_metal(package, inputs), {}
        else:
            out, timing = predict_coreml(package, inputs, units, args.warmup, args.runs)
        flow, mask = (torch.from_numpy(out[k]).float() for k in ("flow", "mask"))
        if flow.shape != ref_flow.shape or mask.shape != ref_mask.shape:
            raise ValueError(f"Output shape mismatch: {flow.shape}, {mask.shape}")
        nonfinite = int((~flow.isfinite()).sum() + (~mask.isfinite()).sum())
        if nonfinite or mask.min() < 0 or mask.max() > 1:
            raise RuntimeError(f"{units}: invalid predictions; nonfinite={nonfinite}")
        rgb = synthesize(img0, img1, flow, mask)[:, :, :content_h]
        delta = (flow - ref_flow).abs()
        stats = dict(scale=args.scale, compute_units=units, nonfinite=nonfinite,
                     flow_mae_px=float(delta.mean()), flow_max_px=float(delta.max()),
                     mask_mae=float((mask - ref_mask).abs().mean()),
                     mask_min=float(mask.min()), mask_max=float(mask.max()),
                     rgb_mae=float((rgb - ref_rgb).abs().mean()),
                     rgb_psnr_db=-10 * math.log10(float(F.mse_loss(rgb, ref_rgb))),
                     reference_pixel_warp_mae=pixel_reference_mae, **timing)
        results.append(stats)
        print(json.dumps(stats), flush=True)
    # Fixed-fixture conversion regressions, not claims of motion-estimation accuracy.
    for row in results:
        if row["flow_mae_px"] > 0.25 or row["mask_mae"] > 0.02 or row["rgb_psnr_db"] < 35:
            raise RuntimeError(f"Parity regression: {row}")


if __name__ == "__main__":
    main()
