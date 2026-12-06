"""Collect native Swift timings and compare the actual returned FP16 buffers to official FP32."""
import argparse
import json
import math
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import time_ns

import coremltools as ct
from coremltools.proto import FeatureTypes_pb2
import numpy as np
import torch
from torch.nn import functional as F

from variants import Candidate, HERE, LITE, PYRAMIDS, SIZES, WEIGHTS, artifact, extra_padding, name, network
from validate_export import fixture, synthesize


def reference(version, inputs, h, w):
    pad = extra_padding(version, h, w)
    x = F.pad(torch.cat(inputs, 1), pad) if any(pad) else torch.cat(inputs, 1)
    flows, logits, merged = network(version)(x, scale_list=PYRAMIDS[version])
    return tuple(value[:, :, :h, :w] for value in (flows[-1], logits.sigmoid(), merged[-1]))


def accuracy(outputs, ref, content):
    f, m, rgb = outputs
    rf, rm, rr = ref
    residual = rgb[:, :, :content] - rr[:, :, :content]
    mse = float(residual.square().mean())
    return dict(flow_mae_px=float((f-rf).abs().mean()), flow_max_px=float((f-rf).abs().max()),
                mask_mae=float((m-rm).abs().mean()), rgb_mae=float(residual.abs().mean()),
                rgb_psnr_db=-10 * math.log10(mse) if mse else None)


def verify_abi(package, height, width):
    # Read the protobuf directly: opening an MLPackage with coremltools can
    # refresh its manifest even when all we need is its static description.
    root = package.with_suffix(".mlpackage")
    manifest = json.loads((root / "Manifest.json").read_text())
    spec_path = manifest["itemInfoEntries"][manifest["rootModelIdentifier"]]["path"]
    description = ct.utils.load_spec(str(root / "Data" / spec_path)).description
    for features, expected in [(description.input, {"img0": 3, "img1": 3}),
                               (description.output, {"flow": 4, "mask": 1})]:
        if set(feature.name for feature in features) != set(expected):
            raise ValueError(f"Wrong bindings in {package}")
        for feature in features:
            tensor = feature.type.multiArrayType
            if (tensor.dataType != FeatureTypes_pb2.ArrayFeatureType.FLOAT16
                    or list(tensor.shape) != [1, expected[feature.name], height, width]):
                raise ValueError(f"Wrong tensor type/shape in {package}: {feature.name}")


def measure(binary, package, fixture_dir, inputs, content, ref, canonical):
    verify_abi(package, *inputs[0].shape[-2:])
    output = subprocess.check_output([binary, package, fixture_dir, "12", "100"], text=True)
    samples = json.loads(output.strip().splitlines()[-1])
    t = {}
    for key, values in samples.items():
        if values:
            t[key] = dict(p50=float(np.percentile(values, 50)), p95=float(np.percentile(values, 95)), samples=values)
    h, w = inputs[0].shape[-2:]
    flow, mask = (torch.from_numpy(np.fromfile(fixture_dir / f"{key}.f16", np.float16)
                                  .reshape(1, c, h, w)).float() for key, c in [("flow", 4), ("mask", 1)])
    nonfinite = int((~flow.isfinite()).sum() + (~mask.isfinite()).sum())
    if nonfinite or mask.min() < 0 or mask.max() > 1:
        raise ValueError(f"{package.name}: invalid predictions, {nonfinite} nonfinite elements")
    outputs = (flow, mask, synthesize(*inputs, flow, mask))
    own = accuracy(outputs, ref, content)
    return dict(package=str(package.relative_to(WEIGHTS)), timings=t, nonfinite=nonfinite, mask_range=[float(mask.min()), float(mask.max())],
                vs_own_fp32=own, vs_v426_fp32=accuracy(outputs, canonical, content),
                parity_pass=own["flow_mae_px"] <= .25 and own["mask_mae"] <= .02 and own["rgb_psnr_db"] >= 35)


def offscreen_trials(binary):
    results = []
    for size, cadence in [("4k", "30in60"), ("4k", "60native"), ("1440p", "60native")]:
        width, height = (3840, 2160) if size == "4k" else (2560, 1440)
        for warp, backend, runs in [
            ("compact", "coreml-gpu", [120]), ("compact_batch", "coreml-gpu", [120, 300]),
            ("compact_packed", "metal4", [120, 300]), ("gridsample", "coreml-gpu", [120]),
            ("identity", "identity", [120])
        ]:
            for pairs in runs:
                report = WEIGHTS / f"offscreen-{size}-{cadence}-{warp}-{pairs}.json"
                command = [binary, "--benchmark", "--width", str(width), "--height", str(height),
                           "--scale", "0.25", "--backend", backend, "--cadence", cadence,
                           "--frames", str(pairs), "--report-json", report]
                if backend != "identity":
                    ext = "mtlpackage" if backend == "metal4" else "mlpackage"
                    package = WEIGHTS / (name("v426", size, warp) + "." + ext)
                    command.extend(["--model", package])
                start = time_ns()
                proc = subprocess.run(command, capture_output=True, text=True)
                if not report.exists() or report.stat().st_mtime_ns < start:
                    raise RuntimeError(f"No pipeline report: {proc.stderr}")
                result = json.loads(report.read_text())
                row = result["rows"][0]
                row["model"] = Path(row["model"]).name
                results.append(result)
                print(size, cadence, warp, pairs, row["l1Status"], flush=True)
    return results


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", action="store_true", help="Build all candidates before timing; never rebuild protected baselines")
    parser.add_argument("--pipeline-binary", type=Path, help="Also measure the finalists in an existing VaelisMVP release build")
    args = parser.parse_args()
    graphs = {}
    for version in PYRAMIDS:
        cases = [("gather", "mtlpackage"), ("gather", "mlpackage"), ("gridsample", "mlpackage"),
                 ("gridsample_fp16diag", "mlpackage")]
        if version == "v426":
            for extra in ("packed", "compact_packed"):
                cases.extend([(extra, "mtlpackage"), (extra, "mlpackage")])
            cases.extend([("gridsample_folded", "mlpackage"), ("compact", "mlpackage"), ("compact_batch", "mlpackage")])
        graphs[version] = cases
    if args.export:
        for size in SIZES:
            for version, cases in graphs.items():
                for warp in dict.fromkeys(w for w, _ in cases):
                    stem = name(version, size, warp)
                    if stem == "rife_v426_scale025":
                        continue
                    subprocess.run([sys.executable, HERE / "variants.py", version, size, warp], check=True)
                    if (warp, "mtlpackage") in cases:
                        subprocess.run([HERE / "build_mtlpackage.sh", stem], check=True)
        subprocess.run([HERE / "build_mtlpackage.sh", "rife_v426_scale025_gridsample"], check=True)
    binary = WEIGHTS / "native-verify"
    subprocess.run(["xcrun", "swiftc", "-O", HERE / "verify_metal.swift", "-o", binary], check=True)
    matrix = dict(host="Apple M4 Max, 40 GPU cores; 128 GB; macOS 27.3; Xcode 27.2", warmups=12, iterations=100,
                  lite_releases=LITE, official_list="https://github.com/hzwer/Practical-RIFE/blob/bbfd2ea90910789a860ea3e2b32a240cd577b75e/README.md#trained-model",
                  fp32_model_comparisons=[], measurements=[])
    for size, (content, h, w) in SIZES.items():
        images = fixture(content, h, w)
        inputs = [torch.from_numpy(x).float() for x in images]
        canonical = reference("v426", inputs, h, w)
        with TemporaryDirectory(dir=WEIGHTS) as tmp:
            directory = Path(tmp)
            for key, data in zip(("img0", "img1"), images):
                data.tofile(directory / f"{key}.f16")
            for version in PYRAMIDS:
                ref = canonical if version == "v426" else reference(version, inputs, h, w)
                matrix["fp32_model_comparisons"].append(dict(size=size, version=version, vs_v426=accuracy(ref, canonical, content)))
                wrapper_mae = {}
                for warp, ext in graphs[version]:
                    if warp not in wrapper_mae:
                        f, m = Candidate(version, warp, h, w).eval()(*inputs)
                        wrapper_mae[warp] = dict(flow=float((f-ref[0]).abs().mean()),
                                                 mask=float((m-ref[1]).abs().mean()))
                        if not all(math.isfinite(v) and v < 1e-4 for v in wrapper_mae[warp].values()):
                            raise ValueError(f"FP32 lowering regression: {version} {warp}: {wrapper_mae[warp]}")
                    package = artifact(version, size, warp, ext)
                    row = measure(binary, package, directory, inputs, content, ref, canonical)
                    row.update(size=size, version=version, warp=warp, fp32_wrapper_mae=wrapper_mae[warp])
                    matrix["measurements"].append(row)
                    print(package.name, row["timings"]["wall_ms"]["p50"], row["vs_own_fp32"], flush=True)
                    (WEIGHTS / "matrix-in-progress.json").write_text(json.dumps(matrix, indent=2, allow_nan=False) + "\n")
            if size == "4k":
                probe = artifact("v426", size, "gridsample", "mtlpackage")
                proc = subprocess.run([binary, probe, directory], text=True, capture_output=True)
                matrix["metal_resample_probe"] = dict(package=str(probe.relative_to(WEIGHTS)), exit_code=proc.returncode, stderr=proc.stderr.strip())
    unexpected = [r["package"] for r in matrix["measurements"] if not r["parity_pass"] and r["warp"] != "gridsample_fp16diag"]
    if unexpected:
        raise ValueError(f"Parity regression: {unexpected}")
    matrix.update(
        contract="FP16 NCHW [1,3,H,W] img0/img1 -> [1,4,H,W] flow + [1,1,H,W] mask; backward offsets in tensor pixels; mask weights img0",
        shapes={key: dict(content_height=ch, padded_height=h, width=w) for key, (ch, h, w) in SIZES.items()},
        fixture="validate_export.fixture: seed 426, fine texture, checkerboard, independently moving occluder and static HUD; zero bottom padding",
        latency="Sequential swiftc -O arm64, batch 1; compile/load, input upload and output readback excluded; linear sample percentiles. wall_ms: host synchronous request; gpu_ms: Metal4 commit feedback only. Core ML .cpuAndGPU does not expose kernel timestamps.",
        accuracy="Flow/mask errors over padded tensor, RGB over unpadded content in [0,1]. Each own reference uses its release IFNet and inference scale_list. Cross-model PSNR is agreement, not ground-truth interpolation accuracy; null PSNR denotes identical images (infinite).",
        parity_rule="finite outputs, mask in [0,1], own FP32 flow MAE <=0.25px, mask MAE <=0.02, RGB PSNR >=35dB, FP32 wrapper flow/mask MAE <0.0001",
    )
    if args.pipeline_binary:
        matrix["offscreen_pipeline"] = offscreen_trials(args.pipeline_binary.resolve())
    (HERE / "optimization-matrix.json").write_text(json.dumps(matrix, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
