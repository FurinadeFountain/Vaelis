"""Check a published split bundle against unmodified FP32 IFNet on recorded 4K frame pairs."""
import argparse
from collections import Counter
import json
from pathlib import Path

import coremltools as ct
from coremltools.models.compute_plan import MLComputePlan
import torch
from torch.nn import functional as F

from compact_head import resize
from export_ane_split import PROFILES, bundle_path, manifest_for, validate_graph
from flow_head import PYRAMID, load_network
from scale_loo import Clip


UNITS = ct.ComputeUnit.CPU_AND_NE


def load_bundle(manifest):
    directory = bundle_path(manifest)
    if json.loads((directory / "manifest.json").read_text()) != manifest:
        raise ValueError(f"Invalid manifest in {directory}")
    models = {}
    devices = Counter()
    for name, graph in manifest["subgraphs"].items():
        path = directory / graph["package"]
        validate_graph(path, graph)
        model = ct.models.MLModel(str(path), compute_units=UNITS)
        models[name] = model
        plan = MLComputePlan.load_from_path(model.get_compiled_model_path(), UNITS)
        for op in plan.model_structure.program.functions["main"].block.operations:
            if op.operator_name != "const":
                usage = plan.get_compute_device_usage_for_mlprogram_operation(op)
                devices[type(usage.preferred_compute_device).__name__ if usage else "unassigned"] += 1
    print(json.dumps({"scaleTag": manifest["scaleTag"], "preferredExecutableOps": devices}), flush=True)
    return models


def run_graph(model, src, dst, inputs):
    output = model.predict({src: inputs.half().contiguous().numpy()})[dst]
    result = torch.from_numpy(output).float()
    if not result.isfinite().all():
        raise ValueError(f"Non-finite output in {dst}")
    return result


def split_prediction(models, img0, img1):
    # Offline oracle for the Metal glue: preserve FP16 storage boundaries but do
    # bilinear coordinate math and accumulation in FP32, then round the stage state.
    from model.warplayer import warp
    a, b = img0, img1
    fa, fb = [run_graph(models["encode_single"], "img", "features", img) for img in (a, b)]
    sources = [torch.cat(pair, 1) for pair in ((a, fa), (b, fb))]
    flow = state = None
    for i, s in enumerate(PYRAMID):
        channels = [a, b, fa, fb, torch.full_like(a[:, :1], .5)]
        if i:
            channels.extend((state, flow / s))
        raw = run_graph(models[f"block{i}"], "x", "raw", resize(torch.cat(channels, 1), 1/s))
        delta = resize(raw[:, :4], s) * s
        flow = (delta if i == 0 else flow + delta).half().float()
        state = resize(raw[:, 4:], s)
        if i < len(PYRAMID) - 1:
            state = state.half().float()
            a, fa = warp(sources[0], flow[:, :2]).split((3, 4), 1)
            b, fb = warp(sources[1], flow[:, 2:]).split((3, 4), 1)
    mask = state.sigmoid().half().float()
    rgb = warp(img0, flow[:, :2]) * mask + warp(img1, flow[:, 2:]) * (1 - mask)
    return flow, mask, rgb


def compare(clip, index, manifest, models, net):
    w, h = manifest["contentWidth"], manifest["contentHeight"]
    pad = (0, manifest["paddedWidth"] - w, 0, manifest["paddedHeight"] - h)
    frames = [F.pad(F.interpolate(clip.rgb(i), (h, w), mode="bilinear", align_corners=False),
                    pad).half().float() for i in (index, index + 1)]
    flow, logits, merged = net(torch.cat(frames, 1), scale_list=PYRAMID)
    reference = (flow[-1], logits.sigmoid(), merged[-1])
    prediction = split_prediction(models, *frames)
    nonfinite = sum((~x.isfinite()).sum().item() for x in (*prediction, *reference))
    if nonfinite:
        raise ValueError(f"Non-finite padded predictions or references: {nonfinite}")
    df, dm, drgb = [(x - y)[:, :, :h, :w] for x, y in zip(prediction, reference)]
    psnr = (-10 * drgb.square().mean().log10()).item()
    print(json.dumps({"scaleTag": manifest["scaleTag"], "frames": [clip.packets[i][0] for i in (index, index+1)],
                      "flowMAE": df.abs().mean().item(), "maskMAE": dm.abs().mean().item(),
                      "rgbPSNR": psnr, "nonfinite": nonfinite}), flush=True)
    if psnr < 55:
        raise ValueError(f"RGB parity below 55 dB: {psnr}")


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scale", choices=[*PROFILES, "all"], required=True)
    parser.add_argument("--clip", type=Path, required=True)
    parser.add_argument("--pair-starts", type=int, nargs="+", default=[0],
                        help="zero-based indices of earlier frames (default: 0)")
    args = parser.parse_args()
    torch.set_num_threads(6)
    clip = Clip(args.clip)
    if any(i < 0 or i + 1 >= len(clip.packets) for i in args.pair_starts):
        parser.error("pair-starts must identify adjacent frame pairs within the clip")
    net = load_network()
    for scale in PROFILES if args.scale == "all" else [args.scale]:
        manifest = manifest_for(scale)
        models = load_bundle(manifest)
        for i in args.pair_starts:
            compare(clip, i, manifest, models, net)


if __name__ == "__main__":
    main()
