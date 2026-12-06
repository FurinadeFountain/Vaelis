"""Verified Practical-RIFE release variants for native-backend comparison."""
from pathlib import Path
import argparse
import hashlib
import importlib.util
import json
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import coremltools as ct
from coremltools.converters.mil.mil.passes.defs.quantization import FP16ComputePrecision
from coremltools.converters.mil.mil.passes.pass_registry import register_pass
from coremltools.converters.mil.mil.scope import ScopeSource
import torch
from torch.nn import functional as F

from acquire import WEIGHTS, UPSTREAM, acquire
from flow_head import RefinementWarp, RIFEFlowHead, load_network
from export import convert, save, use_half_precision
from compact_head import CompactHead, CompactGrid, active_pixels

HERE = Path(__file__).resolve().parent
LITE = json.loads((HERE / "lite-releases.json").read_text())
PYRAMIDS = {"v426": (16, 8, 4, 2, 1), "v425lite": (32, 16, 8, 4, 1), "v422lite": (8, 4, 2, 1)}
FOLDED = {"gridsample_folded", "compact", "compact_batch", "compact_packed"}
SIZES = {"4k": (540, 576, 960), "1440p": (360, 384, 640)}
HIGH_RES = {"4k-scale033": (720, 768, 1280), "4k-scale05": (1080, 1088, 1920)}


def name(version, size, warp):
    profile = size.removeprefix("4k-") if size in HIGH_RES else (
        "1440p_scale025" if size == "1440p" else "scale025")
    base = f"rife_{version}_{profile}"
    return base if warp == "gather" else f"{base}_{warp}"


def artifact(version, size, warp, extension):
    diagnostic = warp == "gridsample_fp16diag" or (warp == "gridsample" and extension == "mtlpackage")
    directory = WEIGHTS / "diagnostics" if diagnostic else WEIGHTS
    return directory / f"{name(version, size, warp)}.{extension}"


def network(version):
    if version == "v426":
        return load_network()
    release = LITE[version]
    root = WEIGHTS / f"upstream-{version}"
    root.mkdir(exist_ok=True)
    archive = root / "release.zip"
    def verify(path, digest):
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected digest for {path}")

    # Publish only complete, verified files; failed downloads never poison the cache.
    with TemporaryDirectory(dir=root) as scratch:
        staged = Path(scratch) / "download"
        if not archive.exists():
            subprocess.run(["curl", "-fLsS", "--retry", "3", "-o", staged, release["url"]], check=True)
            verify(staged, release["sha256"])
            staged.replace(archive)
        verify(archive, release["sha256"])
        with ZipFile(archive) as z:
            for path, digest in release["members"].items():
                file = root / path
                if not file.exists():
                    staged.write_bytes(z.read(path))
                    verify(staged, digest)
                    file.parent.mkdir(exist_ok=True)
                    staged.replace(file)
                verify(file, digest)
    acquire()  # Pinned Practical-RIFE model/warplayer.py shared by all releases.
    sys.path.insert(0, str(UPSTREAM))
    spec = importlib.util.spec_from_file_location(version, root / "train_log/IFNet_HDv3.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    net = module.IFNet().eval()
    state = torch.load(root / "train_log/flownet.pkl", map_location="cpu", weights_only=True)
    weights = {k.removeprefix("module."): v for k, v in state.items()
               if not k.startswith(("module.teacher.", "module.caltime."))}
    net.load_state_dict(weights, strict=True)
    return net


class GridWarp(torch.nn.Module):
    def __init__(self, h, w):
        super().__init__()
        y, x = torch.meshgrid(torch.linspace(-1, 1, h), torch.linspace(-1, 1, w), indexing="ij")
        self.register_buffer("base", torch.stack((x, y))[None])
        self.register_buffer("step", torch.tensor([2/(w-1), 2/(h-1)]).view(1, 2, 1, 1))

    def prepare(self, features):
        return features

    def forward(self, features, flow):
        grid = (self.base + self.step * flow).permute(0, 2, 3, 1)
        return F.grid_sample(features, grid, padding_mode="border", align_corners=True)


class PackedWarp(RefinementWarp):
    """Pack 2x2 neighborhoods once per input; a single gather now serves four bilinear taps."""
    def prepare(self, features):
        padded = F.pad(features, (0, 1, 0, 1), mode="replicate")
        corners = (features, padded[:, :, :-1, 1:], padded[:, :, 1:, :-1], padded[:, :, 1:, 1:])
        return torch.cat(corners, 1).flatten(2).transpose(1, 2)

    def forward(self, packed, flow):
        dx, dy = flow[:, :1], flow[:, 1:2]
        floor_x, floor_y = dx.floor(), dy.floor()
        x, y = self.pixel_x + floor_x.int(), self.pixel_y + floor_y.int()
        # Outside the left/top border use only the clamped texel; right/bottom
        # duplicates already live in the packed neighborhood at the last texel.
        fx = torch.where(x < 0, 0.0, dx - floor_x)
        fy = torch.where(y < 0, 0.0, dy - floor_y)
        idx = y.clamp(0, self.height - 1) * self.width + x.clamp(0, self.width - 1)
        taps = torch.index_select(packed, 1, idx.flatten()).transpose(1, 2)
        a, b, c, d = taps.reshape(1, -1, flow.shape[2], flow.shape[3]).chunk(4, dim=1)
        top, bottom = a + (b - a) * fx, c + (d - c) * fx
        return top + (bottom - top) * fy


class CompactPackedWarp(PackedWarp):
    def __init__(self, h, w, factor):
        super().__init__(h, w)
        self.factor = factor
        self.register_buffer("rows", active_pixels(h, factor))
        self.register_buffer("cols", active_pixels(w, factor))
        self.pixel_x = self.cols.view(1, 1, 1, -1).int()
        self.pixel_y = self.rows.view(1, 1, -1, 1).int()

    def forward(self, packed, flow):
        if self.factor > 2:
            flow = flow.index_select(2, self.rows).index_select(3, self.cols)
        warped = super().forward(packed, flow)
        return warped if self.factor == 1 else F.avg_pool2d(warped, 2)


def extra_padding(version, h, w):
    # IFBlock's two stride-2 convolutions require 4 * coarsest pyramid factor.
    multiple = 4 * PYRAMIDS[version][0]
    return (0, -w % multiple, 0, -h % multiple)


@register_pass(namespace="vaelis")
class MixedGridPrecision(FP16ComputePrecision):
    def should_cast_parameter(self, op, param_name):
        if op.op_type == "resample" and param_name == "coordinates":
            return False
        return super().should_cast_parameter(op, param_name)


def mixed_precisions():
    passes = ct.PassPipeline()
    position = passes.passes.index("common::add_fp16_cast")
    passes.remove_passes({"common::add_fp16_cast"})
    key = "vaelis::MixedGridPrecision"
    passes.insert_pass(position, key)
    passes.set_options(key, {"op_selector": lambda op: op.op_type == "resample" or
                             not {"GridWarp", "CompactGrid"}.intersection(op.scopes.get(ScopeSource.TORCHSCRIPT_MODULE_TYPE, []))})
    return passes


def fold_residuals(net):
    # In FP32, beta * conv(x) + x is a single convolution with the identity
    # added to its center tap. This preserves the trained affine operator.
    for name, block in net.named_children():
        if not name.startswith("block"):
            continue
        for i, residual in enumerate(block.convblock):
            conv = residual.conv
            beta = residual.beta.flatten()
            conv.weight.mul_(beta.view(-1, 1, 1, 1))
            conv.bias.mul_(beta)
            channels = torch.arange(beta.numel())
            conv.weight[channels, channels, 1, 1] += 1
            block.convblock[i] = torch.nn.Sequential(conv, residual.relu)
    return net


class Candidate(torch.nn.Module):
    def __init__(self, version, warp, h, w):
        super().__init__()
        self.h, self.w = h, w
        self.pad = extra_padding(version, h, w)
        self.pad_needed = any(self.pad)
        ih, iw = h + self.pad[3], w + self.pad[1]
        net = network(version)
        if warp in FOLDED:
            fold_residuals(net)
        if warp.startswith("compact"):
            kind = CompactPackedWarp if warp == "compact_packed" else CompactGrid
            self.head = CompactHead(net, ih, iw, PYRAMIDS[version], kind, batched=warp == "compact_batch")
            return
        self.head = RIFEFlowHead(net, ih, iw, PYRAMIDS[version])
        if warp.startswith("gridsample"):
            self.head.warp_features = GridWarp(ih, iw)
        elif warp == "packed":
            self.head.warp_features = PackedWarp(ih, iw)

    def forward(self, img0, img1):
        if not self.pad_needed:
            return self.head(img0, img1)
        flow, mask = self.head(F.pad(img0, self.pad), F.pad(img1, self.pad))
        return flow[:, :, :self.h, :self.w], mask[:, :, :self.h, :self.w]


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version", choices=PYRAMIDS)
    profiles = SIZES | HIGH_RES
    parser.add_argument("size", choices=profiles)
    parser.add_argument("warp", choices=("gather", "gridsample", "packed", "gridsample_folded", "compact", "compact_packed", "compact_batch", "gridsample_fp16diag"))
    args = parser.parse_args()
    if args.size in HIGH_RES and (args.version, args.warp) != ("v426", "compact_batch"):
        parser.error("Higher-resolution profiles require v426 compact_batch")
    _, h, w = profiles[args.size]
    stem = name(args.version, args.size, args.warp)
    if stem == "rife_v426_scale025":
        parser.error("Use the verified baseline; not overwriting it")
    head = Candidate(args.version, args.warp, h, w).eval()
    passes = mixed_precisions() if args.warp in FOLDED else None
    if args.warp == "gridsample_fp16diag":
        passes = ct.PassPipeline()
        passes.set_options("common::add_fp16_cast", {"op_selector": lambda op: use_half_precision(op)
                           or "GridWarp" in op.scopes.get(ScopeSource.TORCHSCRIPT_MODULE_TYPE, [])})
    model = convert(head, (1, 3, h, w), passes)
    path = artifact(args.version, args.size, args.warp, "mlpackage")
    path.parent.mkdir(exist_ok=True)
    save(model, path, args.version, h, w)


if __name__ == "__main__":
    main()
