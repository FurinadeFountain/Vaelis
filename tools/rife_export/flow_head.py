"""Static midpoint RIFE head. Inference blocks and weights come from the official release."""
import argparse
import sys

import torch
from torch import nn

from acquire import UPSTREAM, VERSION, WEIGHTS, acquire

# (H_content, H_pad, W_pad); the horizontal dimension needs no padding.
RESOLUTIONS = {"0.25": (540, 576, 960), "0.5": (1080, 1088, 1920)}
PYRAMID = (16, 8, 4, 2, 1)


def arguments(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--version", choices=[VERSION], default=VERSION)
    parser.add_argument("--scale", choices=RESOLUTIONS, required=True)
    return parser


def package_path(scale):
    return WEIGHTS / f"rife_v426_scale{scale.replace('.', '')}.mlpackage"


def load_network():
    acquire()
    sys.path.insert(0, str(UPSTREAM))
    from train_log.IFNet_HDv3 import IFNet
    network = IFNet().eval()
    state = torch.load(UPSTREAM / "train_log/flownet.pkl", map_location="cpu", weights_only=True)
    # Only supervised-training branches are absent in the release's inference class.
    weights = {key.removeprefix("module."): val for key, val in state.items()
               if not key.startswith(("module.teacher.", "module.caltime."))}
    network.load_state_dict(weights, strict=True)
    return network


class RefinementWarp(nn.Module):
    def __init__(self, height, width):
        super().__init__()
        self.height = height
        self.width = width
        self.register_buffer("pixel_x", torch.arange(width, dtype=torch.int32).view(1, 1, 1, width))
        self.register_buffer("pixel_y", torch.arange(height, dtype=torch.int32).view(1, 1, height, 1))

    def prepare(self, features):
        return features

    def forward(self, features, flow):
        # A dynamic grid_sample compiles in Core ML but is rejected by the
        # M4 Metal ML encoder. Use the same four border-clamped bilinear taps.
        dx, dy = flow[:, :1], flow[:, 1:2]
        floor_x, floor_y = dx.floor(), dy.floor()
        frac_x, frac_y = dx - floor_x, dy - floor_y
        # Add integer offsets to integer pixel centers: storing an absolute
        # 1920-wide FP16 coordinate would destroy fractional displacements.
        x = self.pixel_x + floor_x.int()
        y = self.pixel_y + floor_y.int()
        x0, x1 = x.clamp(0, self.width - 1), (x + 1).clamp(0, self.width - 1)
        y0, y1 = y.clamp(0, self.height - 1), (y + 1).clamp(0, self.height - 1)
        flat = features.flatten(2)

        def tap(sx, sy):
            index = (sy * self.width + sx).reshape(-1)
            return torch.index_select(flat, 2, index).reshape_as(features)

        top, bottom = tap(x0, y0), tap(x0, y1)
        top = top + (tap(x1, y0) - top) * frac_x
        bottom = bottom + (tap(x1, y1) - bottom) * frac_x
        return top + (bottom - top) * frac_y


class RIFEFlowHead(nn.Module):
    def __init__(self, net, height, width, pyramid=PYRAMID):
        super().__init__()
        self.pyramid = pyramid
        self.net = net
        self.warp_features = RefinementWarp(height, width)

    def forward(self, img0, img1):
        f0, f1 = self.net.encode(img0), self.net.encode(img1)
        time = torch.full_like(img0[:, :1], 0.5)
        first = torch.cat((img0, img1, f0, f1, time), dim=1)
        flow, logits, feat = self.net.block0(first, scale=self.pyramid[0])
        # The same displacement samples both RGB and encoded features. Fuse
        # those reads; no final RGB synthesis is needed to return the head.
        source0 = self.warp_features.prepare(torch.cat((img0, f0), 1))
        source1 = self.warp_features.prepare(torch.cat((img1, f1), 1))
        blocks = [getattr(self.net, f"block{i}") for i in range(1, len(self.pyramid))]
        for block, factor in zip(blocks, self.pyramid[1:]):
            a = self.warp_features(source0, flow[:, :2])
            b = self.warp_features(source1, flow[:, 2:4])
            features = torch.cat((a[:, :3], b[:, :3], a[:, 3:], b[:, 3:], time, logits, feat), 1)
            delta, logits, feat = block(features, flow, scale=factor)
            flow = flow + delta
        return flow, torch.sigmoid(logits)
