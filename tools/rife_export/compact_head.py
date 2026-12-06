"""Exact, sparse evaluation of the warps that precede IFBlock's bilinear decimation."""
import torch
from torch import nn
from torch.nn import functional as F


def active_pixels(length, factor):
    if factor <= 2:
        return torch.arange(length)
    # align_corners=False, even integer reduction: the center lies exactly
    # between these two input pixel centers. No other texel contributes.
    left = torch.arange(0, length, factor) + factor // 2 - 1
    return torch.stack((left, left + 1), 1).flatten()


class CompactGrid(nn.Module):
    def __init__(self, h, w, factor):
        super().__init__()
        self.factor = factor
        rows, cols = active_pixels(h, factor), active_pixels(w, factor)
        self.register_buffer("rows", rows)
        self.register_buffer("cols", cols)
        y, x = torch.meshgrid(torch.linspace(-1, 1, h)[rows], torch.linspace(-1, 1, w)[cols], indexing="ij")
        self.register_buffer("base", torch.stack((x, y))[None])
        self.register_buffer("step", torch.tensor([2/(w-1), 2/(h-1)]).view(1, 2, 1, 1))

    def prepare(self, features):
        return features

    def forward(self, features, flow):
        if self.factor > 2:
            flow = flow.index_select(2, self.rows).index_select(3, self.cols)
        xy = (self.base + self.step * flow).permute(0, 2, 3, 1)
        sampled = F.grid_sample(features, xy, padding_mode="border", align_corners=True)
        return sampled if self.factor == 1 else F.avg_pool2d(sampled, 2)


def resize(x, scale):
    return x if scale == 1 else F.interpolate(x, scale_factor=scale, mode="bilinear", align_corners=False)


def trim_final_features(last_block):
    # The last block has no successor. The last eight shuffled channels
    # are private refinement features and never reach either output.
    last = last_block.lastconv[0]
    last.weight = nn.Parameter(last.weight[:, :20].contiguous())
    last.bias = nn.Parameter(last.bias[:20].contiguous())
    last.out_channels = 20


class CompactHead(nn.Module):
    def __init__(self, net, height, width, pyramid, warp_class=CompactGrid, batched=False):
        super().__init__()
        self.net = net
        self.batched = batched
        self.pyramid = pyramid
        self.grids = nn.ModuleList(warp_class(height, width, s) for s in pyramid[1:])
        trim_final_features(getattr(net, f"block{len(pyramid)-1}"))

    def forward(self, img0, img1):
        if self.batched:
            f0, f1 = self.net.encode(torch.cat((img0, img1))).chunk(2, dim=0)
        else:
            f0, f1 = self.net.encode(img0), self.net.encode(img1)
        factor = self.pyramid[0]
        a, b, fa, fb = [resize(x, 1 / factor) for x in (img0, img1, f0, f1)]
        first = torch.cat((a, b, fa, fb, torch.full_like(a[:, :1], .5)), 1)
        # Supplying decimated inputs with scale=1 keeps the official IFBlock's
        # learned layers intact. Restore native-grid displacement and state below.
        d, m, feat = self.net.block0(first)
        flow = resize(d, factor) * factor
        state = resize(torch.cat((m, feat), 1), factor)
        source0 = self.grids[0].prepare(torch.cat((img0, f0), 1))
        source1 = self.grids[0].prepare(torch.cat((img1, f1), 1))
        if self.batched:
            both = torch.cat((source0, source1))
        for i, grid in enumerate(self.grids):
            s = self.pyramid[i+1]
            if self.batched:
                a, b = grid(both, flow.reshape(2, 2, *flow.shape[-2:])).chunk(2, dim=0)
            else:
                a, b = grid(source0, flow[:, :2]), grid(source1, flow[:, 2:])
            x = torch.cat((a[:, :3], b[:, :3], a[:, 3:], b[:, 3:], torch.full_like(a[:, :1], .5),
                           resize(state, 1/s), resize(flow, 1/s) / s), 1)
            block = getattr(self.net, f"block{i+1}")
            raw = block.lastconv(block.convblock(block.conv0(x)))
            flow = flow + resize(raw[:, :4], s) * s
            state = resize(raw[:, 4:], s)
        return flow, state[:, :1].sigmoid()
