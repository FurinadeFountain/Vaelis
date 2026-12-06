"""Paired 4K PS5 midpoint evaluation, independent of the running Vaelis renderer."""
import argparse
from contextlib import ExitStack
import ctypes
import json
from pathlib import Path
import struct
import subprocess as sp
from tempfile import TemporaryDirectory
from xml.etree import ElementTree

import coremltools as ct
import numpy as np
import torch
from torch.nn import functional as F

from variants import HIGH_RES, SIZES, artifact

PROFILES = {"025": ("4k", SIZES["4k"]), "033": ("4k-scale033", HIGH_RES["4k-scale033"]),
            "050": ("4k-scale05", HIGH_RES["4k-scale05"])}
W, H = 3840, 2160
PACKET = struct.Struct("<QQQII")
FF = ["ffmpeg", "-v", "error", "-nostdin", "-y"]


class Clip:
    def __init__(self, path):
        self.path = path
        self.packets = []
        with path.open("rb") as f:
            if f.read(8) != b"VLCL0001":
                raise ValueError("Invalid clip signature")
            header = json.loads(f.read(struct.unpack("<I", f.read(4))[0]))
            expected = dict(width=W, height=H, pixelFormat="420v", colorRange="videoRange",
                            compression="lz4", nominalFPS=60)
            if any(header[k] != v for k, v in expected.items()):
                raise ValueError(f"Unsupported clip header: {header}")
            while packet := f.read(PACKET.size):
                frame, pts, _, raw, n = PACKET.unpack(packet)
                if raw != W * H * 3 // 2 or not n:
                    raise ValueError("Invalid packet dimensions")
                self.packets.append((frame, pts, f.tell(), n))
                f.seek(n, 1)
            if f.tell() != path.stat().st_size:
                raise ValueError("Truncated clip")
        self.decode = ctypes.CDLL("/usr/lib/libcompression.dylib").compression_decode_buffer
        self.decode.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t,
                                ctypes.c_void_p, ctypes.c_int]
        self.decode.restype = ctypes.c_size_t

    def nv12(self, index):
        _, _, pos, n = self.packets[index]
        with self.path.open("rb") as f:
            f.seek(pos)
            data = f.read(n)
        raw = np.empty(W * H * 3 // 2 + 1, np.uint8)
        if self.decode(raw.ctypes.data, raw.size, data, n, None, 0x100) != raw.size - 1:
            raise ValueError("LZ4 decode failed")
        return raw[:-1]

    def select(self, count):
        # Rank only by input video, never by a candidate's error. Minimum adjacent
        # change penalizes one-sided scene cuts and repeated-frame triplets.
        previous = None
        changes = []
        for i in range(len(self.packets)):
            y = self.nv12(i)[:W*H].reshape(H, W)
            thumbnail = y.reshape(H//8, 8, W//8, 8).mean(axis=(1, 3), dtype=np.float32)
            if previous is not None:
                changes.append(float(np.abs(previous - thumbnail).mean()))
            previous = thumbnail
        scores = {}
        for i in range(1, len(changes), 2):
            idx = [self.packets[j][0] for j in (i-1, i, i+1)]
            dt = np.diff([self.packets[j][1] for j in (i-1, i, i+1)])
            if list(np.diff(idx)) == [1, 1] and np.all((dt > 15e6) & (dt < 18e6)):
                scores[i] = min(changes[i-1:i+1])
        winners = sorted(scores, key=scores.get, reverse=True)[:count]
        if len(winners) != count or min(scores[i] for i in winners) <= 0:
            raise ValueError("Insufficient valid moving triplets")
        return {i: scores[i] for i in sorted(winners)}

    def rgb(self, index):
        raw = torch.from_numpy(self.nv12(index)).float()
        y = (raw[:W*H].view(1, 1, H, W) - 16) / 219
        uv = (raw[W*H:].view(1, H//2, W//2, 2).permute(0, 3, 1, 2) - 128) / 224
        cb, cr = resize(uv, H, W).chunk(2, dim=1)
        return torch.cat((y + 1.5748*cr, y - .187324*cb - .468124*cr, y + 1.8556*cb), 1).clamp_(0, 1)


def resize(x, h, w):
    return F.interpolate(x, size=(h, w), mode="bilinear", align_corners=False)


def midpoint(model, dims, a, b, centers):
    content, h, w = dims
    inputs = {key: F.pad(resize(x, content, w), (0, 0, 0, h-content)).half().contiguous().numpy()
              for key, x in zip(("img0", "img1"), (a, b))}
    out = model.predict(inputs)
    flow, mask = (resize(torch.from_numpy(out[k]).float()[:, :, :content], H, W) for k in ("flow", "mask"))
    if not (flow.isfinite().all() and mask.isfinite().all() and mask.min() >= 0 and mask.max() <= 1):
        raise ValueError("Invalid prediction")
    # Convert grid-pixel backward offsets directly to normalized native coordinates.
    step = torch.tensor([2/w, 2/content]).view(1, 1, 1, 2)
    def warp(image, offset):
        grid = centers + offset.permute(0, 2, 3, 1) * step
        return F.grid_sample(image, grid, mode="bilinear", padding_mode="border", align_corners=False)
    return torch.lerp(warp(b, flow[:, 2:]), warp(a, flow[:, :2]), mask)


def rgb8(x):
    return x.mul(255).round().byte()[0].permute(1, 2, 0).contiguous().numpy()


def write_png(path, pixels):
    h, w = pixels.shape[:2]
    sp.run([*FF, "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-i", "pipe:0",
            "-frames:v", "1", "-compression_level", "1", path], input=pixels.tobytes(), check=True)


def to_yuv(path):
    dest = path.with_suffix(".yuv")
    sp.run([*FF, "-i", path, "-vf", "scale=out_color_matrix=bt709:in_range=pc:out_range=tv:flags=accurate_rnd+full_chroma_int",
            "-pix_fmt", "yuv444p10le", "-f", "rawvideo", dest], check=True)
    return dest


def neg(older, truth, newer, pred, temp):
    # Preserve true temporal context for the VMAF motion feature. Score just
    # the held-out center; never average in perfect flanking frames.
    with ExitStack() as stack:
        feeds = [stack.enter_context(sp.Popen(["cat", older, center, newer], stdout=sp.PIPE))
                 for center in (truth, pred)]
        for feed in feeds:
            stack.callback(feed.stdout.close)
        fds = [feed.stdout.fileno() for feed in feeds]
        xml = temp / "scores.xml"
        sp.run(["vmaf", "-q", "-r", f"/dev/fd/{fds[0]}", "-d", f"/dev/fd/{fds[1]}",
                "-w", str(W), "-h", str(H), "-p", "444", "-b", "10", "--threads", "4",
                "-m", "version=vmaf_4k_v0.6.1neg:name=neg", "--xml", "-o", xml],
               check=True, pass_fds=fds)
        if any(feed.wait() != 0 for feed in feeds):
            raise ValueError("Truncated VMAF input")
    frames = ElementTree.parse(xml).findall("./frames/frame")
    if len(frames) != 3 or frames[1].get("frameNum") != "1":
        raise ValueError("VMAF center missing")
    return float(frames[1].attrib["neg"])


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("clips", type=Path, nargs="+")
    parser.add_argument("--count", type=int, default=24)
    parser.add_argument("--select-only", action="store_true")
    parser.add_argument("--crop", nargs=6, metavar=("CLIP", "INDEX", "X", "Y", "W", "H"),
                        help="Clip basename, odd clip ordinal, native-resolution crop rectangle")
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be positive")
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(6)
    clips = [Clip(p) for p in args.clips]
    selected = {c.path.name: c.select(args.count) for c in clips}
    if args.crop:
        clip_name, ordinal, *rectangle = args.crop
        cx, cy, cw, ch = map(int, rectangle)
        if int(ordinal) not in selected.get(clip_name, {}):
            parser.error("--crop must identify a selected odd frame")
        if min(cx, cy) < 0 or min(cw, ch) < 1 or cx + cw > W or cy + ch > H:
            parser.error("--crop rectangle is outside the captured frame")
    (args.out / "selection.json").write_text(json.dumps(selected, indent=2))
    if args.select_only:
        for c in clips:
            i = max(selected[c.path.name], key=selected[c.path.name].get)
            write_png(args.out / f"preview-{c.path.stem}-{i}.png", rgb8(resize(c.rgb(i), 540, 960)))
        return
    y, x = torch.meshgrid((torch.arange(H)+.5)*(2/H)-1, (torch.arange(W)+.5)*(2/W)-1, indexing="ij")
    centers = torch.stack((x, y), -1)[None]
    rows = []
    with TemporaryDirectory(prefix="vaelis-scale-loo-") as tmp:
        temp = Path(tmp)
        models = {}
        for label, (profile, _) in PROFILES.items():
            pkg = artifact("v426", profile, "compact_batch", "mlpackage")
            compiled = ct.models.utils.compile_model(str(pkg), destination_path=str(temp / (label + ".mlmodelc")))
            models[label] = ct.models.CompiledMLModel(compiled, compute_units=ct.ComputeUnit.CPU_AND_GPU)
        for c in clips:
            for i, motion in selected[c.path.name].items():
                a, gt, b = [c.rgb(j) for j in (i-1, i, i+1)]
                ref = rgb8(gt)
                for label, pixels in (("a", rgb8(a)), ("ref", ref), ("b", rgb8(b))):
                    png = temp / (label + ".png")
                    write_png(png, pixels)
                    to_yuv(png)
                crop = args.crop and args.crop[0] == c.path.name and int(args.crop[1]) == i
                if crop:
                    target = args.out / "scale-crops"
                    target.mkdir(exist_ok=True)
                    write_png(target / "groundtruth.png", ref[cy:cy+ch, cx:cx+cw])
                for label, (_, dims) in PROFILES.items():
                    image = rgb8(midpoint(models[label], dims, a, b, centers))
                    if crop:
                        write_png(target / f"scale{label}.png", image[cy:cy+ch, cx:cx+cw])
                    png = temp / "pred.png"
                    write_png(png, image)
                    residual = image.astype(np.float32) - ref
                    mse = np.mean(residual**2, dtype=np.float64)
                    score = neg(temp/"a.yuv", temp/"ref.yuv", temp/"b.yuv", to_yuv(png), temp)
                    ssim2 = float(sp.check_output(["ssimulacra2", temp/"ref.png", png], text=True))
                    rows.append(dict(clip=c.path.name, ordinal=i, capture_index=c.packets[i][0],
                                     min_motion=motion, scale=label, mse=mse, psnr=10*np.log10(255**2/mse),
                                     vmaf_neg=score, ssimulacra2=ssim2))
                (args.out / "quality.json").write_text(json.dumps(rows, indent=2, allow_nan=False))
                print(c.path.name, i, flush=True)


if __name__ == "__main__":
    main()
