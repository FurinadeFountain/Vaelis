#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11,<3.12"
# dependencies = ["numpy==1.26.4", "torch==2.7.0", "coremltools==9.0",
#                 "scikit-image==0.25.2", "opencv-python-headless==4.11.0.86"]
# ///
"""Paired PS5 benchmark. Execute from any directory on the Vaelis Mac."""
import argparse
import hashlib
import json
import math
import shutil
import subprocess as sp
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

import coremltools as ct
import cv2
import numpy as np
import torch

import metrics

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/rife_export"))
from scale_loo import Clip, H, W, midpoint, neg, to_yuv
from variants import SIZES
from evaluate import png_info

APP = ROOT / "Vaelis.app/Contents/MacOS/VaelisMVP"
WEIGHTS = APP.parents[1] / "Resources/models/weights"
SCALES = ("0.25", "0.33", "0.5")
CONFIGS = ("legacy", *SCALES)
MODEL = WEIGHTS / "rife_v426_scale025_compact_batch.mlpackage"
OUT = ROOT / "tools/quality_eval/results/jello-eval-ps5-20261206.json"
CLIPS = ("131611", "145752")


def source(label):
    return Path.home() / f"Movies/Vaelis/raw-20261206-{label}.vaelisclip"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def export(clip, out, mode, scale=None):
    args = [APP, "--eval-clip", clip, "--eval-out", out, "--eval-mode", mode,
            "--restoration", "mjpeg", "--scaler", "lanczos3AR", "--sharpen", "0"]
    if scale:
        args.extend(["--scale", scale, "--backend", "coreml-gpu", "--hud-protect", "--hud-mask", "none"])
    sp.run(args, check=True)


def select_window(clip):
    thumbs = []
    for i in range(len(clip.packets)):
        raw = clip.nv12(i)[:W*H].reshape(H, W)
        thumbs.append(cv2.resize(raw.astype(np.float32), (W//8, H//8), interpolation=cv2.INTER_AREA))
    motion = [float(np.abs(b-a).mean()) for a, b in zip(thumbs, thumbs[1:])]
    valid = [b[0] == a[0]+1 and 15e6 < b[1]-a[1] < 18e6 for a, b in zip(clip.packets, clip.packets[1:])]
    scores = {i: float(np.mean(motion[i:i+29])) for i in range(len(motion)-28) if all(valid[i:i+29])}
    start = max(scores, key=scores.get)
    return start, scores[start]


def window_export(tmp, label):
    clip = Clip(source(label))
    chosen = clip.select(24)
    start, motion = select_window(clip)
    work = tmp / label
    work.mkdir(exist_ok=True, parents=True)
    # The CLI has no start ordinal. Copy the header and 30 *unchanged packets*,
    # including frame IDs, restoration dither seeds, timestamps and payloads.
    short = work / "window.vaelisclip"
    with clip.path.open("rb") as src, short.open("wb") as dst:
        dst.write(src.read(clip.packets[0][2]-32))
        for _, _, offset, length in clip.packets[start:start+30]:
            src.seek(offset-32)
            dst.write(src.read(32+length))
    for scale in SCALES:
        export(short, work / f"alt-{scale}", "alternating", scale)
    selection = dict(loo=chosen, window_start=start, window_motion=motion,
                     capture_indices={i: clip.packets[i][0] for i in chosen},
                     clip_sha256=digest(clip.path), window_sha256=digest(short))
    (work / "selection.json").write_text(json.dumps(selection))


def png(folder, index):
    return folder / "frames" / f"{index:06d}.png"


def read(path):
    if png_info(path) != (W, H, 8):
        raise ValueError(f"{path}: not native 4K RGB8")
    arr = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if arr is None or arr.shape != (H, W, 3) or arr.dtype != np.uint8:
        raise ValueError(f"{path}: not native opaque RGB8")
    return arr


def luma(bgr):
    return metrics.luma(bgr.astype(np.float32) / 255)


def gradient(y):
    gx = cv2.Sobel(y, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(y, cv2.CV_32F, 0, 1, ksize=3)
    return gx, gy, np.hypot(gx, gy)


def legacy_inputs(image):
    # Undo the SDR DisplayComposite transfer, not the MJPEG restoration.
    # The inverse cannot undo the spatial producer's RGB8 quantization.
    levels = np.arange(256, dtype=np.float32) / 255
    linear = np.where(levels <= .04045, levels/12.92, ((levels+.055)/1.055)**2.4)
    rgb = linear[image[..., ::-1]] ** (1/2.4)
    return torch.from_numpy(rgb.transpose(2, 0, 1).copy())[None]


@torch.inference_mode()
def legacy(model, centers, a, b, dest):
    code = midpoint(model, SIZES["4k"], legacy_inputs(a), legacy_inputs(b), centers)
    # Native production warp writes FP16 before the SDR display transform.
    code = code.half().float()
    linear = code.pow(2.4)
    srgb = torch.where(linear <= .0031308, 12.92*linear, 1.055*linear.pow(1/2.4)-.055)
    rgb8 = srgb[0].clamp(0, 1).mul(255).round().byte().permute(1, 2, 0).numpy()
    if not cv2.imwrite(str(dest), rgb8[..., ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 1]):
        raise OSError(dest)


def legacy_export(work):
    sel = json.loads((work / "selection.json").read_text())
    y, x = torch.meshgrid((torch.arange(H)+.5)*(2/H)-1, (torch.arange(W)+.5)*(2/W)-1, indexing="ij")
    centers = torch.stack((x, y), -1)[None]
    compiled = ct.models.utils.compile_model(str(MODEL), destination_path=str(work / "legacy.mlmodelc"))
    model = ct.models.CompiledMLModel(compiled, compute_units=ct.ComputeUnit.CPU_AND_GPU)
    start = sel["window_start"]
    for name, pairs in [("legacy", [(int(k)-1, int(k)+1, int(k)//2) for k in sel["loo"]]),
                        ("alt-legacy", [(start+j, start+j+1, 2*j+1) for j in range(29)])]:
        dest = work / name
        (dest / "frames").mkdir(parents=True)
        for left, right, idx in pairs:
            a, b = [read(png(work / "spatial", j)) for j in (left, right)]
            legacy(model, centers, a, b, png(dest, idx))


def validate_manifest(work, folder, mode, sha, count, scale=None):
    m = json.loads((work / folder / "eval.json").read_text())
    s = m["strategy"]
    expected = dict(restoration="mjpeg", sharpenPercent=0, scaler="lanczos3AR", outputWidth=W, outputHeight=H,
                    scalerPaths=["Direct1:1+DisplayComposite"])
    if scale:
        tag = {"0.25": "025", "0.33": "033", "0.5": "05"}[scale]
        expected.update(backend="coreml-gpu", model=f"rife_v426_scale{tag}_compact_batch.mlpackage",
                        staticGuard=True, hudProtection=True, hudMask="none")
    frame_counts = {"spatial": count, "vfi-loo": (count-1)//2, "alternating": 2*count-1}
    if len(list((work / folder / "frames").glob("*.png"))) != frame_counts[mode]:
        raise ValueError(f"Incomplete {mode} export: {folder}")
    if (m["sourceID"] != f"sha256:{sha}:0+{count}" or m["mode"] != mode or m["sourceFrames"] != count
            or m["sourceFPS"] != "60/1" or any(s[k] != v for k, v in expected.items())):
        raise ValueError(f"Producer mismatch: {m}")
    return m


def flat_patch(a, gt, b):
    # Choose a non-black, non-clipped 32x32 patch using references only.
    tile = 32
    def block_mean(y):
        return cv2.resize(y[:H//tile*tile], (W//tile, H//tile), interpolation=cv2.INTER_AREA)
    level = block_mean(gt)
    var = np.maximum(0, block_mean(gt*gt)-level**2)
    change = block_mean(abs(a-gt) + abs(b-gt)) / 2
    cost = np.sqrt(var) + change
    cost[(level < .15) | (level > .85)] = np.inf
    r, c = np.unravel_index(np.argmin(cost), cost.shape)
    return dict(x=int(c*tile), y=int(r*tile), size=tile, level=float(level[r,c]),
                gt_luma_sd=float(np.sqrt(var[r,c])), endpoint_mae=float(change[r,c]))


def mean(a):
    return float(np.mean(a, dtype=np.float64))


def per_loo(work, i, space):
    ref = [png(work / "spatial", j) for j in (i-1, i, i+1)]
    a, gt, b = map(read, ref)
    ya, yg, yb = map(luma, (a, gt, b))
    gx, gy, mag = gradient(yg)
    roi = (np.abs(yb-ya) >= .06) & (mag >= .06)
    n = int(roi.sum())
    if not n:
        raise ValueError(f"Empty moving-contour ROI at {i}")
    gx, gy, mag = gx[roi], gy[roi], mag[roi]
    patch = flat_patch(ya, yg, yb)
    region = np.s_[patch["y"]:patch["y"]+32, patch["x"]:patch["x"]+32]
    patches = {}
    with TemporaryDirectory(dir=space) as path:
        tmp = Path(path)
        # Each triplet has a separate VMAF run. Never score unrelated images
        # as consecutive video frames or include the two perfect bookends.
        yuv = []
        for idx, p in enumerate(ref):
            link = tmp / f"ref{idx}.png"
            link.symlink_to(p)
            yuv.append(to_yuv(link))
        configs = {}
        for name in CONFIGS:
            p = png(work / name, i//2)
            pred = read(p)
            err = pred.astype(np.float32) - gt
            px, py, pm = gradient(luma(pred))
            pm = pm[roi]
            cosine = (px[roi]*gx + py[roi]*gy)/(pm*mag + 1e-12)
            angle = np.rad2deg(np.arccos(np.clip(cosine, -1, 1)))
            mse, roi_mse = mean(err**2), mean(err[roi]**2)
            dest = tmp / "pred.png"
            dest.symlink_to(p)
            configs[name] = dict(mse=mse, psnr=psnr(mse), roi_mse=roi_mse, roi_psnr=psnr(roi_mse),
                                 roi_mae=mean(abs(err[roi])), gt_gradient=mean(mag), pred_gradient=mean(pm),
                                 sharpness=mean(pm)/mean(mag), angle_deg=mean(angle*mag)/mean(mag),
                                 vmaf_neg=neg(*yuv, to_yuv(dest), tmp),
                                 ssim2=float(sp.check_output(["ssimulacra2", ref[1], p], text=True)))
            dest.unlink()
            if name in ("legacy", "0.25"):
                patches[name] = pred[region].astype(int)
    d = patches["legacy"] - patches["0.25"]
    patch.update(mae_rgb8=mean(abs(d)), max_rgb8=int(abs(d).max()), bias_rgb8=mean(d))
    return dict(ordinal=i, roi_pixels=n, roi_fraction=n/(W*H), flat_patch=patch, configs=configs)


def psnr(mse):
    return 10*math.log10(255**2/mse)


def per_alt(work, start, j):
    a, b = [luma(read(png(work / "spatial", start+k))) for k in (j, j+1)]
    moving = np.abs(b-a) >= .06
    orig = mean((gradient(a)[2][moving]+gradient(b)[2][moving]) / 2)
    prior = metrics.gradient_energy(a)
    configs = {}
    for name in CONFIGS:
        dest = work / f"alt-{name}"
        y = luma(read(png(dest, 2*j+1)))
        gen = mean(gradient(y)[2][moving])
        configs[name] = dict(mid_flicker=metrics.ratio(abs(metrics.gradient_energy(y)-prior), prior),
                             orig_gradient=orig, gen_gradient=gen, saw_pct=100*abs(gen-orig)/orig,
                             # Distinct from the repository metric: luma acceleration
                             # relative to endpoint displacement, not perceptual error.
                             second_diff=mean(abs(2*y-a-b))/mean(abs(b-a)))
    return dict(left=start+j, moving_pixels=int(moving.sum()), configs=configs)


def score(work, label):
    sel = json.loads((work / "selection.json").read_text())
    start = sel["window_start"]
    count = len(Clip(source(label)).packets)
    manifests = {}
    for name in ("spatial", *SCALES):
        manifests[name] = validate_manifest(work, name, "spatial" if name == "spatial" else "vfi-loo",
                                            sel["clip_sha256"], count, None if name == "spatial" else name)
    for name in SCALES:
        key = f"alt-{name}"
        manifests[key] = validate_manifest(work, key, "alternating", sel["window_sha256"], 30, name)
        for j in range(30):
            # Compare decoded pixels, independent of PNG chunks.
            if not np.array_equal(read(png(work / key, 2*j)), read(png(work / "spatial", start+j))):
                raise ValueError(f"Original slot mismatch at {label} {name} {j}")
    with ThreadPoolExecutor(max_workers=3) as pool:
        loo = list(pool.map(lambda k: per_loo(work, int(k), work), sel["loo"]))
        alt = list(pool.map(lambda j: per_alt(work, start, j), range(29)))
    return dict(selection=sel, manifests=manifests, loo=loo, alternating=alt)


def summarize(clips):
    loo = [r for c in clips for r in c["loo"]]
    alt = [r for c in clips for r in c["alternating"]]
    out = {}
    for config in CONFIGS:
        def avg(rows, key, weight=None, gradient=False):
            v = [r["configs"][config][key] for r in rows]
            w = [r[weight] if weight else 1 for r in rows]
            if gradient:
                w = [n*r["configs"][config]["gt_gradient"] for n,r in zip(w,rows)]
            return float(np.average(v, weights=w))
        mse = avg(loo, "mse")
        roi_mse = avg(loo, "roi_mse", "roi_pixels")
        go = avg(alt, "orig_gradient", "moving_pixels")
        gg = avg(alt, "gen_gradient", "moving_pixels")
        out[config] = dict(mse=mse, psnr=psnr(mse), vmaf_neg=avg(loo,"vmaf_neg"), ssim2=avg(loo,"ssim2"),
                           roi_fraction=mean([r["roi_fraction"] for r in loo]), roi_mse=roi_mse, roi_psnr=psnr(roi_mse),
                           roi_mae=avg(loo,"roi_mae","roi_pixels"), angle_deg=avg(loo,"angle_deg","roi_pixels",True),
                           sharpness=avg(loo,"pred_gradient","roi_pixels")/avg(loo,"gt_gradient","roi_pixels"),
                           mid_flicker=avg(alt,"mid_flicker"), second_diff=avg(alt,"second_diff"),
                           saw_pct=100*abs(gg-go)/go)
    for item in out.values():
        item["reduction_pct"] = {k: 100*(1-item[k]/out["legacy"][k]) for k in
                                 ("mse", "roi_mse", "angle_deg", "mid_flicker", "saw_pct", "second_diff")}
    return out


def finish(clips, output):
    protocol = dict(
        geometry=[W, H], image_space="native display-referred sRGB RGB8",
        legacy_model=MODEL.name, legacy_warp="bilinear field/mask and backward warp; no snapping or guard",
        loo_selection="highest 24 odd min(adjacent 8x8 area-mean Y8 MADs), 15 < dt_ms < 18, consecutive IDs",
        window_selection="largest mean adjacent 8x8 area-mean Y8 MAD over 30 consecutive original frames",
        roi="abs(Yb-Ya)>=0.06 and Ggt>=0.06; Rec.709 luma; unscaled 3x3 Sobel, reflect101",
        roi_pool="pooled RGB samples; orientation weighted by GT gradient magnitude; sharpness ratio of sums",
        temporal_pool="mid_flicker = mean(abs(HFmid-HFleft)/HFleft); saw_pct = percent difference of pooled moving-pixel means",
        moving_reference="abs(Yb-Ya)>=0.06; Gorig is mean Sobel magnitude of the two endpoints",
        second_diff="per-interval mean(abs(2*Ymid-Ya-Yb))/mean(abs(Yb-Ya)), then equal interval mean",
        units="MSE: RGB8 squared; MAE: RGB8; angle: degrees; PSNR: dB; fractions unless explicitly pct",
    )
    data = dict(schema=1, protocol=protocol, app_sha256=digest(APP),
                vmaf_version=sp.check_output(["vmaf", "--version"], stderr=sp.STDOUT, text=True).strip(),
                weights_sha256={p.name: digest(p/"Data/com.apple.CoreML/weights/weight.bin")
                                for p in WEIGHTS.glob("rife_v426_scale*_compact_batch.mlpackage")},
                clips=clips, summary={k:summarize([v]) for k,v in clips.items()}, pooled=summarize(clips.values()))
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=output.parent, delete=False) as staged:
        json.dump(data, staged, separators=(",", ":"), allow_nan=False)
        staged.write("\n")
    Path(staged.name).replace(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    torch.set_num_threads(4)
    cv2.setNumThreads(2)
    clips = {}
    with TemporaryDirectory(prefix="vaelis-jello-") as path:
        for label in CLIPS:
            tmp = Path(path)
            work = tmp / label
            window_export(tmp, label)
            export(source(label), work/"spatial", "spatial")
            for scale in SCALES:
                export(source(label), work/scale, "vfi-loo", scale)
            legacy_export(work)
            clips[label] = score(work, label)
            shutil.rmtree(work)
    finish(clips, args.out)


if __name__ == "__main__":
    main()
