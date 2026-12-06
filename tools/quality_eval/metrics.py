"""Vaelis offline metrics. Arrays are BGR; PQ10 uses a separate P3/D65 path."""
import math

import cv2
import numpy as np
from skimage.color import deltaE_ciede2000, xyz2lab


def read(path):
    frame = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if (frame is None or frame.ndim != 3 or frame.shape[2] != 3 or
            frame.dtype not in (np.uint8, np.uint16)):
        raise ValueError(f"{path}: expected opaque RGB8/RGB16 PNG")
    return frame.astype(np.float32) / np.iinfo(frame.dtype).max


def luma(frame):
    return cv2.transform(frame, np.array([[.0722, .7152, .2126]], np.float32))


def gradient_energy(y):
    """RMS first difference, with horizontal and vertical bonds equally weighted."""
    return float(np.sqrt((np.mean(np.diff(y, axis=1)**2, dtype=np.float64)
                          + np.mean(np.diff(y, axis=0)**2, dtype=np.float64)) / 2))


def ratio(a, b):
    return a / b if b > 1e-7 else None


def ringing(y):
    """Inspect isolated rising/falling step profiles, in both orientations."""
    overshoots = []
    for view in (y, y.T):
        # Work in bands to bound scratch memory even at 5K.
        for start in range(0, len(view), 128):
            band = view[start:start + 128]
            left, right = band[:, :-9], band[:, 9:]
            step = right - left
            center = band[:, 5:-4] - band[:, 4:-5]
            stable = ((abs(band[:, 1:-8] - left) < .01)
                      & (abs(band[:, 8:-1] - right) < .01))
            use = stable & (abs(step) > .10) & (center * np.sign(step) > .50 * abs(step))
            if not use.any():
                continue
            low, high = np.minimum(left, right)[use], np.maximum(left, right)[use]
            halo = np.zeros_like(low)
            for offset in range(2, 8):
                near = band[:, offset:offset + step.shape[1]][use]
                halo = np.maximum(halo, np.maximum(near - high, low - near))
            overshoots.append(halo / (high - low))
    if not overshoots:
        return None
    return float(np.percentile(np.concatenate(overshoots), 95))


def edge_alignment(frame, y):
    """Fraction of strong chromatic bonds also crossing a luma edge, same axis."""
    hits = count = 0
    for axis in (0, 1):
        dy = np.diff(y, axis=axis)
        db = (np.diff(frame[..., 0], axis=axis) - dy) / 1.8556
        dr = (np.diff(frame[..., 2], axis=axis) - dy) / 1.5748
        chromatic = np.hypot(db, dr) > .045
        count += int(np.sum(chromatic))
        hits += int(np.sum(chromatic & (np.abs(dy) > .04)))
    return hits / count if count else None


def lab(bgr):
    # Explicit D65 sRGB matrix: avoid per-pixel BLAS calls on strided 5K rows.
    linear = np.where(bgr <= .04045, bgr / 12.92, ((bgr + .055) / 1.055)**2.4)
    b, g, r = np.moveaxis(linear, -1, 0)
    xyz = np.stack((.4124564*r + .3575761*g + .1804375*b,
                    .2126729*r + .7151522*g + .0721750*b,
                    .0193339*r + .1191920*g + .9503041*b), axis=-1)
    return xyz2lab(xyz)


def delta_e(ref, dist):
    """Mean of per-pixel standard CIEDE2000 (D65/2°, unit parametric factors)."""
    total = 0.
    for start in range(0, len(dist), 64):
        a = lab(ref[start:start+64])
        b = lab(dist[start:start+64])
        total += np.sum(deltaE_ciede2000(a, b), dtype=np.float64)
    return float(total / (dist.shape[0] * dist.shape[1]))


# Green interval within yellow interval; limits inclusive. None = unbounded.
BANDS = {
    "vmaf4k": ((95, None), (85, None)),
    "vmaf_neg": ((95, None), (85, None)),
    "enhancement_gap": ((None, 1), (None, 3)),
    "ssimulacra2": ((85, None), (70, None)),
    "hf_ratio": ((.88, 1.12), (.78, 1.25)),
    "overshoot": ((None, .03), (None, .08)),
    "cambi": ((None, 2), (None, 5)),
    "delta_e00": ((None, 1), (None, 2)),
    "ciede_weighted_error": ((None, 1), (None, 2)),
    "chroma_alignment": ((.85, None), (.65, None)),
    "mid_flicker": ((None, .05), (None, .12)),
}


def summarize(rows):
    result = {}
    for key in sorted(set().union(*(r.keys() for r in rows)) - {"frame", "source_index"}):
        values = [r[key] for r in rows if r.get(key) is not None]
        item = {"n": len(values), "mean": None, "p05": None, "p95": None, "band": "n/a"}
        if values:
            mean = float(np.mean(values))
            item.update(mean=mean, p05=float(np.percentile(values, 5)),
                        p95=float(np.percentile(values, 95)))
            if key in BANDS:
                item["band"] = "red"
                for label, (lo, hi) in zip(("green", "yellow"), BANDS[key]):
                    if (lo is None or lo <= mean) and (hi is None or mean <= hi):
                        item["band"] = label
                        break
        result[key] = item
    return result


def _clamp(score):
    return max(0., min(100., score))


def _hf_score(ratio):
    if ratio < .95:
        return _clamp(100 - (.95 - ratio) * 320)
    if ratio > 1.12:
        return _clamp(100 - (ratio - 1.12) * 240)
    return 100.


def _sharp_score(ratio, gap):
    return _clamp(_hf_score(ratio) - 10 * max(0., gap - 1))


# Inputs are unrounded clip means, not per-frame normalized scores.
VQI_AXES = {
    "neg": (("vmaf_neg",), _clamp),
    "ssim2": (("ssimulacra2",), _clamp),
    "sharp": (("hf_ratio", "enhancement_gap"), _sharp_score),
    "hf": (("hf_ratio",), _hf_score),
    "cambi": (("cambi",), lambda c: 100 * math.exp(-max(0., c) / 3)),
    "color": (("delta_e00",), lambda d: 100 * math.exp(-max(0., d) / 2)),
    "chroma": (("chroma_alignment",), lambda a: _clamp(100 * (a - .50) / .40)),
    "flicker": (("mid_flicker",), lambda f: _clamp(100 * (1 - f))),
}
SPATIAL_WEIGHTS = dict(neg=.30, ssim2=.20, sharp=.15, cambi=.15, color=.10, chroma=.10)
VFI_WEIGHTS = dict(neg=.35, hf=.20, cambi=.15, color=.15, chroma=.15)


def quality_index(mode, summary):
    if mode == "spatial":
        name, weights = "vqi_spatial", SPATIAL_WEIGHTS
    elif mode == "vfi-loo":
        name, weights = "vqi_vfi", VFI_WEIGHTS
    elif mode == "no-ref":
        name = "vqi_noref"
        weights = (dict(cambi=.45, chroma=.35, flicker=.20) if "mid_flicker" in summary
                   else dict(cambi=.55, chroma=.45))
    else:
        raise ValueError(f"unknown VQI mode: {mode}")

    breakdown = {}
    for axis, weight in weights.items():
        keys, normalize = VQI_AXES[axis]
        inputs = {key: summary.get(key, {}).get("mean") for key in keys}
        score = None if None in inputs.values() else normalize(*inputs.values())
        breakdown[axis] = dict(inputs=inputs, weight=weight, score=score,
                               points=None if score is None else weight * score)
    points = [item["points"] for item in breakdown.values()]
    total = None if None in points else math.fsum(points)
    band = "n/a"
    if total is not None:
        band = "green" if total >= 88 else "yellow" if total >= 75 else "red"
    return name, dict(score=total, band=band, breakdown=breakdown)


# Display P3 (D65), columns reordered for OpenCV's BGR channel order.
P3_XYZ = np.array([[.4865709486482162, .2656676931690931, .1982172852343625],
                   [.2289745640697488, .6917385218365064, .0792869140937450],
                   [0, .0451133818589026, 1.043944368900976]], np.float64)[:, ::-1].copy()
P3_WHITE = P3_XYZ.sum(axis=1)
PQ_POWER = (np.arange(1024) / 1023) ** (32 / 2523)
PQ_NITS = 10000 * (np.maximum(PQ_POWER - 3424 / 4096, 0) /
                   (2413 / 128 - 2392 / 128 * PQ_POWER)) ** (16384 / 2610)


def pq_codes(path):
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None or image.dtype != np.uint16 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"{path}: expected RGB16 PQ PNG")
    if np.bitwise_or.reduce(image.ravel()) & 63:
        raise ValueError(f"{path}: expected PQ10 stored in the high 10 bits")
    return image >> 6


def write_pq444(codes, file):
    """BT-style nonconstant-luminance matrix in nonlinear P3 PQ code space.
    libvmaf CAMBI assumes limited range. Luma: 64..940, chroma: 64..960.
    """
    y = cv2.transform(codes.astype(np.float64), P3_XYZ[1:2])
    np.rint(64 + (876 / 1023) * y).astype('<u2').tofile(file)
    for k in (0, 2):  # B-Y, then R-Y
        chroma = (codes[..., k] - y) / (2 * (1 - P3_XYZ[1, k]))
        np.rint(512 + (896 / 1023) * chroma).astype('<u2').tofile(file)


def pq_lab(codes, sdr_nits):
    xyz = cv2.transform(PQ_NITS[codes], P3_XYZ) / sdr_nits
    # CIE 1976 Lab with the same SDR-white D65 illuminant for both images.
    t = xyz / P3_WHITE
    d = 6 / 29
    f = np.where(t > d**3, np.cbrt(t), t / (3 * d*d) + 4 / 29)
    l, a, b = 116*f[..., 1]-16, 500*(f[..., 0]-f[..., 1]), 200*(f[..., 1]-f[..., 2])
    return np.stack([l, a, b], axis=-1), xyz[..., 1]


def pq_color_shift(ref, dist, sdr_nits):
    totals = {k: [0., 0] for k in ("midtone_de00", "skin_de00", "highlight_de00")}
    for pos in range(0, len(ref), 96):
        r, d = ref[pos:pos+96], dist[pos:pos+96]
        lab, y = pq_lab(r, sdr_nits)
        l, a, b = lab.transpose(2, 0, 1)
        masks = (y <= .45, (a > 3) & (b > 5) & (l >= 25) & (l <= 80),
                 (y > .45) | (a*a + b*b > 40**2))
        # Equal PQ triples have exactly zero CIEDE2000.
        changed = np.any(r != d, axis=-1)
        error = np.zeros_like(y)
        if changed.any():
            other, _ = pq_lab(d[changed][None, ...], sdr_nits)
            error[changed] = deltaE_ciede2000(lab[changed], other[0])
        for key, mask in zip(totals, masks):
            totals[key][0] += error.sum(where=mask)
            totals[key][1] += int(np.count_nonzero(mask))
    return totals
