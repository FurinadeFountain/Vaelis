#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["numpy==2.2.6", "opencv-python-headless==4.12.0.88", "scikit-image==0.25.2"]
# ///
"""Score spatial, interpolation, unreferenced SDR, or calibrated Display P3 PQ exports."""
import argparse
from contextlib import ExitStack
from fractions import Fraction
import json
from pathlib import Path
import re
import struct
import subprocess as sp
import sys
from xml.etree import ElementTree
from tempfile import TemporaryDirectory

import cv2
import numpy as np

import metrics

FF = ["ffmpeg", "-nostdin", "-v", "error", "-xerror"]
RGB_TO_YUV = "scale=out_color_matrix=bt709:in_range=pc:out_range=tv:flags=accurate_rnd+full_chroma_int"
FF_PNG = ["-start_number", "0"]
MODEL = ["-m", "version=vmaf_4k_v0.6.1:name=vmaf4k",
         "-m", "version=vmaf_4k_v0.6.1neg:name=vmaf_neg", "--feature", "ciede"]


def png_info(path, xdr=False):
    tagged = False
    with path.open("rb") as f:
        if f.read(8) != b"\x89PNG\r\n\x1a\n":
            raise ValueError(f"{path}: not PNG")
        while header := f.read(8):
            size, name = struct.unpack(">I4s", header)
            if name == b"IHDR":
                w, h, depth, kind, *_ = struct.unpack(">IIBBBBB", f.read(size))
                if kind != 2 or depth not in (8, 16):
                    raise ValueError(f"{path}: expected RGB8 or RGB16")
            elif name == b"IDAT":
                if xdr and (not tagged or depth != 16):
                    raise ValueError(f"{path}: need RGB16 with Display P3 PQ cICP")
                return w, h, depth
            elif name == b"iCCP":
                raise ValueError(f"{path}: convert ICC-managed images to sRGB first")
            elif name == b"gAMA":
                if abs(int.from_bytes(f.read(size), "big") - 45455) > 10:
                    raise ValueError(f"{path}: not standard sRGB gamma")
            elif name == b"cHRM":
                expected = (31270, 32900, 64000, 33000, 30000, 60000, 15000, 6000)
                coords = struct.unpack(">8I", f.read(size))
                if any(abs(a-b) > 10 for a, b in zip(coords, expected)):
                    raise ValueError(f"{path}: non-sRGB primaries or white point")
            elif name == b"cICP":
                tagged = f.read(size) == (bytes([12, 16, 0, 1]) if xdr else bytes([1, 13, 0, 1]))
                if not tagged:
                    raise ValueError(f"{path}: unexpected color encoding")
            else:
                f.seek(size, 1)
            f.seek(4, 1)
    raise ValueError(f"{path}: missing PNG data")


def producer_manifest(path):
    manifest = path / "eval.json"
    if not manifest.is_file():
        return None
    m = json.loads(manifest.read_text())
    required = {"schema", "mode", "sourceID", "sourceFrames", "sourceFPS", "strategy"}
    if not isinstance(m, dict) or not required.issubset(m) or m["schema"] != 1:
        raise ValueError(f"{manifest}: incomplete/unknown producer manifest")
    if (m["mode"] not in ("spatial", "vfi-loo", "alternating", "xdr-pq")
            or not isinstance(m["sourceID"], str) or not m["sourceID"]
            or type(m["sourceFrames"]) is not int or m["sourceFrames"] < 1
            or not isinstance(m["strategy"], dict) or not m["strategy"]):
        raise ValueError(f"{manifest}: invalid producer metadata")
    if Fraction(str(m["sourceFPS"])) <= 0:
        raise ValueError(f"{manifest}: invalid source frame rate")
    return m


def load_sequence(path, tmp, png_fps, manifest):
    path = path.resolve(strict=True)
    if manifest:
        path = path / "frames"
    rate = None
    if path.is_file():
        probe = ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                 "stream=avg_frame_rate,color_space,color_transfer,color_range,color_primaries:"
                 "frame=best_effort_timestamp_time", "-of", "json", str(path)]
        info = json.loads(sp.check_output(probe))
        if not info.get("streams"):
            raise ValueError(f"{path}: no video stream")
        video = info["streams"][0]
        for field in ("color_space", "color_primaries"):
            if video.get(field) != "bt709":
                raise ValueError(f"{path}: need explicitly tagged SDR BT.709 {field}")
        if video.get("color_transfer") not in ("bt709", "iec61966-2-1") or video.get("color_range") not in ("pc", "tv"):
            raise ValueError(f"{path}: need explicit SDR transfer and range; no automatic HDR map")
        rate = Fraction(video["avg_frame_rate"])
        stamps = [float(f["best_effort_timestamp_time"]) for f in info["frames"]]
        if rate <= 0 or any(abs((t - stamps[0]) * float(rate) - i) > .1 for i, t in enumerate(stamps)):
            raise ValueError(f"{path}: nonuniform timestamps; supply a verified aligned sequence")
        tmp.mkdir()
        conversion = ("colorspace=all=bt709:trc=srgb:range=tv:format=yuv444p12,"
                      "scale=in_color_matrix=bt709:in_range=tv:out_range=pc,format=rgb48be")
        sp.run([*FF, "-noautorotate", "-i", path, "-map", "0:v:0", "-vf", conversion,
                "-fps_mode", "passthrough", "-color_trc", "iec61966-2-1",
                *FF_PNG, tmp / "%06d.png"], check=True)
        frames = sorted(tmp.glob("*.png"))
        if len(frames) != len(stamps):
            raise ValueError("decoded frame count differs from packet timeline")
    else:
        numbered = []
        prefixes = set()
        for f in path.glob("*.png"):
            m = re.fullmatch(r"(.*?)(\d+)", f.stem)
            if not m:
                raise ValueError(f"{f}: need sequentially numbered PNGs")
            prefixes.add(m[1])
            numbered.append((int(m[2]), f))
        numbered.sort()
        if len(prefixes) != 1 or any(b[0] != a[0]+1 for a, b in zip(numbered, numbered[1:])):
            raise ValueError(f"{path}: expected one contiguous numbered PNG sequence")
        frames = [f for _, f in numbered]
        rate = png_fps
        if manifest:
            mode = manifest["mode"]
            n = manifest["sourceFrames"]
            expected = {"xdr-pq": n, "spatial": n, "vfi-loo": (n-1)//2, "alternating": 2*n-1}[mode]
            if len(frames) != expected or any(f.name != f"{i:06d}.png" for i, f in enumerate(frames)):
                raise ValueError(f"{path}: filenames/count do not match producer manifest")
            rate = Fraction(str(manifest["sourceFPS"])) * {
                "xdr-pq": 1, "spatial": 1, "vfi-loo": Fraction(1, 2), "alternating": 2}[mode]
    if not frames:
        raise ValueError(f"{path}: empty frame sequence")
    shapes = {png_info(f, manifest and manifest["mode"] == "xdr-pq") for f in frames}
    if len(shapes) != 1:
        raise ValueError(f"{path}: frame format changes inside sequence")
    return frames, shapes.pop(), rate


def link_sequence(frames, path):
    path.mkdir()
    for i, frame in enumerate(frames):
        (path / f"{i:06d}.png").symlink_to(frame)
    return path / "%06d.png"


def vmaf_rows(ref, dist, size, full, work, window):
    # The raw 10-bit 4:4:4 streams travel through pipes; no 50 GB YUV scratch files.
    with ExitStack() as stack:
        pipes = []
        for sequence in (ref, dist):
            proc = stack.enter_context(sp.Popen(
                [*FF, *FF_PNG, "-i", sequence, "-vf", RGB_TO_YUV, "-pix_fmt", "yuv444p10le",
                 "-f", "rawvideo", "pipe:1"], stdout=sp.PIPE))
            stack.callback(proc.stdout.close)
            pipes.append(proc)
        fds = [proc.stdout.fileno() for proc in pipes]
        output = work / "vmaf.xml"
        cmd = ["vmaf", "-q", "-r", f"/dev/fd/{fds[0]}", "-d", f"/dev/fd/{fds[1]}",
               "-w", str(size[0]), "-h", str(size[1]), "-p", "444", "-b", "10",
               *(MODEL if full else ["-n"]), "--feature", ("cambi" if window == 65 else f"cambi=window_size={window}"), "--threads", "4",
               "--xml", "-o", output]
        try:
            sp.run(cmd, pass_fds=fds, check=True)
        finally:
            for proc in pipes:
                proc.stdout.close()
        for proc in pipes:
            if proc.wait() != 0:
                raise RuntimeError("FFmpeg metric input conversion failed")
    xml = ElementTree.parse(output)
    frames = [{k: float(v) for k, v in frame.attrib.items()} for frame in xml.findall("./frames/frame")]
    return xml.getroot().attrib["version"], frames


def export_preview(pattern, rate, out):
    # Encode a conventional BT.709 SDR movie from the display-referred sRGB frames.
    transfer = (RGB_TO_YUV + ",format=yuv444p12le,colorspace=iall=bt709:itrc=srgb:"
                "irange=tv:all=bt709:range=tv:format=yuv420p10")
    sp.run([*FF, "-framerate", str(rate), *FF_PNG, "-i", pattern, "-vf", transfer,
            "-c:v", "hevc_videotoolbox", "-allow_sw", "0", "-profile:v", "main10",
            "-pix_fmt", "p010le", "-b:v", "100M", "-tag:v", "hvc1", "-color_range", "tv",
            "-colorspace", "bt709", "-color_trc", "bt709", "-color_primaries", "bt709",
            "-bsf:v", "hevc_metadata=colour_primaries=1:transfer_characteristics=1:matrix_coefficients=1",
            "-movflags", "+faststart", out], check=True)


def crop_strip(frames, rect, path):
    crops = []
    for frame in frames:
        # Common depth prevents dark panels when one input is RGB8 and the other RGB16.
        img = cv2.imread(str(frame), cv2.IMREAD_UNCHANGED)
        h, w = img.shape[:2]
        cw, ch = min(w, 384), min(h, 256)
        x, y, cw, ch = rect or ((w-cw)//2, (h-ch)//2, cw, ch)
        if min(x, y) < 0 or min(cw, ch) < 1 or x+cw > w or y+ch > h:
            raise ValueError("crop lies outside the image")
        crops.append(np.rint(img[y:y+ch, x:x+cw].astype(np.float32)
                             * (65535 / np.iinfo(img.dtype).max)).astype(np.uint16))
    if not cv2.imwrite(str(path), np.concatenate(crops, axis=1)):
        raise OSError(f"could not export {path}")


def evaluate(ref, dist, mode, out, fps=None, alternating=False, preview=True, crop=None):
    if (mode == "no-ref") != (ref is None):
        raise ValueError("spatial/vfi-loo/xdr-pq require --ref; no-ref takes only --dist")
    if alternating and mode != "no-ref":
        raise ValueError("--alternating requires --mode no-ref")
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError(f"{out}: choose an empty report directory")
    with (TemporaryDirectory(prefix="vaelis-eval-") as scratch,
          TemporaryDirectory(prefix=".vaelis-report-", dir=out.parent) as staging):
        stage = Path(staging)
        work = Path(scratch)
        dm = producer_manifest(dist)
        rm = producer_manifest(ref) if ref else None
        if mode == "xdr-pq":
            if crop or alternating:
                raise ValueError("xdr-pq uses full, aligned frames")
            from xdr_eval import score_xdr
            result = score_xdr(ref, dist, rm, dm, work, load_sequence)
            (stage/"scorecard.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
            stage.rename(out)
            print(json.dumps(result["summary"], indent=2))
            return result
        if dm and dm["mode"] == "xdr-pq":
            raise ValueError("PQ exports require --mode xdr-pq")
        if dm:
            if (mode != "no-ref" and dm["mode"] != mode) or (alternating and dm["mode"] != "alternating"):
                raise ValueError("distorted producer mode conflicts with requested comparison")
            alternating = dm["mode"] == "alternating"
        if rm and rm["mode"] != "spatial":
            raise ValueError("reference must contain the full original timeline")
        if dm and rm and any(dm[k] != rm[k] for k in ("sourceID", "sourceFrames")):
            raise ValueError("producer manifests do not refer to the same capture")
        ds, shape, drate = load_sequence(dist, work/"dist-png", fps, dm)
        rs, rrate = [], None
        source_indices = list(range(len(ds)))
        if alternating:
            source_indices = [i / 2 for i in source_indices]
        elif mode == "no-ref" and dm and dm["mode"] == "vfi-loo":
            source_indices = [2*i+1 for i in source_indices]
        if ref is not None:
            rs, ref_shape, rrate = load_sequence(ref, work/"ref-png", fps, rm)
            if ref_shape[:2] != shape[:2]:
                raise ValueError("dimensions differ: supply a registered baseline on the same pixel grid")
            if mode == "vfi-loo":
                source_indices = list(range(1, len(rs)-1, 2))
                rs = [rs[i] for i in source_indices]
                rrate = rrate / 2 if rrate else None
                # --fps describes the source, not the odd-only PNG sequence.
                if dist.is_dir() and not dm and drate:
                    drate /= 2
            if len(rs) != len(ds):
                raise ValueError(f"{len(rs)} references vs {len(ds)} outputs; refusing truncation")
            if drate and rrate and abs(float(drate / rrate) - 1) > .0001:
                raise ValueError("reference/distorted frame rates differ")
        rate = drate or rrate or Fraction(30 if mode == "vfi-loo" else 60)
        if alternating and (len(ds) < 3 or len(ds) % 2 == 0):
            raise ValueError("alternating sequence must start/end on originals with a midpoint in every gap")
        dp = link_sequence(ds, work/"d")
        rp = link_sequence(rs, work/"r") if rs else dp
        dimension_sum = shape[0] + shape[1]
        window = 65 if dimension_sum <= 6000 else 63 * 6000 // dimension_sum
        print(f"Measuring {len(ds)} frames at {shape[0]}×{shape[1]}, CAMBI window setting {window}", flush=True)
        version, vframes = vmaf_rows(rp, dp, shape, bool(rs), work, window)
        if len(vframes) != len(ds):
            raise ValueError("unexpected VMAF frame count")
        rows = []
        prior = None
        for i, frame in enumerate(ds):
            d = metrics.read(frame)
            y = metrics.luma(d)
            hf = metrics.gradient_energy(y)
            ext = vframes[i]
            cambi_key = "cambi" if window == 65 else f"cambi_ws_{window}"
            needed = {cambi_key}
            if rs:
                needed.update(("vmaf4k", "vmaf_neg", "ciede2000"))
            if missing := needed.difference(ext):
                raise RuntimeError(f"vmaf omitted {sorted(missing)} at frame {i}")
            row = dict(frame=i, source_index=source_indices[i], cambi=ext[cambi_key], hf_energy=hf,
                       overshoot=metrics.ringing(y), chroma_alignment=metrics.edge_alignment(d, y))
            if alternating and i % 2:
                row["mid_flicker"] = metrics.ratio(abs(hf - prior), prior)
            prior = hf
            if rs:
                r = metrics.read(rs[i])
                ciede_score = ext["ciede2000"]
                # XML preserves +inf (zero error), unlike native JSON which also maps NaN to null.
                row.update(vmaf4k=ext["vmaf4k"], vmaf_neg=ext["vmaf_neg"],
                           enhancement_gap=ext["vmaf4k"]-ext["vmaf_neg"],
                           ciede_score_db=None if ciede_score == float("inf") else ciede_score,
                           ciede_weighted_error=10**((45-ciede_score)/20),
                           delta_e00=metrics.delta_e(r, d),
                           hf_ratio=metrics.ratio(hf, metrics.gradient_energy(metrics.luma(r))),
                           ssimulacra2=float(sp.check_output(["ssimulacra2", rs[i], frame], text=True)))
            rows.append(row)
        mid = len(ds)//2
        crop_strip(([rs[mid]] if rs else []) + [ds[mid]], crop, stage/"crop.png")
        if preview:
            export_preview(dp, rate, stage/"preview.mov")
        summary = metrics.summarize(rows)
        index_name, index = metrics.quality_index(mode, summary)
        report = dict(schema=1, mode=mode, alternating=alternating, ref=str(ref) if ref else None,
                      dist=str(dist), width=shape[0], height=shape[1], png_bits=shape[2], fps=str(rate),
                      dist_manifest=dm, ref_manifest=rm, vmaf_version=version, cambi_window_setting=window,
                      models=(["vmaf_4k_v0.6.1", "vmaf_4k_v0.6.1neg"] if rs else []),
                      frames=rows, summary=summary,
                      crop_frame=mid, crop_xywh=crop, preview_bytes=(
                          (stage/"preview.mov").stat().st_size if preview else None))
        report[index_name] = index
        (stage/"scorecard.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
        stage.rename(out)
        label = f"{index_name} (no-reference intrinsic)" if mode == "no-ref" else index_name
        total = "N/A" if index["score"] is None else f"{index['score']:.2f}/100"
        print(f"\n{label}: {total} [{index['band']}]")
        for axis, component in index["breakdown"].items():
            points = component["points"]
            contribution = "N/A" if points is None else f"{points:.2f} pts"
            print(f"  {axis:12} {component['weight']:4.0%}  {contribution}")
        print()
        for name, item in summary.items():
            mean = item["mean"]
            print(f"{name:22} {mean if mean is None else round(mean, 5)!s:>10}  {item['band']}")
        return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dist", type=Path)
    p.add_argument("--ref", type=Path)
    p.add_argument("--out", type=Path, required=True, help="new or empty report directory")
    p.add_argument("--mode", choices=("spatial", "vfi-loo", "no-ref", "xdr-pq"), default="spatial")
    p.add_argument("--alternating", action="store_true", help="no-ref original/midpoint sequence")
    p.add_argument("--fps", type=Fraction, help="PNG sequence fps (original capture fps for vfi-loo)")
    p.add_argument("--crop", type=int, nargs=4, metavar=("X", "Y", "W", "H"))
    p.add_argument("--no-preview", action="store_true", help="skip HEVC export; still write 1:1 PNG")
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args()
    if args.self_test:
        from self_test import run
        run(args.out, evaluate)
        return
    if args.dist is None or (args.fps is not None and args.fps <= 0):
        p.error("--dist and a positive frame rate are required (if --fps is supplied)")
    evaluate(args.ref, args.dist, args.mode, args.out, args.fps,
             args.alternating, not args.no_preview, args.crop)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, sp.CalledProcessError) as exc:
        sys.exit(str(exc))
