"""Offline XDR scorecard: full-resolution PQ10 CAMBI and reference-masked CIEDE2000."""
from contextlib import nullcontext
import subprocess as sp
from xml.etree import ElementTree

import numpy as np

import metrics

PHYSICAL = {"p90_nits": "p90Nits", "p99_nits": "p99Nits", "max_nits": "maxNits",
            "pct_above_800_nits": "pctAbove800Nits", "pct_headroom_clamped": "pctHeadroomClamped"}


def score_xdr(ref, dist, rm, dm, work, load_sequence):
    if not all(m and m["mode"] == "xdr-pq" for m in (rm, dm)):
        raise ValueError("xdr-pq requires two xdr-pq producer exports")
    if any(rm[k] != dm[k] for k in ("sourceID", "sourceFrames", "sourceFPS")):
        raise ValueError("PQ sequences must use the same capture and timeline")
    for m in (rm, dm):
        if (m.get("xdr", {}).get("encoding") != "DisplayP3-D65-ST2084-code10<<6"
                or len(m.get("linearStats", [])) != m["sourceFrames"]):
            raise ValueError("missing or incompatible PQ encoding / FP16 statistics")
    if any(rm["xdr"][k] != dm["xdr"][k] for k in ("sdrNits", "headroom", "peakNits", "knee")):
        raise ValueError("reference and candidate must use the same luminance calibration")
    if rm["xdr"]["boost"] != 1 or rm["xdr"]["vibrancePercent"] != 0:
        raise ValueError("PQ reference requires 1x boost and 0% vibrance")
    rs, shape, _ = load_sequence(ref, work/"ref", None, rm)
    ds, other, _ = load_sequence(dist, work/"dist", None, dm)
    if shape != other:
        raise ValueError("PQ pixel grids differ")

    version = sp.check_output(["vmaf", "--version"], text=True, stderr=sp.STDOUT).strip()
    if version != "3.2.0":
        raise ValueError(f"expected libvmaf 3.2.0, got {version}")
    same = ref.resolve() == dist.resolve()
    reference = work / "reference.yuv"
    candidate = reference if same else work / "candidate.yuv"
    rows = []
    with reference.open("wb") as rf:
        with (nullcontext(None) if same else candidate.open("wb")) as df:
            for i, (rp, dp) in enumerate(zip(rs, ds, strict=True)):
                r = metrics.pq_codes(rp)
                d = r if same else metrics.pq_codes(dp)
                metrics.write_pq444(r, rf)
                if df:
                    metrics.write_pq444(d, df)
                stats = metrics.pq_color_shift(r, d, rm["xdr"]["sdrNits"])
                row = {k: dm["linearStats"][i][field] for k, field in PHYSICAL.items()}
                row["frame"] = i
                for key, (total, count) in stats.items():
                    row[key] = total / count if count else None
                    row[key+"_pixels"] = count
                rows.append(row)

    xml = work / "cambi.xml"
    window = 47 if shape[:2] == (5120, 2880) else 65
    sp.run(["vmaf", "-q", "-n", "-r", reference, "-d", candidate, "-w", str(shape[0]), "-h", str(shape[1]),
            "--pixel_format", "444", "--bitdepth", "10", "--feature",
            f"cambi=window_size={window}:eotf=pq:full_ref=true", "--threads", "4", "--xml", "-o", xml], check=True)
    frames = ElementTree.parse(xml).findall("./frames/frame")
    for i, (row, frame) in enumerate(zip(rows, frames, strict=True)):
        at = frame.attrib
        if int(at["frameNum"]) != i:
            raise ValueError("unexpected CAMBI frame order")
        # Only the distorted score has parameter suffixes in libvmaf 3.2 XML.
        key = "cambi_eotf_pq" + (f"_ws_{window}" if window != 65 else "")
        row["pq_cambi"] = float(at[key])
        row["pq_cambi_delta"] = row["pq_cambi"] - float(at["cambi_source"])
    summary = {k: float(np.mean([r[k] for r in rows])) for k in (*PHYSICAL, "pq_cambi", "pq_cambi_delta")}
    summary["max_nits"] = max(r["max_nits"] for r in rows)
    for k in stats:
        count = sum(r[k+"_pixels"] for r in rows)
        summary[k] = sum((r[k] or 0) * r[k+"_pixels"] for r in rows) / count if count else None
        summary[k+"_pixels"] = count
    warnings = []
    if dm["xdr"]["sdrNits"] == 400 and summary["p90_nits"] > 650:
        warnings.append("p90 exceeds 650 nits at 400 nit SDR white")
    return dict(mode="xdr-pq", schema=1, vmaf_version=version, cambi_window_setting=window,
                width=shape[0], height=shape[1], ref_manifest=rm, dist_manifest=dm,
                summary=summary, frames=rows, warnings=warnings)
