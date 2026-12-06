"""Deterministic end-to-end regression chart; no gaming footage or model required."""
from fractions import Fraction
import json
import math
from pathlib import Path
import subprocess as sp
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from metrics import luma


def chart(i):
    y, x = np.indices((360, 640))
    level = np.where(y < 210, .09 + .22*x/639,
                     .34 + .28*((x+i)//40 % 2) + .032*np.sin((x+i)*1.6)*(y > 290))
    chroma = .075*((x+i)//40 % 2)*(y >= 210)
    return np.stack([level+chroma, level, level-chroma], axis=-1).astype(np.float32)


def save(path, frame):
    path.parent.mkdir(exist_ok=True)
    if not cv2.imwrite(str(path), np.rint(np.clip(frame, 0, 1)*65535).astype(np.uint16)):
        raise OSError(path)


def run(out, evaluate):
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError("self-test expects an empty output directory")
    with TemporaryDirectory(prefix="vaelis-charts-") as tmp:
        root = Path(tmp)
        for i in range(9):
            ref = chart(i)
            blur = cv2.GaussianBlur(ref, (0, 0), 1.8)
            sharp = ref + 1.1*(ref-blur)
            band = ref.copy()
            band[:210] = np.rint(band[:210]*256)/256
            yy = luma(ref)[..., None]
            shifted = yy + np.roll(ref-yy, 5, axis=1)
            variants = dict(clean=ref, muddy=blur, sharp=sharp, banded=band, bleed=shifted,
                            alternating=blur if i % 2 else ref)
            # A sharp HUD patch leaves measurable chromatic edges in an otherwise blurred frame.
            blur_hud = blur.copy()
            blur_hud[240:272, 80:176] = ref[240:272, 80:176]
            variants["blur-hud"] = blur_hud
            for name, frame in variants.items():
                save(root/name/f"{i:06d}.png", frame)
            if i % 2:
                save(root/"odd"/f"{i//2:06d}.png", blur)
                for name in ("clean", "blur-hud", "sharp"):
                    save(root/f"odd-{name}"/f"{i//2:06d}.png", variants[name])
        # Exercise the producer contract as well as bare PNG directories.
        for name, mode, target in (("source", "spatial", "clean"), ("synth", "vfi-loo", "odd")):
            bundle = root/name
            bundle.mkdir()
            (bundle/"frames").symlink_to(root/target, target_is_directory=True)
            meta = dict(schema=1, mode=mode, sourceID="regression-chart-v1",
                        sourceFPS="60/1", sourceFrames=9, strategy={"test": target})
            (bundle/"eval.json").write_text(json.dumps(meta))
        checks = {}
        def case(name, folder, mode="spatial", alternating=False, preview=False):
            ref = None if mode == "no-ref" else root/"source"
            report = evaluate(ref, root/folder, mode, out/name,
                              Fraction(120 if alternating else 60), alternating, preview)
            checks[name] = {k: v["mean"] for k, v in report["summary"].items()}
            saved = json.loads((out/name/"scorecard.json").read_text())
            key = {"spatial": "vqi_spatial", "vfi-loo": "vqi_vfi", "no-ref": "vqi_noref"}[mode]
            assert [k for k in saved if k.startswith("vqi_")] == [key]
            index = saved[key]
            components = index["breakdown"].values()
            assert math.isclose(math.fsum(c["weight"] for c in components), 1.)
            points = [c["points"] for c in components]
            assert index["score"] == (None if None in points else math.fsum(points))
            checks[name][key] = index["score"]
            return checks[name]

        clean = case("clean", "clean", preview=True)
        muddy = case("muddy", "muddy")
        sharp = case("sharp", "sharp")
        band = case("banded", "banded", "no-ref")
        bleed = case("bleed", "bleed")
        alt = case("alternating", "alternating", "no-ref", alternating=True)
        flat = case("original-control", "clean", "no-ref", alternating=True)
        loo = case("vfi-loo", "synth", "vfi-loo")
        blur_hud = case("blur-hud", "blur-hud")
        loo_clean = case("loo-clean", "odd-clean", "vfi-loo")
        loo_blur = case("loo-blur-hud", "odd-blur-hud", "vfi-loo")
        loo_sharp = case("loo-sharp", "odd-sharp", "vfi-loo")
        smooth = case("smooth-gradient", "clean", "no-ref")
        video = out/"clean"/"preview.mov"
        fields = json.loads(sp.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=profile,pix_fmt,nb_frames", "-of", "json", video]))["streams"][0]
        if fields["profile"] != "Main 10" or int(fields["nb_frames"]) != 9:
            raise ValueError(f"unexpected review encode: {fields}")
        evaluate(None, video, "no-ref", out/"video-input", preview=False)
        assertions = {
            "spatial VQI: clean beats blur and oversharpening":
                clean["vqi_spatial"] > max(blur_hud["vqi_spatial"], sharp["vqi_spatial"]),
            "VFI VQI: true odd frames beat blur and oversharpening":
                loo_clean["vqi_vfi"] > max(loo_blur["vqi_vfi"], loo_sharp["vqi_vfi"]),
            "no-ref VQI: smooth gradient beats banding": smooth["vqi_noref"] > band["vqi_noref"],
            "alternating no-ref VQI penalizes flicker": flat["vqi_noref"] > alt["vqi_noref"],
            "missing chromatic edges give no composite":
                muddy["vqi_spatial"] is None and loo["vqi_vfi"] is None,
            "clean fidelity exceeds blur": clean["vmaf_neg"] > muddy["vmaf_neg"],
            "SSIMULACRA2 distinguishes variants": clean["ssimulacra2"] > sharp["ssimulacra2"] > muddy["ssimulacra2"],
            "gradient ratio detects blur and excess sharpness": muddy["hf_ratio"] < .88 < clean["hf_ratio"] < 1.25 < sharp["hf_ratio"],
            "sharpen creates halo": sharp["overshoot"] > clean["overshoot"] + .08,
            "coarse sky gradient raises CAMBI": band["cambi"] > clean["cambi"],
            "color shift is detectable": bleed["delta_e00"] > clean["delta_e00"] and bleed["chroma_alignment"] < clean["chroma_alignment"],
            "flicker detects alternating blur": alt["mid_flicker"] > .12 > flat["mid_flicker"],
            "four odd frames scored": len(json.loads((out/"vfi-loo"/"scorecard.json").read_text())["frames"]) == 4,
            "held-out blur is detectable": loo["ciede_weighted_error"] > 0 and loo["ssimulacra2"] < clean["ssimulacra2"],
        }
        result = dict(metrics=checks, checks=assertions, encoder=fields)
        (out/"self-test.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
        if not all(assertions.values()):
            raise ValueError(str({k:v for k,v in assertions.items() if not v}))
        print("PASS:", ", ".join(assertions))
