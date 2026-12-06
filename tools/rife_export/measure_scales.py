"""Benchmark the three 4K compact_batch profiles with the native verification harness."""
import argparse
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
import torch

from measure_variants import measure, reference
from validate_export import fixture
from variants import Candidate, HERE, HIGH_RES, SIZES, artifact


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    profiles = {"4k": SIZES["4k"], **HIGH_RES}
    rows = []
    with TemporaryDirectory() as tmp:
        directory = Path(tmp)
        binary = directory / "native-verify"
        subprocess.run(["xcrun", "swiftc", "-O", HERE / "verify_metal.swift", "-o", binary], check=True)
        for key, (content, h, w) in profiles.items():
            frames = fixture(content, h, w)
            inputs = [torch.from_numpy(x).float() for x in frames]
            for tensor, frame in zip(("img0", "img1"), frames):
                frame.tofile(directory / f"{tensor}.f16")
            ref = reference("v426", inputs, h, w)
            wrapper = Candidate("v426", "compact_batch", h, w).eval()(*inputs)
            wrapper_mae = [float((x - y).abs().mean()) for x, y in zip(wrapper, ref[:2])]
            package = artifact("v426", key, "compact_batch", "mlpackage")
            row = measure(binary, package, directory, inputs, content, ref, ref)
            row.update(fp32_wrapper_mae=wrapper_mae, content_height=content, width=w, height=h,
                       bytes=sum(p.stat().st_size for p in package.rglob("*") if p.is_file()))
            timing = row["timings"]["wall_ms"]
            timing["p99"] = float(np.percentile(timing["samples"], 99))
            rows.append(row)
            args.output.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
            print(key, timing["p50"], timing["p95"], row["vs_own_fp32"], flush=True)
            if not row["parity_pass"] or not all(x < 1e-4 for x in wrapper_mae):
                raise ValueError(f"{key}: export/reference mismatch")


if __name__ == "__main__":
    main()
