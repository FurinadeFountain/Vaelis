"""Export a fixed-resolution RIFE v4.26 flow/mask ML Program (no output-image synthesis)."""
from pathlib import Path
from tempfile import TemporaryDirectory

import coremltools as ct
import numpy as np
import torch
from coremltools.converters.mil.mil.scope import ScopeSource

from publish_package import publish
from flow_head import RESOLUTIONS, RIFEFlowHead, arguments, load_network, package_path


def use_half_precision(op):
    scopes = op.scopes.get(ScopeSource.TORCHSCRIPT_MODULE_TYPE, [])
    names = op.scopes.get(ScopeSource.TORCHSCRIPT_MODULE_NAME, [])
    # Preserve residual summation in these two refinement stages. This
    # materially improves checkerboard agreement on the CPU_AND_NE plan.
    sensitive_sum = op.op_type == "add" and ("block2" in names or "block3" in names) and "ResConv" in scopes
    # FP16 absolute grids round away subpixel flow even when weights are unchanged.
    return not sensitive_sum and "GridWarp" not in scopes


@torch.inference_mode()
def main():
    args = arguments(__doc__).parse_args()
    _, h, w = RESOLUTIONS[args.scale]
    shape = (1, 3, h, w)
    head = RIFEFlowHead(load_network(), h, w).eval()
    model = convert(head, shape)
    path = package_path(args.scale)
    save(model, path, args.version, h, w)


def convert(head, shape, passes=None):
    example = torch.zeros(shape)
    traced = torch.jit.trace(head, (example, example.clone()), check_trace=False)
    if passes is None:
        passes = ct.PassPipeline()
        passes.set_options("common::add_fp16_cast", {"op_selector": use_half_precision})
    model = ct.convert(
        traced,
        inputs=[ct.TensorType(name=name, shape=shape, dtype=np.float16) for name in ("img0", "img1")],
        outputs=[ct.TensorType(name=name, dtype=np.float16) for name in ("flow", "mask")],
        convert_to="mlprogram",
        minimum_deployment_target=ct.target.macOS15,  # macOS26 slice_by_index is rejected by Metal 27B47.
        compute_precision=ct.precision.FLOAT16,
        pass_pipeline=passes,
        skip_model_load=True,
    )
    return model


def save(model, path, version, h, w):
    model.short_description = f"RIFE {version}, midpoint flow + sigmoid mask; {w}x{h}."
    model.input_description["img0"] = "Earlier RGB frame in [0,1], FP16 NCHW"
    model.input_description["img1"] = "Later RGB frame in [0,1], FP16 NCHW"
    model.output_description["flow"] = "Backward sample offsets (dx0,dy0,dx1,dy1) in padded-grid pixels"
    model.output_description["mask"] = "Weight for sampled img0; weight for sampled img1 is 1-mask"
    with TemporaryDirectory(dir=path.parent) as temporary:
        staged = Path(temporary) / path.name
        model.save(str(staged))
        publish(staged, path)
    print(path)


if __name__ == "__main__":
    main()
