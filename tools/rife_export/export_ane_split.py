"""Export the six static RIFE v4.26 convolution subgraphs for the ANE/Metal path."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import coremltools as ct
from coremltools.proto import FeatureTypes_pb2
import numpy as np
import torch
from torch import nn

from acquire import WEIGHTS
from compact_head import trim_final_features
from flow_head import PYRAMID, load_network
from publish_package import publish
from variants import fold_residuals, mixed_precisions


# scale argument: (bundle tag, exact content width, exact content height)
PROFILES = {"0.33": ("033", 1280, 720), "0.375": ("0375", 1440, 810), "0.5": ("05", 1920, 1080)}
MODEL_VERSION = "rife_v426"


def tensor(name, channels, height, width):
    return {"name": name, "dtype": "float16", "shape": [1, channels, height, width]}


def manifest_for(scale):
    tag, width, height = PROFILES[scale]
    alignment = 4 * PYRAMID[0]  # Both stride-two convolutions must round-trip.
    w, h = (n + (-n % alignment) for n in (width, height))
    graphs = {}

    def graph(name, input_tensor, output_tensor):
        graphs[name] = {"package": name + ".mlpackage", "input": input_tensor, "output": output_tensor}

    graph("encode_single", tensor("img", 3, h, w), tensor("features", 4, h, w))
    for i, factor in enumerate(PYRAMID):
        rows, cols = h // factor, w // factor
        graph(f"block{i}", tensor("x", 15 if i == 0 else 28, rows, cols),
              tensor("raw", 5 if i == len(PYRAMID) - 1 else 13, rows, cols))
    return {"schemaVersion": 1, "modelVersion": MODEL_VERSION, "scaleTag": tag,
            "nativeWidth": 3840, "nativeHeight": 2160, "contentWidth": width, "contentHeight": height,
            "paddedWidth": w, "paddedHeight": h, "pyramid": list(PYRAMID), "subgraphs": graphs}


def bundle_path(manifest):
    return WEIGHTS / f"{MODEL_VERSION}_scale{manifest['scaleTag']}_ane_split"


def validate_graph(path, graph):
    model = ct.models.MLModel(str(path), skip_model_load=True)
    description = model.get_spec().description
    for direction in ("input", "output"):
        expected = graph[direction]
        features = getattr(description, direction)
        if len(features) != 1:
            raise ValueError(f"{path.name}: expected one {direction}, got {len(features)}")
        feature = features[0]
        array = feature.type.multiArrayType
        if (feature.name != expected["name"] or list(array.shape) != expected["shape"]
                or array.dataType != FeatureTypes_pb2.ArrayFeatureType.FLOAT16):
            raise ValueError(f"{path.name}: expected {direction} {expected}, got {feature}")


def export_graph(module, graph, directory):
    src, dst = graph["input"], graph["output"]
    traced = torch.jit.trace(module.eval(), torch.zeros(src["shape"]), check_trace=False)
    model = ct.convert(
        traced, convert_to="mlprogram", minimum_deployment_target=ct.target.macOS15,
        inputs=[ct.TensorType(name=src["name"], shape=src["shape"], dtype=np.float16)],
        outputs=[ct.TensorType(name=dst["name"], dtype=np.float16)],
        compute_precision=ct.precision.FLOAT16, pass_pipeline=mixed_precisions(), skip_model_load=True,
    )
    path = directory / graph["package"]
    model.save(str(path))
    validate_graph(path, graph)


def export_bundle(modules, scale):
    manifest = manifest_for(scale)
    destination = bundle_path(manifest)
    with TemporaryDirectory(prefix=f".{destination.name}-", dir=destination.parent) as temp:
        staged = Path(temp) / destination.name
        staged.mkdir()
        for name, graph in manifest["subgraphs"].items():
            export_graph(modules[name], graph, staged)
        (staged / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        publish(staged, destination)
    print(f"Published {destination}", flush=True)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scale", choices=[*PROFILES, "all"], required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    net = fold_residuals(load_network())
    trim_final_features(net.block4)
    modules = {"encode_single": net.encode}
    for i in range(len(PYRAMID)):
        block = getattr(net, f"block{i}")
        modules[f"block{i}"] = nn.Sequential(block.conv0, block.convblock, block.lastconv)
    for scale in PROFILES if args.scale == "all" else [args.scale]:
        export_bundle(modules, scale)


if __name__ == "__main__":
    main()
