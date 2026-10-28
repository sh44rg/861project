#!/usr/bin/env python3
"""Write AlexNet memory files and a padded strided-conv unit vector."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from alexnet_model import conv_int, forward_int, resize_mnist  # noqa: E402
from export import write_hex  # noqa: E402


LAYERS = ("conv1", "conv2", "conv3", "conv4", "conv5", "fc1", "fc2", "fc3")


def _layer(blob, name: str) -> dict:
    return {
        "weight": blob[f"{name}_weight"],
        "bias": blob[f"{name}_bias"],
        "multiplier": blob[f"{name}_multiplier"],
        "shift": blob[f"{name}_shift"],
    }


def load_model(path: Path) -> dict:
    blob = np.load(path)
    model = {name: _layer(blob, name) for name in LAYERS}
    model["sample_images"] = blob["sample_images"]
    model["sample_labels"] = blob["sample_labels"]
    return model


def _write_layer(directory: Path, name: str, layer: dict):
    write_hex(directory / f"{name}_w.mem", layer["weight"], 8)
    write_hex(directory / f"{name}_b.mem", layer["bias"], 32)
    write_hex(directory / f"{name}_m.mem", layer["multiplier"], 32)
    write_hex(directory / f"{name}_s.mem", layer["shift"], 8)


def export_model(model_path: Path, output: Path, image: np.ndarray | None, label: int | None):
    model = load_model(model_path)
    layers = {name: model[name] for name in LAYERS}
    if image is None:
        image = model["sample_images"][0]
        label = int(model["sample_labels"][0])
    image = np.asarray(image)
    if image.ndim == 2:
        image = resize_mnist(image)[0]
    result = forward_int(layers, image)
    output.mkdir(parents=True, exist_ok=True)
    for name in LAYERS:
        _write_layer(output, name, model[name])
    write_hex(output / "image.mem", result["image"][0], 8)
    write_hex(output / "expected_fc2.mem", result["fc2"][0], 8)
    write_hex(output / "expected_logits.mem", result["logits"][0], 8)
    prediction = int(np.argmax(result["logits"][0]))
    (output / "expected_class.txt").write_text(f"{prediction}\n")
    summary = {
        "label": None if label is None else int(label),
        "prediction": prediction,
        "penultimate": [int(value) for value in result["fc2"][0]],
        "final_logits": [int(value) for value in result["logits"][0]],
    }
    (output / "reference.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(
        f"exported AlexNet image label={label} integer prediction={prediction} to {output}"
    )
    return summary


def export_stride_unit(output: Path):
    """11x11 stride-4 pad-2 convolution, the conv1 schedule on a 15x15 map."""

    output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(23)
    image = rng.integers(-30, 31, size=(1, 3, 15, 15), dtype=np.int8)
    layer = {
        "weight": rng.integers(-8, 9, size=(2, 3, 11, 11), dtype=np.int8),
        "bias": rng.integers(-40, 41, size=2, dtype=np.int32),
        "multiplier": np.array([1, 3], dtype=np.int32),
        "shift": np.array([8, 10], dtype=np.int32),
    }
    expected = conv_int(image, layer, kernel=11, stride=4, pad=2, relu=True)
    write_hex(output / "alex_conv_x.mem", image, 8)
    write_hex(output / "alex_conv_w.mem", layer["weight"], 8)
    write_hex(output / "alex_conv_b.mem", layer["bias"], 32)
    write_hex(output / "alex_conv_m.mem", layer["multiplier"], 32)
    write_hex(output / "alex_conv_s.mem", layer["shift"], 8)
    write_hex(output / "alex_conv_expected.mem", expected, 8)
    print(f"wrote strided conv vectors to {output}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=Path("models/alexnet/quantized.npz"))
    parser.add_argument("--output", type=Path, default=Path("build/alexnet"))
    parser.add_argument("--units", type=Path)
    parser.add_argument("--sample", type=int)
    parser.add_argument("--image", type=Path)
    parser.add_argument("--label", type=int)
    args = parser.parse_args()
    if args.units:
        export_stride_unit(args.units)
    if not args.model.exists():
        if args.units:
            return
        raise SystemExit(f"missing quantized model: {args.model}")
    image = np.load(args.image) if args.image else None
    label = args.label
    if args.sample is not None:
        packaged = load_model(args.model)
        image = packaged["sample_images"][args.sample]
        label = int(packaged["sample_labels"][args.sample])
    if image is not None or not args.units:
        export_model(args.model, args.output, image, label)


if __name__ == "__main__":
    main()
