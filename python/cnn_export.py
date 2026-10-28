#!/usr/bin/env python3
"""Write CNN memory files for the integer model and for RTL unit tests."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from cnn_model import _conv_int, forward_int, requantize_fast  # noqa: E402
from export import write_hex  # noqa: E402


def _layer(blob, name: str) -> dict:
    return {
        "weight": blob[f"{name}_weight"],
        "bias": blob[f"{name}_bias"],
        "multiplier": blob[f"{name}_multiplier"],
        "shift": blob[f"{name}_shift"],
    }


def load_model(path: Path) -> dict:
    blob = np.load(path)
    return {
        "conv1": _layer(blob, "conv1"),
        "conv2": _layer(blob, "conv2"),
        "fc1": _layer(blob, "fc1"),
        "fc2": _layer(blob, "fc2"),
        "sample_images": blob["sample_images"],
        "sample_labels": blob["sample_labels"],
    }


def _write_layer(directory: Path, name: str, layer: dict):
    write_hex(directory / f"{name}_w.mem", layer["weight"], 8)
    write_hex(directory / f"{name}_b.mem", layer["bias"], 32)
    write_hex(directory / f"{name}_m.mem", layer["multiplier"], 32)
    write_hex(directory / f"{name}_s.mem", layer["shift"], 8)


def export_model(model_path: Path, output: Path, image: np.ndarray | None, label: int | None):
    model = load_model(model_path)
    if image is None:
        image = model["sample_images"][0]
        label = int(model["sample_labels"][0])
    image = np.asarray(image, dtype=np.uint8).reshape(28, 28)
    result = forward_int(
        {key: model[key] for key in ("conv1", "conv2", "fc1", "fc2")}, image[None, :, :]
    )
    output.mkdir(parents=True, exist_ok=True)
    for name in ("conv1", "conv2", "fc1", "fc2"):
        _write_layer(output, name, model[name])
    write_hex(output / "image.mem", result["image"][0], 8)
    write_hex(output / "expected_fc1.mem", result["fc1"][0], 8)
    write_hex(output / "expected_logits.mem", result["logits"][0], 8)
    prediction = int(np.argmax(result["logits"][0]))
    (output / "expected_class.txt").write_text(f"{prediction}\n")
    summary = {
        "label": label,
        "prediction": prediction,
        "logits": [int(value) for value in result["fc1"].reshape(-1)[:0]],
        "final_logits": [int(value) for value in result["logits"][0]],
        "penultimate": [int(value) for value in result["fc1"][0]],
    }
    (output / "reference.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(
        f"exported CNN image label={label} integer prediction={prediction} to {output}"
    )
    return summary


def export_units(output: Path):
    output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(11)
    image = rng.integers(-20, 21, size=(1, 1, 5, 5), dtype=np.int8)
    layer = {
        "weight": rng.integers(-5, 6, size=(2, 1, 3, 3), dtype=np.int8),
        "bias": rng.integers(-20, 21, size=2, dtype=np.int32),
        "multiplier": np.array([1, 3], dtype=np.int32),
        "shift": np.array([0, 2], dtype=np.int32),
    }
    expected = _conv_int(image, layer, use_relu=True)
    write_hex(output / "cnn_conv_x.mem", image, 8)
    write_hex(output / "cnn_conv_w.mem", layer["weight"], 8)
    write_hex(output / "cnn_conv_b.mem", layer["bias"], 32)
    write_hex(output / "cnn_conv_m.mem", layer["multiplier"], 32)
    write_hex(output / "cnn_conv_s.mem", layer["shift"], 8)
    write_hex(output / "cnn_conv_expected.mem", expected, 8)

    vector = rng.integers(-12, 13, size=6, dtype=np.int8)
    weight = rng.integers(-4, 5, size=(3, 6), dtype=np.int8)
    bias = rng.integers(-15, 16, size=3, dtype=np.int32)
    multiplier = np.array([1, 2, 5], dtype=np.int32)
    shift = np.array([0, 1, 3], dtype=np.int32)
    acc = vector.astype(np.int64) @ weight.astype(np.int64).T + bias.astype(np.int64)
    logits = np.stack(
        [
            requantize_fast(np.array([acc[index]]), int(multiplier[index]), int(shift[index]))[0]
            for index in range(3)
        ]
    )
    logits = np.maximum(logits, 0).astype(np.int8)
    write_hex(output / "cnn_fc_x.mem", vector, 8)
    write_hex(output / "cnn_fc_w.mem", weight, 8)
    write_hex(output / "cnn_fc_b.mem", bias, 32)
    write_hex(output / "cnn_fc_m.mem", multiplier, 32)
    write_hex(output / "cnn_fc_s.mem", shift, 8)
    write_hex(output / "cnn_fc_expected.mem", logits, 8)
    print(f"wrote CNN unit vectors to {output}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=Path("models/cnn/quantized.npz"))
    parser.add_argument("--output", type=Path, default=Path("build/cnn"))
    parser.add_argument("--units", type=Path)
    parser.add_argument("--image", type=Path, help="optional 28x28 uint8 .npy image")
    parser.add_argument("--sample", type=int, help="packaged sample index instead of image 0")
    parser.add_argument("--label", type=int)
    args = parser.parse_args()
    if args.units:
        export_units(args.units)
    if args.model.exists() and (args.image or not args.units or args.output):
        image = np.load(args.image) if args.image else None
        label = args.label
        if args.sample is not None:
            packaged = load_model(args.model)
            image = packaged["sample_images"][args.sample]
            label = int(packaged["sample_labels"][args.sample])
        if args.model.exists() and (image is not None or not args.units):
            export_model(args.model, args.output, image, label)


if __name__ == "__main__":
    main()
