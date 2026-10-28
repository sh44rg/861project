#!/usr/bin/env python3
"""Run the CNN in PyTorch and show the INT8 tensors the hardware must match."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from cnn_export import load_model  # noqa: E402
from cnn_model import forward_float, forward_int, quantize_pixels  # noqa: E402


def _requant(acc, multiplier, shift, relu: bool):
    import torch

    mult = torch.as_tensor(multiplier, dtype=torch.int64).view(1, -1, *([1] * (acc.ndim - 2)))
    shifts = torch.as_tensor(shift, dtype=torch.int64).view_as(mult)
    product = acc.to(torch.int64) * mult
    magnitude = product.abs()
    safe_shift = torch.clamp(shifts, min=1)
    rounding = torch.where(
        shifts > 0, torch.ones_like(shifts) << (safe_shift - 1), torch.zeros_like(shifts)
    )
    rounded = torch.where(shifts > 0, (magnitude + rounding) >> shifts, magnitude)
    signed = torch.where(product < 0, -rounded, rounded).clamp(-128, 127)
    if relu:
        signed = signed.clamp(min=0)
    return signed.to(torch.int8)


def torch_integer_forward(model: dict, pixels: np.ndarray) -> dict[str, np.ndarray]:
    import torch
    import torch.nn.functional as F

    images = torch.from_numpy(quantize_pixels(pixels).astype(np.int32))
    if images.ndim == 3:
        images = images[:, None, :, :]

    def conv(values, layer):
        weight = torch.from_numpy(np.ascontiguousarray(layer["weight"]).astype(np.int32))
        acc = F.conv2d(values, weight).to(torch.int64)
        acc = acc + torch.as_tensor(layer["bias"], dtype=torch.int64).view(1, -1, 1, 1)
        result = _requant(acc, layer["multiplier"], layer["shift"], relu=True)
        return F.max_pool2d(result.to(torch.int32), kernel_size=2, stride=2).to(torch.int32)

    flat = conv(conv(images, model["conv1"]), model["conv2"]).reshape(images.shape[0], -1)
    hidden_acc = flat.to(torch.int64) @ torch.from_numpy(
        np.ascontiguousarray(model["fc1"]["weight"]).astype(np.int64)
    ).T
    hidden_acc = hidden_acc + torch.as_tensor(model["fc1"]["bias"], dtype=torch.int64)
    hidden = _requant(hidden_acc, model["fc1"]["multiplier"], model["fc1"]["shift"], relu=True)
    logits_acc = hidden.to(torch.int64) @ torch.from_numpy(
        np.ascontiguousarray(model["fc2"]["weight"]).astype(np.int64)
    ).T
    logits_acc = logits_acc + torch.as_tensor(model["fc2"]["bias"], dtype=torch.int64)
    logits = _requant(logits_acc, model["fc2"]["multiplier"], model["fc2"]["shift"], relu=False)
    return {
        "fc1": hidden.cpu().numpy().astype(np.int8),
        "logits": logits.cpu().numpy().astype(np.int8),
    }


def torch_float_forward(weights_path: Path, pixels: np.ndarray) -> np.ndarray:
    import torch
    import torch.nn.functional as F

    weights = np.load(weights_path)
    images = torch.from_numpy(np.asarray(pixels, dtype=np.float32) / 255.0)
    if images.ndim == 3:
        images = images[:, None, :, :]
    conv1_w = torch.from_numpy(np.ascontiguousarray(weights["w1"]))
    conv1_b = torch.from_numpy(np.ascontiguousarray(weights["b1"]))
    conv2_w = torch.from_numpy(np.ascontiguousarray(weights["w2"]))
    conv2_b = torch.from_numpy(np.ascontiguousarray(weights["b2"]))
    fc1_w = torch.from_numpy(np.ascontiguousarray(weights["w3"]))
    fc1_b = torch.from_numpy(np.ascontiguousarray(weights["b3"]))
    fc2_w = torch.from_numpy(np.ascontiguousarray(weights["w4"]))
    fc2_b = torch.from_numpy(np.ascontiguousarray(weights["b4"]))
    hidden = F.relu(F.conv2d(images, conv1_w, conv1_b))
    hidden = F.max_pool2d(hidden, 2)
    hidden = F.relu(F.conv2d(hidden, conv2_w, conv2_b))
    hidden = F.max_pool2d(hidden, 2).reshape(images.shape[0], -1)
    hidden = F.relu(hidden @ fc1_w.T + fc1_b)
    return (hidden @ fc2_w.T + fc2_b).detach().cpu().numpy()


def _print_vector(title: str, values: np.ndarray):
    print(title)
    print(" ".join(f"{int(value):4d}" for value in np.asarray(values).reshape(-1)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=Path("models/cnn/quantized.npz"))
    parser.add_argument("--float-weights", type=Path, default=Path("models/cnn/float_weights.npz"))
    parser.add_argument("--sample", type=int, default=0)
    args = parser.parse_args()
    packaged = load_model(args.model)
    image = packaged["sample_images"][args.sample]
    label = int(packaged["sample_labels"][args.sample])
    reference = forward_int(
        {name: packaged[name] for name in ("conv1", "conv2", "fc1", "fc2")}, image[None, :, :]
    )
    pytorch = torch_integer_forward(
        {name: packaged[name] for name in ("conv1", "conv2", "fc1", "fc2")}, image[None, :, :]
    )
    if not np.array_equal(reference["logits"], pytorch["logits"]):
        raise SystemExit("PyTorch integer logits do not match the hardware reference")
    if not np.array_equal(reference["fc1"], pytorch["fc1"]):
        raise SystemExit("PyTorch integer penultimate layer does not match the hardware reference")
    float_logits = torch_float_forward(args.float_weights, image[None, :, :])
    numpy_float = forward_float(dict(np.load(args.float_weights)), image[None, :, :])
    if not np.allclose(float_logits, numpy_float, atol=1e-4, rtol=1e-4):
        raise SystemExit("PyTorch float logits do not match the NumPy float model")
    print(f"label={label}  float class={int(np.argmax(float_logits))}  INT8 class={int(np.argmax(pytorch['logits']))}")
    _print_vector("penultimate INT8 layer (64 values, hardware debug stream)", pytorch["fc1"][0])
    _print_vector("final INT8 logits (hardware out stream)", pytorch["logits"][0])
    print("float logits")
    print(" ".join(f"{value:7.3f}" for value in float_logits[0]))


if __name__ == "__main__":
    main()
