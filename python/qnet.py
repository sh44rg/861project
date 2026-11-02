"""INT8 quantisation and the bit-exact PyTorch integer model (the golden reference).

Arithmetic contract, identical in this file and in rtl/mac_engine.sv:

    acc  = sum(int8 activation * int8 weight) + int32 bias      (fits in int32)
    y    = clamp(sign(acc*M) * ((|acc*M| + 2^(S-1)) >> S), -128, 127)
    y    = max(y, 0) for ReLU layers, then the optional integer max-pool

Weights use one symmetric scale per output channel; activations use one static
scale per tensor chosen on training images.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import datasets
import nets
from fixed import choose_multiplier

ROOT = Path(__file__).resolve().parents[1]
PERCENTILES = (99.9, 99.99, 99.999, 100.0)


def model_dir(name: str) -> Path:
    return ROOT / "models" / name


def _round_half_away(values: np.ndarray) -> np.ndarray:
    return np.floor(np.abs(values) + 0.5) * np.sign(values)


def calibrate(folded, spec, images: np.ndarray, percentile: float) -> list[float]:
    """Static output scale of every layer from float activations on training images."""

    import torch

    peaks = [[] for _ in spec["layers"]]
    for start in range(0, len(images), 500):
        batch = datasets.normalise(spec["dataset"], images[start:start + 500])
        _, outputs = nets.float_forward(folded, spec, batch, collect=True)
        for index, (layer, value) in enumerate(zip(spec["layers"], outputs)):
            value = torch.relu(value) if layer["relu"] else value.abs()
            peaks[index].append(value.flatten().numpy())
    scales = []
    for values in peaks:
        merged = np.concatenate(values)
        peak = float(np.percentile(merged[merged > 0] if np.any(merged > 0) else merged, percentile))
        scales.append(max(peak, 1e-8) / 127.0)
    return scales


def quantise(folded, spec, out_scales: list[float]) -> list[dict]:
    layers = []
    in_scale = datasets.input_scale(spec["dataset"])
    for params, out_scale in zip(folded, out_scales):
        weight = params["weight"].reshape(params["weight"].shape[0], -1)
        peak = np.max(np.abs(weight), axis=1)
        w_scale = np.where(peak == 0, 1.0, peak / 127.0)
        q_weight = np.clip(_round_half_away(weight / w_scale[:, None]), -127, 127).astype(np.int8)
        q_bias = _round_half_away(params["bias"] / (in_scale * w_scale))
        if np.any(np.abs(q_bias) >= 2**30):
            raise ValueError("bias does not fit the int32 accumulator")
        multiplier, shift = choose_multiplier(in_scale * w_scale / out_scale)
        if np.any(shift < 1):
            raise ValueError("requantisation shift must be at least 1")
        layers.append({
            "weight": q_weight.reshape(params["weight"].shape),
            "bias": q_bias.astype(np.int32),
            "multiplier": multiplier.astype(np.int32),
            "shift": shift.astype(np.int32),
        })
        in_scale = out_scale
    check_accumulator_bound(layers)
    return layers


def check_accumulator_bound(layers: list[dict]):
    """Prove that no accumulator can leave int32 for any INT8 input."""

    for index, layer in enumerate(layers):
        weight = layer["weight"].reshape(layer["weight"].shape[0], -1).astype(np.int64)
        worst = np.abs(weight).sum(axis=1) * 128 + np.abs(layer["bias"].astype(np.int64))
        if np.any(worst >= 2**31):
            raise ValueError(f"layer {index} may overflow the 32-bit accumulator")


def requant(acc, multiplier, shift, relu: bool):
    """Integer requantisation on int64 torch tensors, channel axis 1."""

    import torch

    view = (1, -1) + (1,) * (acc.dim() - 2)
    mult = torch.as_tensor(multiplier, dtype=torch.int64).view(view)
    shifts = torch.as_tensor(shift, dtype=torch.int64).view(view)
    product = acc * mult
    rounded = (product.abs() + (torch.ones_like(shifts) << (shifts - 1))) >> shifts
    value = torch.where(product < 0, -rounded, rounded).clamp(-128, 127)
    return value.clamp(min=0) if relu else value


def int_forward(layers: list[dict], spec: dict, x_int8: np.ndarray, collect: bool = False):
    """Bit-exact INT8 inference in PyTorch.

    Integer tensors are carried in float64 for conv/linear: every partial sum is
    an integer below 2^31, so float64 arithmetic is exact. Returns the logits, and
    with ``collect`` the INT8 output of every layer (after its pool).
    """

    import torch
    import torch.nn.functional as F

    current = torch.from_numpy(np.asarray(x_int8, dtype=np.float64))
    if current.dim() == 3:
        current = current[None]
    outputs = []
    for layer, params in zip(spec["layers"], layers):
        weight = torch.from_numpy(params["weight"].astype(np.float64))
        if layer["type"] == "conv":
            acc = F.conv2d(current, weight, None, layer["stride"], layer["pad"])
        else:
            acc = current.reshape(current.shape[0], -1) @ weight.reshape(weight.shape[0], -1).T
        view = (1, -1) + (1,) * (acc.dim() - 2)
        acc = acc.round().to(torch.int64) + torch.as_tensor(params["bias"], dtype=torch.int64).view(view)
        value = requant(acc, params["multiplier"], params["shift"], layer["relu"])
        current = value.to(torch.float64)
        if layer["type"] == "conv" and layer["pool"]:
            current = F.max_pool2d(current, *layer["pool"])
        if collect:
            outputs.append(current.to(torch.int8).numpy())
    logits = current.to(torch.int8).numpy()
    return (logits, outputs) if collect else logits


def int_predict(layers, spec, images_uint8: np.ndarray, batch: int = 500) -> np.ndarray:
    logits = []
    for start in range(0, len(images_uint8), batch):
        x = datasets.quantise_input(spec["dataset"], images_uint8[start:start + batch])
        logits.append(int_forward(layers, spec, x))
    return np.concatenate(logits).argmax(axis=1)


def save(name: str, layers: list[dict], info: dict):
    directory = model_dir(name)
    directory.mkdir(parents=True, exist_ok=True)
    arrays = {}
    for index, layer in enumerate(layers):
        for key, value in layer.items():
            arrays[f"l{index}_{key}"] = value
    np.savez_compressed(directory / "quantized.npz", **arrays)
    (directory / "metrics.json").write_text(json.dumps(info, indent=2) + "\n")


def load(name: str) -> tuple[dict, list[dict]]:
    spec = nets.SPECS[name]
    blob = np.load(model_dir(name) / "quantized.npz")
    layers = []
    for index in range(len(spec["layers"])):
        layers.append({key: blob[f"l{index}_{key}"] for key in ("weight", "bias", "multiplier", "shift")})
    return spec, layers

