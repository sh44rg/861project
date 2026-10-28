"""Width-scaled AlexNet with the torchvision layer schedule.

Kernels, strides, padding, ReLU, and 3x3 stride-2 pools follow single-tower
AlexNet. The input is a 64x64 RGB image, so the maps are 15, 7, and 3 instead
of the 55, 27, and 13 produced by a 224 input. Channel counts are 4, 8, 16,
16, 16 and the classifier is 64, 64, 10, so one image finishes in behavioral
simulation. Local-response normalization and dropout are absent.
"""

from __future__ import annotations

import numpy as np

from cnn_model import requantize_fast
from fixed import quantize_rows


ARCH = {
    "input": 64,
    "in_channels": 3,
    "channels": (4, 8, 16, 16, 16),
    "fc": (64, 64),
    "classes": 10,
    "conv": (
        {"k": 11, "stride": 4, "pad": 2},
        {"k": 5, "stride": 1, "pad": 2},
        {"k": 3, "stride": 1, "pad": 1},
        {"k": 3, "stride": 1, "pad": 1},
        {"k": 3, "stride": 1, "pad": 1},
    ),
    "pool_after": (0, 1, 4),
    "pool_k": 3,
    "pool_stride": 2,
    "activation_percentile": 99.9,
}


def conv_out(size: int, kernel: int, stride: int, pad: int) -> int:
    return (size + 2 * pad - kernel) // stride + 1


def pool_out(size: int, kernel: int, stride: int) -> int:
    return (size - kernel) // stride + 1


def feature_geometry(arch: dict | None = None) -> list[int]:
    """Spatial size after each conv and, when present, the following pool."""

    cfg = ARCH if arch is None else arch
    size = cfg["input"]
    sizes = []
    for index, layer in enumerate(cfg["conv"]):
        size = conv_out(size, layer["k"], layer["stride"], layer["pad"])
        sizes.append(size)
        if index in cfg["pool_after"]:
            size = pool_out(size, cfg["pool_k"], cfg["pool_stride"])
            sizes.append(size)
    return sizes


def flat_features(arch: dict | None = None) -> int:
    cfg = ARCH if arch is None else arch
    return cfg["channels"][-1] * feature_geometry(cfg)[-1] ** 2


def count_macs(arch: dict | None = None) -> int:
    cfg = ARCH if arch is None else arch
    size = cfg["input"]
    in_channels = cfg["in_channels"]
    total = 0
    for index, layer in enumerate(cfg["conv"]):
        out_channels = cfg["channels"][index]
        spatial = conv_out(size, layer["k"], layer["stride"], layer["pad"])
        total += out_channels * spatial * spatial * in_channels * layer["k"] * layer["k"]
        in_channels = out_channels
        size = spatial
        if index in cfg["pool_after"]:
            size = pool_out(size, cfg["pool_k"], cfg["pool_stride"])
    previous = in_channels * size * size
    for width in (*cfg["fc"], cfg["classes"]):
        total += previous * width
        previous = width
    return total


def resize_mnist(images: np.ndarray) -> np.ndarray:
    """Bilinear-resize grayscale MNIST to uint8 NHWC RGB at the network input."""

    import torch
    import torch.nn.functional as F

    raw = np.asarray(images, dtype=np.uint8)
    if raw.ndim == 2:
        raw = raw[None, ...]
    tensor = torch.from_numpy(np.ascontiguousarray(raw)).float().unsqueeze(1) / 255.0
    tensor = F.interpolate(tensor, size=ARCH["input"], mode="bilinear", align_corners=False)
    tensor = tensor.repeat(1, 3, 1, 1)
    rgb = torch.clamp(torch.round(tensor * 255.0), 0, 255).to(torch.uint8)
    return rgb.permute(0, 2, 3, 1).contiguous().numpy()


def max_pool(images: np.ndarray, kernel: int, stride: int) -> np.ndarray:
    count, channels, height, width = images.shape
    out_h = pool_out(height, kernel, stride)
    out_w = pool_out(width, kernel, stride)
    output = np.empty((count, channels, out_h, out_w), dtype=np.int8)
    for row in range(out_h):
        for col in range(out_w):
            window = images[
                :,
                :,
                row * stride : row * stride + kernel,
                col * stride : col * stride + kernel,
            ]
            output[:, :, row, col] = window.reshape(count, channels, -1).max(axis=2)
    return output


def _requant_channels(acc: np.ndarray, layer: dict, relu: bool) -> np.ndarray:
    spatial = acc.shape[2:]
    output = np.empty(acc.shape, dtype=np.int8)
    for channel in range(acc.shape[1]):
        values = requantize_fast(
            acc[:, channel],
            int(layer["multiplier"][channel]),
            int(layer["shift"][channel]),
        )
        output[:, channel] = values.reshape(acc.shape[0], *spatial)
    if relu:
        output = np.maximum(output, 0).astype(np.int8)
    return output


def conv_int(images: np.ndarray, layer: dict, kernel: int, stride: int, pad: int, relu: bool):
    import torch
    import torch.nn.functional as F

    acc = F.conv2d(
        torch.from_numpy(np.ascontiguousarray(images).astype(np.int32)),
        torch.from_numpy(np.ascontiguousarray(layer["weight"]).astype(np.int32)),
        stride=stride,
        padding=pad,
    ).to(torch.int64)
    acc = acc + torch.as_tensor(layer["bias"], dtype=torch.int64).view(1, -1, 1, 1)
    return _requant_channels(acc.numpy(), layer, relu)


def _linear_int(values: np.ndarray, layer: dict, relu: bool) -> np.ndarray:
    acc = values.astype(np.int64) @ layer["weight"].astype(np.int64).T
    acc = acc + layer["bias"].astype(np.int64).reshape(1, -1)
    output = np.empty(acc.shape, dtype=np.int8)
    for unit in range(acc.shape[1]):
        output[:, unit] = requantize_fast(
            acc[:, unit], int(layer["multiplier"][unit]), int(layer["shift"][unit])
        )
    if relu:
        output = np.maximum(output, 0).astype(np.int8)
    return output


def forward_int(model: dict, pixels: np.ndarray) -> dict[str, np.ndarray]:
    """pixels are uint8 NHW or NHWC. Output is NCHW internally."""

    raw = np.asarray(pixels, dtype=np.uint8)
    if raw.ndim == 3:
        raw = raw[None, ...]
    if raw.shape[-1] == 3 and raw.ndim == 4:
        raw = np.transpose(raw, (0, 3, 1, 2))
    elif raw.ndim == 4 and raw.shape[1] != 3:
        raise ValueError("AlexNet expects grayscale NHW or RGB NHWC/NCHW")
    if raw.ndim == 4 and raw.shape[1] == 3:
        channels = raw
    else:
        channels = np.repeat(raw[:, None, :, :], 3, axis=1)
    images = np.floor(channels.astype(np.float64) / 255.0 * 127.0 + 0.5).astype(np.int8)
    current = images
    for index, spec in enumerate(ARCH["conv"]):
        current = conv_int(
            current,
            model[f"conv{index + 1}"],
            spec["k"],
            spec["stride"],
            spec["pad"],
            relu=True,
        )
        if index in ARCH["pool_after"]:
            current = max_pool(current, ARCH["pool_k"], ARCH["pool_stride"])
    flat = current.reshape(current.shape[0], -1)
    hidden1 = _linear_int(flat, model["fc1"], relu=True)
    hidden2 = _linear_int(hidden1, model["fc2"], relu=True)
    logits = _linear_int(hidden2, model["fc3"], relu=False)
    return {"image": images, "fc2": hidden2, "logits": logits}


def _scale(values: np.ndarray) -> float:
    peak = float(np.percentile(np.abs(values), ARCH["activation_percentile"]))
    return max(peak / 127.0, 1e-8)


def _quantize_bias(bias: np.ndarray, input_scale: float, weight_scale: np.ndarray) -> np.ndarray:
    denom = np.maximum(input_scale * weight_scale, 1e-12)
    rounded = np.floor(np.abs(bias / denom) + 0.5) * np.sign(bias)
    return rounded.astype(np.int32)


def _quantize_layer(weight: np.ndarray, bias: np.ndarray, input_scale: float, output_scale: float):
    matrix = weight.reshape(weight.shape[0], -1).astype(np.float32)
    quantized, multiplier, shift, weight_scale = quantize_rows(matrix, input_scale, output_scale)
    return {
        "weight": quantized.reshape(weight.shape),
        "bias": _quantize_bias(bias, input_scale, weight_scale),
        "multiplier": multiplier.astype(np.int32),
        "shift": shift.astype(np.int32),
    }


def quantize_alexnet(weights: dict[str, np.ndarray], activations: dict[str, np.ndarray]):
    scales = {"image": 1.0 / 127.0}
    for name in ("conv1", "conv2", "conv3", "conv4", "conv5", "fc1", "fc2", "logits"):
        scales[name] = _scale(activations[name])
    model = {}
    previous = scales["image"]
    stored = {
        "conv1": scales["conv1"],
        "conv2": scales["conv2"],
        "conv3": scales["conv3"],
        "conv4": scales["conv4"],
        "conv5": scales["conv5"],
        "fc1": scales["fc1"],
        "fc2": scales["fc2"],
        "fc3": scales["logits"],
    }
    inputs = {
        "conv1": previous,
        "conv2": scales["conv1"],
        "conv3": scales["conv2"],
        "conv4": scales["conv3"],
        "conv5": scales["conv4"],
        "fc1": scales["conv5"],
        "fc2": scales["fc1"],
        "fc3": scales["fc2"],
    }
    for name in inputs:
        model[name] = _quantize_layer(
            weights[f"{name}_weight"], weights[f"{name}_bias"], inputs[name], stored[name]
        )
    model["scales"] = scales
    return model
