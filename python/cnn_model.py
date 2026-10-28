"""LeNet-style MNIST CNN: float training math and bit-exact INT8 inference.

The integer path is the hardware contract. Convolution, max-pool, fully
connected layers, requantization, and ReLU are defined here and mirrored by
``rtl/cnn_top.sv``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from fixed import clip_int8, quantize_rows, requantize


ARCH = {
    "input": 28,
    "kernel": 3,
    "conv1_channels": 8,
    "conv2_channels": 16,
    "fc_hidden": 64,
    "classes": 10,
    "activation_percentile": 99.9,
}


@dataclass(frozen=True)
class Shapes:
    conv1_out: int
    pool1: int
    conv2_out: int
    pool2: int
    flat: int


def shapes(arch: dict | None = None) -> Shapes:
    cfg = ARCH if arch is None else arch
    conv1_out = cfg["input"] - cfg["kernel"] + 1
    pool1 = conv1_out // 2
    conv2_out = pool1 - cfg["kernel"] + 1
    pool2 = conv2_out // 2
    flat = cfg["conv2_channels"] * pool2 * pool2
    return Shapes(conv1_out, pool1, conv2_out, pool2, flat)


def quantize_pixels(pixels: np.ndarray) -> np.ndarray:
    """Map raw bytes 0..255 onto INT8 using scale 1/127 and half-up rounding."""

    value = np.floor(np.asarray(pixels, dtype=np.float64) / 255.0 * 127.0 + 0.5)
    return np.clip(value, 0, 127).astype(np.int8)


def init_float(rng: np.random.Generator) -> dict[str, np.ndarray]:
    spec = shapes()

    def kaiming(shape, fan_in):
        scale = math.sqrt(2.0 / fan_in)
        return rng.normal(0.0, scale, size=shape).astype(np.float32)

    k = ARCH["kernel"]
    return {
        "w1": kaiming((ARCH["conv1_channels"], 1, k, k), k * k),
        "b1": np.zeros(ARCH["conv1_channels"], dtype=np.float32),
        "w2": kaiming(
            (ARCH["conv2_channels"], ARCH["conv1_channels"], k, k),
            ARCH["conv1_channels"] * k * k,
        ),
        "b2": np.zeros(ARCH["conv2_channels"], dtype=np.float32),
        "w3": kaiming((ARCH["fc_hidden"], spec.flat), spec.flat),
        "b3": np.zeros(ARCH["fc_hidden"], dtype=np.float32),
        "w4": kaiming((ARCH["classes"], ARCH["fc_hidden"]), ARCH["fc_hidden"]),
        "b4": np.zeros(ARCH["classes"], dtype=np.float32),
    }


def im2col(images: np.ndarray, kernel: int) -> np.ndarray:
    count, channels, height, width = images.shape
    out_h = height - kernel + 1
    out_w = width - kernel + 1
    stride = images.strides
    windows = np.lib.stride_tricks.as_strided(
        images,
        shape=(count, channels, out_h, out_w, kernel, kernel),
        strides=(stride[0], stride[1], stride[2], stride[3], stride[2], stride[3]),
        writeable=False,
    )
    ordered = np.moveaxis(windows, 1, 3)
    return np.ascontiguousarray(ordered).reshape(count, out_h * out_w, channels * kernel * kernel)


def conv2d(images: np.ndarray, weight: np.ndarray, bias: np.ndarray) -> np.ndarray:
    kernel = weight.shape[-1]
    columns = im2col(images, kernel)
    out_channels = weight.shape[0]
    height = images.shape[2] - kernel + 1
    width = images.shape[3] - kernel + 1
    acc = columns @ weight.reshape(out_channels, -1).T
    acc += bias.reshape(1, 1, out_channels)
    return acc.reshape(images.shape[0], height, width, out_channels).transpose(0, 3, 1, 2)


def conv2d_brute(images: np.ndarray, weight: np.ndarray, bias: np.ndarray) -> np.ndarray:
    count, _, height, width = images.shape
    out_channels, in_channels, kernel, _ = weight.shape
    out_h = height - kernel + 1
    out_w = width - kernel + 1
    output = np.empty((count, out_channels, out_h, out_w), dtype=np.float32)
    for index in range(count):
        for out_c in range(out_channels):
            acc = np.full((out_h, out_w), bias[out_c], dtype=np.float32)
            for in_c in range(in_channels):
                for ky in range(kernel):
                    for kx in range(kernel):
                        acc += (
                            images[index, in_c, ky : ky + out_h, kx : kx + out_w]
                            * weight[out_c, in_c, ky, kx]
                        )
            output[index, out_c] = acc
    return output


def maxpool2(images: np.ndarray) -> np.ndarray:
    count, channels, height, width = images.shape
    out_h, out_w = height // 2, width // 2
    cropped = images[:, :, : out_h * 2, : out_w * 2]
    windows = cropped.reshape(count, channels, out_h, 2, out_w, 2)
    return windows.max(axis=(3, 5))


def relu(values: np.ndarray) -> np.ndarray:
    return np.maximum(values, 0)


def forward_float(weights: dict[str, np.ndarray], pixels: np.ndarray, train: bool = False):
    """Float network used for training and for the PyTorch-free accuracy report."""

    images = np.asarray(pixels, dtype=np.float32) / 255.0
    if images.ndim == 3:
        images = images[:, None, :, :]
    conv1_pre = conv2d(images, weights["w1"], weights["b1"])
    conv1 = relu(conv1_pre)
    pool1 = maxpool2(conv1)
    conv2_pre = conv2d(pool1, weights["w2"], weights["b2"])
    conv2 = relu(conv2_pre)
    pool2 = maxpool2(conv2)
    flat = pool2.reshape(pool2.shape[0], -1)
    hidden_pre = flat @ weights["w3"].T + weights["b3"]
    hidden = relu(hidden_pre)
    logits = hidden @ weights["w4"].T + weights["b4"]
    if not train:
        return logits
    return {
        "images": images,
        "conv1_pre": conv1_pre,
        "pool1": pool1,
        "conv2_pre": conv2_pre,
        "pool2": pool2,
        "flat": flat,
        "hidden_pre": hidden_pre,
        "hidden": hidden,
        "logits": logits,
    }


def _activation_scale(values: np.ndarray, percentile: float) -> float:
    peak = float(np.percentile(np.abs(values), percentile))
    return max(peak / 127.0, 1e-8)


def _quantize_bias(bias: np.ndarray, input_scale: float, weight_scale: np.ndarray) -> np.ndarray:
    denom = np.maximum(input_scale * weight_scale, 1e-12)
    rounded = np.floor(np.abs(bias / denom) + 0.5) * np.sign(bias)
    if np.any(np.abs(rounded) > np.iinfo(np.int32).max):
        raise ValueError("quantized bias does not fit in INT32")
    return rounded.astype(np.int32)


def _quantize_matrix(weight: np.ndarray, input_scale: float, output_scale: float, bias: np.ndarray):
    matrix = weight.reshape(weight.shape[0], -1).astype(np.float32)
    quantized, multiplier, shift, weight_scale = quantize_rows(
        matrix, input_scale, output_scale
    )
    return {
        "weight": quantized.reshape(weight.shape),
        "bias": _quantize_bias(bias, input_scale, weight_scale),
        "multiplier": multiplier.astype(np.int32),
        "shift": shift.astype(np.int32),
        "weight_scale": weight_scale,
    }


def quantize_model(weights: dict[str, np.ndarray], pixels: np.ndarray) -> dict[str, np.ndarray]:
    """Static per-tensor activation scales and per-output-channel weight scales."""

    cache = forward_float(weights, pixels, train=True)
    percentile = ARCH["activation_percentile"]
    scales = {
        "image": 1.0 / 127.0,
        "conv1": _activation_scale(cache["conv1_pre"], percentile),
        "conv2": _activation_scale(cache["conv2_pre"], percentile),
        "hidden": _activation_scale(cache["hidden_pre"], percentile),
        "logits": _activation_scale(cache["logits"], percentile),
    }
    quantized = {
        "conv1": _quantize_matrix(weights["w1"], scales["image"], scales["conv1"], weights["b1"]),
        "conv2": _quantize_matrix(weights["w2"], scales["conv1"], scales["conv2"], weights["b2"]),
        "fc1": _quantize_matrix(weights["w3"], scales["conv2"], scales["hidden"], weights["b3"]),
        "fc2": _quantize_matrix(weights["w4"], scales["hidden"], scales["logits"], weights["b4"]),
        "scales": scales,
    }
    return quantized


def requantize_fast(acc: np.ndarray, multiplier: int, shift: int) -> np.ndarray:
    """Vectorized form of ``fixed.requantize`` for one scale."""

    product = np.asarray(acc, dtype=np.int64) * np.int64(multiplier)
    magnitude = np.abs(product)
    if shift < 0:
        raise ValueError("negative shifts are not used by the CNN")
    if shift > 0:
        magnitude = (magnitude + (np.int64(1) << np.int64(shift - 1))) >> np.int64(shift)
    signed = np.where(product < 0, -magnitude, magnitude)
    return clip_int8(signed)


def _conv_int(images: np.ndarray, layer: dict, use_relu: bool) -> np.ndarray:
    kernel = layer["weight"].shape[-1]
    columns = im2col(np.asarray(images, dtype=np.int8), kernel).astype(np.int64)
    out_channels = layer["weight"].shape[0]
    height = images.shape[2] - kernel + 1
    width = images.shape[3] - kernel + 1
    acc = columns @ layer["weight"].reshape(out_channels, -1).astype(np.int64).T
    acc += layer["bias"].astype(np.int64).reshape(1, 1, out_channels)
    output = np.empty(acc.shape, dtype=np.int8)
    for channel in range(out_channels):
        output[:, :, channel] = requantize_fast(
            acc[:, :, channel], int(layer["multiplier"][channel]), int(layer["shift"][channel])
        )
    output = output.reshape(images.shape[0], height, width, out_channels).transpose(0, 3, 1, 2)
    if use_relu:
        output = np.maximum(output, 0).astype(np.int8)
    return output


def forward_int(model: dict, pixels: np.ndarray) -> dict[str, np.ndarray]:
    images = quantize_pixels(pixels)
    if images.ndim == 3:
        images = images[:, None, :, :]
    conv1 = _conv_int(images, model["conv1"], use_relu=True)
    pool1 = maxpool2(conv1).astype(np.int8)
    conv2 = _conv_int(pool1, model["conv2"], use_relu=True)
    pool2 = maxpool2(conv2).astype(np.int8)
    flat = pool2.reshape(pool2.shape[0], -1).astype(np.int64)
    hidden_acc = flat @ model["fc1"]["weight"].astype(np.int64).T
    hidden_acc += model["fc1"]["bias"].astype(np.int64).reshape(1, -1)
    hidden = np.empty(hidden_acc.shape, dtype=np.int8)
    for unit in range(hidden.shape[1]):
        hidden[:, unit] = requantize_fast(
            hidden_acc[:, unit],
            int(model["fc1"]["multiplier"][unit]),
            int(model["fc1"]["shift"][unit]),
        )
    hidden = np.maximum(hidden, 0).astype(np.int8)
    logits_acc = hidden.astype(np.int64) @ model["fc2"]["weight"].astype(np.int64).T
    logits_acc += model["fc2"]["bias"].astype(np.int64).reshape(1, -1)
    logits = np.empty(logits_acc.shape, dtype=np.int8)
    for unit in range(logits.shape[1]):
        logits[:, unit] = requantize(
            logits_acc[:, unit],
            model["fc2"]["multiplier"][unit],
            model["fc2"]["shift"][unit],
        )
    return {"image": images[:, 0], "fc1": hidden, "logits": logits}


def predict(logits: np.ndarray) -> np.ndarray:
    return np.argmax(logits, axis=1).astype(np.int64)


def _col2im(columns: np.ndarray, image_shape: tuple[int, int, int, int], kernel: int) -> np.ndarray:
    count, channels, height, width = image_shape
    out_h = height - kernel + 1
    out_w = width - kernel + 1
    folded = columns.reshape(count, out_h, out_w, channels, kernel, kernel)
    output = np.zeros(image_shape, dtype=np.float32)
    for ky in range(kernel):
        for kx in range(kernel):
            output[:, :, ky : ky + out_h, kx : kx + out_w] += folded[:, :, :, :, ky, kx].transpose(
                0, 3, 1, 2
            )
    return output


def _conv_backward(grad: np.ndarray, images: np.ndarray, weight: np.ndarray):
    kernel = weight.shape[-1]
    count, out_channels, out_h, out_w = grad.shape
    columns = im2col(images, kernel)
    grad_spatial = np.ascontiguousarray(grad.transpose(0, 2, 3, 1)).reshape(
        count, out_h * out_w, out_channels
    )
    dweight = np.einsum("nso,nsc->oc", grad_spatial, columns, optimize=True)
    dbias = grad.sum(axis=(0, 2, 3)).astype(np.float32)
    dcolumns = grad_spatial @ weight.reshape(out_channels, -1)
    dinput = _col2im(dcolumns, images.shape, kernel)
    return dweight.reshape(weight.shape).astype(np.float32), dbias, dinput


def _pool_backward(grad: np.ndarray, source: np.ndarray) -> np.ndarray:
    count, channels, height, width = source.shape
    out_h, out_w = height // 2, width // 2
    windows = source[:, :, : out_h * 2, : out_w * 2].reshape(count, channels, out_h, 2, out_w, 2)
    windows = np.transpose(windows, (0, 1, 2, 4, 3, 5))
    winner = np.argmax(np.ascontiguousarray(windows).reshape(count, channels, out_h, out_w, 4), axis=-1)
    output = np.zeros_like(source, dtype=np.float32)
    batch, channel, row, col = np.indices(winner.shape)
    np.add.at(
        output,
        (batch, channel, row * 2 + winner // 2, col * 2 + winner % 2),
        grad.astype(np.float32),
    )
    return output


def loss_and_gradients(weights: dict[str, np.ndarray], pixels: np.ndarray, labels: np.ndarray):
    cache = forward_float(weights, pixels, train=True)
    logits = cache["logits"]
    labels = np.asarray(labels, dtype=np.int64)
    count = logits.shape[0]
    shifted = logits - logits.max(axis=1, keepdims=True)
    probabilities = np.exp(shifted)
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    loss = float(-np.log(probabilities[np.arange(count), labels] + 1e-12).mean())
    dlogits = probabilities.copy()
    dlogits[np.arange(count), labels] -= 1.0
    dlogits /= count

    gradients = {
        "w4": (dlogits.T @ cache["hidden"]).astype(np.float32),
        "b4": dlogits.sum(axis=0).astype(np.float32),
    }
    dhidden = dlogits @ weights["w4"]
    dhidden *= cache["hidden_pre"] > 0
    gradients["w3"] = (dhidden.T @ cache["flat"]).astype(np.float32)
    gradients["b3"] = dhidden.sum(axis=0).astype(np.float32)
    dflat = dhidden @ weights["w3"]
    dpool2 = dflat.reshape(cache["pool2"].shape)
    dconv2 = _pool_backward(dpool2, relu(cache["conv2_pre"]))
    dconv2 *= cache["conv2_pre"] > 0
    gradients["w2"], gradients["b2"], dpool1 = _conv_backward(dconv2, cache["pool1"], weights["w2"])
    dconv1 = _pool_backward(dpool1, relu(cache["conv1_pre"]))
    dconv1 *= cache["conv1_pre"] > 0
    gradients["w1"], gradients["b1"], _ = _conv_backward(dconv1, cache["images"], weights["w1"])
    return loss, gradients
