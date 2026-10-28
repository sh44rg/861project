"""Geometry and integer-convolution checks for the scaled AlexNet."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

from alexnet_model import (  # noqa: E402
    ARCH,
    conv_int,
    count_macs,
    feature_geometry,
    flat_features,
    forward_int,
    max_pool,
)


def _brute_acc(images, weight, stride, pad):
    count, in_channels, height, width = images.shape
    out_channels, _, kernel, _ = weight.shape
    out_h = (height + 2 * pad - kernel) // stride + 1
    out_w = (width + 2 * pad - kernel) // stride + 1
    padded = np.pad(images.astype(np.int64), ((0, 0), (0, 0), (pad, pad), (pad, pad)))
    acc = np.zeros((count, out_channels, out_h, out_w), dtype=np.int64)
    for row in range(out_h):
        for col in range(out_w):
            y0 = row * stride
            x0 = col * stride
            window = padded[:, :, y0 : y0 + kernel, x0 : x0 + kernel]
            acc[:, :, row, col] = np.tensordot(window, weight.astype(np.int64), axes=([1, 2, 3], [1, 2, 3]))
    return acc


class AlexNetTests(unittest.TestCase):
    def test_geometry_matches_torchvision_schedule(self):
        self.assertEqual(feature_geometry(), [15, 7, 7, 3, 3, 3, 3, 1])
        self.assertEqual(flat_features(), 16)
        self.assertEqual(
            count_macs(), 326700 + 39200 + 10368 + 20736 + 20736 + 16 * 64 + 64 * 64 + 64 * 10
        )
        self.assertEqual(ARCH["conv"][0], {"k": 11, "stride": 4, "pad": 2})
        self.assertEqual(ARCH["pool_k"], 3)
        self.assertEqual(ARCH["pool_stride"], 2)

    def test_pool_drops_partial_window(self):
        image = np.arange(49, dtype=np.int8).reshape(1, 1, 7, 7)
        pooled = max_pool(image, 3, 2)
        self.assertEqual(pooled.shape, (1, 1, 3, 3))
        self.assertEqual(pooled.reshape(-1).tolist(), [16, 18, 20, 30, 32, 34, 44, 46, 48])

    def test_strided_padded_conv_matches_brute_force(self):
        rng = np.random.default_rng(5)
        image = rng.integers(-12, 13, size=(1, 3, 15, 15), dtype=np.int8)
        weight = rng.integers(-5, 6, size=(2, 3, 11, 11), dtype=np.int8)
        bias = rng.integers(-20, 21, size=2, dtype=np.int32)
        layer = {
            "weight": weight,
            "bias": bias,
            "multiplier": np.array([1, 2], dtype=np.int32),
            "shift": np.array([7, 8], dtype=np.int32),
        }
        got = conv_int(image, layer, kernel=11, stride=4, pad=2, relu=True)
        acc = _brute_acc(image, weight, stride=4, pad=2) + bias.reshape(1, -1, 1, 1)
        from cnn_model import requantize_fast

        expected = np.empty_like(got)
        for channel in range(2):
            values = requantize_fast(acc[0, channel], int(layer["multiplier"][channel]), int(layer["shift"][channel]))
            expected[0, channel] = np.maximum(values, 0)
        np.testing.assert_array_equal(got, expected)

    def test_packaged_sample_matches_saved_logits(self):
        path = Path("models/alexnet/quantized.npz")
        if not path.exists():
            self.skipTest("run python/alexnet_train.py")
        blob = np.load(path)
        model = {}
        for name in ("conv1", "conv2", "conv3", "conv4", "conv5", "fc1", "fc2", "fc3"):
            model[name] = {
                "weight": blob[f"{name}_weight"],
                "bias": blob[f"{name}_bias"],
                "multiplier": blob[f"{name}_multiplier"],
                "shift": blob[f"{name}_shift"],
            }
        result = forward_int(model, blob["sample_images"][:1])
        np.testing.assert_array_equal(result["fc2"], blob["sample_fc2"][:1])
        np.testing.assert_array_equal(result["logits"], blob["sample_logits"][:1])


if __name__ == "__main__":
    unittest.main()
