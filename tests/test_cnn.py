import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from cnn_export import load_model  # noqa: E402
from cnn_model import (  # noqa: E402
    conv2d,
    conv2d_brute,
    forward_int,
    init_float,
    loss_and_gradients,
    maxpool2,
    quantize_model,
    requantize_fast,
)
from fixed import requantize  # noqa: E402


class CnnMathTests(unittest.TestCase):
    def test_vectorized_conv_matches_direct_sum(self):
        rng = np.random.default_rng(1)
        images = rng.normal(size=(2, 3, 7, 6)).astype(np.float32)
        weight = rng.normal(size=(4, 3, 3, 3)).astype(np.float32)
        bias = rng.normal(size=4).astype(np.float32)
        np.testing.assert_allclose(
            conv2d(images, weight, bias), conv2d_brute(images, weight, bias), atol=1e-5
        )

    def test_fast_requantize_matches_scalar_contract(self):
        rng = np.random.default_rng(2)
        acc = rng.integers(-1000, 1000, size=64, dtype=np.int64)
        fast = requantize_fast(acc, multiplier=5, shift=3)
        slow = requantize(acc, np.array([5]), np.array([3]))
        np.testing.assert_array_equal(fast, slow)

    def test_maxpool_drops_odd_trailing_pixel(self):
        image = np.arange(25, dtype=np.float32).reshape(1, 1, 5, 5)
        image[0, 0, -1, :] = 100
        pooled = maxpool2(image)
        self.assertEqual(tuple(pooled.shape), (1, 1, 2, 2))
        self.assertLess(float(pooled.max()), 100.0)

    def test_numerical_gradient(self):
        rng = np.random.default_rng(3)
        weights = init_float(rng)
        pixels = rng.integers(0, 255, size=(2, 28, 28), dtype=np.uint8)
        labels = np.array([1, 7], dtype=np.uint8)
        _, gradients = loss_and_gradients(weights, pixels, labels)
        original = float(weights["w1"][0, 0, 0, 0])
        step = 1e-4
        weights["w1"][0, 0, 0, 0] = original + step
        plus, _ = loss_and_gradients(weights, pixels, labels)
        weights["w1"][0, 0, 0, 0] = original - step
        minus, _ = loss_and_gradients(weights, pixels, labels)
        weights["w1"][0, 0, 0, 0] = original
        numerical = (plus - minus) / (2 * step)
        self.assertAlmostEqual(numerical, float(gradients["w1"][0, 0, 0, 0]), delta=5e-4)

    def test_integer_forward_is_deterministic(self):
        rng = np.random.default_rng(4)
        weights = init_float(rng)
        pixels = rng.integers(0, 255, size=(4, 28, 28), dtype=np.uint8)
        model = quantize_model(weights, pixels)
        first = forward_int(model, pixels)
        second = forward_int(model, pixels)
        np.testing.assert_array_equal(first["logits"], second["logits"])
        self.assertEqual(first["fc1"].shape[1], 64)
        self.assertEqual(first["logits"].shape[1], 10)

    def test_saved_model_matches_its_samples(self):
        path = ROOT / "models" / "cnn" / "quantized.npz"
        packaged = load_model(path)
        blob = np.load(path)
        result = forward_int(
            {name: packaged[name] for name in ("conv1", "conv2", "fc1", "fc2")},
            packaged["sample_images"],
        )
        np.testing.assert_array_equal(result["logits"], blob["sample_logits"])
        np.testing.assert_array_equal(result["fc1"], blob["sample_fc1"])


if __name__ == "__main__":
    unittest.main()
