import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from fixed import (  # noqa: E402
    matvec,
    requantize,
    rmsnorm,
    rope,
    round_shift_scalar,
)
from ref_int import IntegerTransformer  # noqa: E402


class FixedPointTests(unittest.TestCase):
    def test_symmetric_round_shift(self):
        self.assertEqual(round_shift_scalar(6, 2), 2)
        self.assertEqual(round_shift_scalar(-6, 2), -2)
        self.assertEqual(round_shift_scalar(5, 1), 3)
        self.assertEqual(round_shift_scalar(-5, 1), -3)

    def test_matvec_and_clipping(self):
        weights = np.array([[1, 2, -3], [127, 127, 127]], dtype=np.int8)
        vector = np.array([4, -2, 1], dtype=np.int8)
        actual = matvec(weights, vector, np.array([1, 1]), np.array([0, 0]))
        np.testing.assert_array_equal(actual, np.array([-3, 127], dtype=np.int8))

    def test_requantization(self):
        actual = requantize(
            np.array([-9, -3, 3, 9]), np.array([3, 3, 3, 3]), np.array([2] * 4)
        )
        np.testing.assert_array_equal(actual, np.array([-7, -2, 2, 7], dtype=np.int8))

    def test_rmsnorm_is_deterministic(self):
        x = np.array([-31, 12, 47, -8, 3, 27, -42, 19], dtype=np.int8)
        np.testing.assert_array_equal(rmsnorm(x), rmsnorm(x.copy()))

    def test_rope_identity(self):
        x = np.array([12, -7, -8, 3], dtype=np.int8)
        actual = rope(
            x, np.array([16384, 16384], dtype=np.int16), np.array([0, 0], dtype=np.int16)
        )
        np.testing.assert_array_equal(actual, x)


class ReferenceModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = ROOT / "build" / "demo" / "model.json"

    def test_checkpoint_dimensions_are_self_describing(self):
        metadata = json.loads(self.model.read_text())
        self.assertEqual(metadata["config"]["dim"], 16)
        self.assertEqual(metadata["config"]["n_kv_heads"], 2)

    def test_fresh_models_generate_identically(self):
        first = IntegerTransformer(self.model)
        second = IntegerTransformer(self.model)
        tokens_a, logits_a = first.generate([1, 7, 3], 3)
        tokens_b, logits_b = second.generate([1, 7, 3], 3)
        self.assertEqual(tokens_a, tokens_b)
        np.testing.assert_array_equal(logits_a, logits_b)

    def test_context_limit_is_enforced(self):
        model = IntegerTransformer(self.model)
        with self.assertRaises(ValueError):
            model.generate([1] * 17, 0)


if __name__ == "__main__":
    unittest.main()
