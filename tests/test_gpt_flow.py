import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

import export  # noqa: E402
import fixed  # noqa: E402
import pack_transformer  # noqa: E402
from ref_int import IntegerTransformer  # noqa: E402

CHECKPOINT = ROOT / "checkpoints/stories260K.bin"
TOKENIZER = ROOT / "checkpoints/tok512.bin"


class ContractTests(unittest.TestCase):
    def test_defaults_reproduce_original_tables(self):
        import math
        old_exp = [int(math.floor(math.exp(-d / 16.0) * 65535.0 + 0.5)) for d in range(256)]
        self.assertEqual(fixed.exp_lut_table().tolist(), old_exp)
        old_silu = [int(math.floor(x / (1.0 + math.exp(-x / 16.0)) + 0.5)) if x >= 0
                    else -int(math.floor(abs(x / (1.0 + math.exp(-x / 16.0))) + 0.5))
                    for x in range(-128, 128)]
        self.assertEqual(fixed.silu_lut_table().tolist(), old_silu)

    def test_invalid_contract_rejected(self):
        with self.assertRaises(ValueError):
            fixed.arithmetic_contract({"score_divisor": 0}, 8)
        with self.assertRaises(ValueError):
            fixed.silu_lut_table(0.5, 1e6)  # does not fit INT16


class PaddedLaneTests(unittest.TestCase):
    def test_lane_counts_not_dividing_dimensions(self):
        cfg, arrays = export.make_demo()
        reference = None
        for lanes in (1, 3, 5, 7, 16):   # 16 / 32 are not multiples of 3, 5, 7
            with tempfile.TemporaryDirectory() as tmp:
                out = Path(tmp)
                export.export_model(out, cfg, arrays, lanes, 1.0 / 32.0)
                # pack() verifies that every matrix round-trips through the banks
                pack_transformer.pack(out / "model.json", out / "top", [1, 7, 3], 6)
                tokens = (out / "top/outputs.mem").read_text()
                self.assertEqual(len(list((out / "top").glob("w.lane*.mem"))), lanes)
                if reference is None:
                    reference = tokens
                self.assertEqual(tokens, reference, f"lanes={lanes} changed the arithmetic")

    def test_pad_columns(self):
        padded = export.pad_columns(np.ones((2, 5), dtype=np.int8), 4)
        self.assertEqual(padded.shape, (2, 8))
        self.assertTrue((padded[:, 5:] == 0).all())


class PackingIdentityTests(unittest.TestCase):
    def test_two_products_from_one_multiply(self):
        v = np.arange(-128, 128, dtype=np.int64)
        a, wa, wb = v[:, None, None], v[None, :, None], v[None, None, :]
        f = (a * ((wb << 18) + wa)) & ((1 << 34) - 1)
        lo = f & 0xFFFF
        lo = np.where(lo >= 1 << 15, lo - (1 << 16), lo)
        hi = (f >> 18) & 0xFFFF
        hi = np.where(hi >= 1 << 15, hi - (1 << 16), hi) + ((f >> 17) & 1)
        hi = ((hi + (1 << 15)) & 0xFFFF) - (1 << 15)
        self.assertTrue((lo == a * wa).all())
        self.assertTrue((hi == a * wb).all())


@unittest.skipUnless(CHECKPOINT.is_file() and TOKENIZER.is_file(), "stories260K files not present")
class RealCheckpointTests(unittest.TestCase):
    def test_tokenizer_round_trip_and_known_ids(self):
        from llama_float import Tokenizer
        tok = Tokenizer(TOKENIZER, 512)
        self.assertEqual(tok.encode("Once upon a time"), [1, 403, 407, 261, 378])
        text = "One day, a little boy named Tom."
        self.assertEqual(tok.decode(tok.encode(text)[1:]), text)

    def test_numpy_and_torch_float_models_agree(self):
        import torch  # noqa: F401
        from llama_float import FloatLlama
        from llama_torch import TorchLlama
        a, b = FloatLlama(CHECKPOINT), TorchLlama(CHECKPOINT)
        for token in (1, 403, 407):
            self.assertLess(float(np.abs(a.forward(token) - b.forward(token).numpy()).max()), 1e-3)


if __name__ == "__main__":
    unittest.main()
