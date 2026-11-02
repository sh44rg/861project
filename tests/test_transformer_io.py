import contextlib
import io
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from export import load_llama2_checkpoint, make_demo
from fixed import choose_multiplier, requantize
from pack_transformer import pack
from ref_int import IntegerTransformer


class TransformerIOTests(unittest.TestCase):
    def test_classifier_without_rope_tables(self):
        cfg, arrays = make_demo()
        names = ("token_embedding", "rms_att", "wq", "wk", "wv", "wo", "rms_ffn", "w1", "w2", "w3", "rms_final")
        for legacy in (False, True):
            with self.subTest(legacy=legacy), tempfile.TemporaryDirectory() as tmp:
                payload = [arrays[name].ravel() for name in names]
                if legacy:
                    payload.append(np.zeros(cfg["seq_len"] * cfg["dim"] // cfg["n_heads"]))
                classifier = arrays["classifier"] + 1
                payload.append(classifier.ravel())
                header = struct.pack("<7i", cfg["dim"], cfg["hidden_dim"], cfg["n_layers"],
                                     cfg["n_heads"], cfg["n_kv_heads"], -cfg["vocab_size"], cfg["seq_len"])
                path = Path(tmp) / "model.bin"
                path.write_bytes(header + np.concatenate(payload).astype("<f4").tobytes())
                _, loaded = load_llama2_checkpoint(path)
                np.testing.assert_array_equal(loaded["classifier"], classifier)

    def test_requantize_clips_before_narrowing(self):
        np.testing.assert_array_equal(requantize(np.array([2**63 - 1, -2**63]), 2, 0), [127, -128])

    def test_unrepresentable_scale_is_rejected(self):
        with self.assertRaises(ValueError):
            choose_multiplier(np.array([2.0**32]))

    def test_invalid_generation_preserves_cache(self):
        for prompt, count in (([1, 99], 0), ([1] * 17, 0), ([1], -1), ([1], 16)):
            with self.subTest(prompt=prompt, count=count):
                model = IntegerTransformer(ROOT / "build/demo/model.json")
                with self.assertRaises(ValueError):
                    model.generate(prompt, count)
                self.assertEqual(model.position, 0)
                self.assertTrue(all(not cache for cache in model.k_cache + model.v_cache))

    def test_custom_packing_ignores_unrelated_golden_file(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            pack(ROOT / "build/demo/model.json", Path(tmp), [2], 1)
            self.assertEqual(len((Path(tmp) / "outputs.mem").read_text().splitlines()), 1)


if __name__ == "__main__":
    unittest.main()

