"""Check exact rounding and that the demo cannot silently accept bad evidence."""
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import demo_pytorch as demo
from demo_torch_reference import TorchIntegerTransformer, round_shift


class DemoComparisonTests(unittest.TestCase):
    def test_signed_rounding_and_left_shift(self):
        values = torch.tensor([-9, -6, -3, -2, 0, 2, 3, 6, 9])
        self.assertEqual(round_shift(values, 2).tolist(), [-2, -2, -1, -1, 0, 1, 1, 2, 2])
        self.assertEqual(round_shift(values, 0).tolist(), values.tolist())
        self.assertEqual(round_shift(values, -2).tolist(), (values * 4).tolist())

    def test_norm_zero_and_negative_truncation(self):
        model = TorchIntegerTransformer.__new__(TorchIntegerTransformer)
        model.p = {"NORM_SCALE": 32}
        self.assertEqual(model.norm(torch.zeros(4, dtype=torch.int64)).tolist(), [0, 0, 0, 0])
        # Mean square 13, integer sqrt 3; signed division truncates toward zero.
        self.assertEqual(model.norm(torch.tensor([-1, 5])).tolist(), [-10, 53])

    def test_one_wrong_output_is_a_failure_and_is_recorded(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(demo, "WORK", Path(folder)):
            report = demo.Report("bad_output")
            try:
                with self.assertRaisesRegex(ValueError, "1 mismatches"):
                    report.check("logits", [1, -2, 3], [1, -1, 3])
            finally:
                report.close(False)
            self.assertFalse(json.loads((report.folder / "summary.json").read_text())["passed"])
            self.assertIn("logits,1,-2,-1,False", (report.folder / "comparison.csv").read_text())

    def test_missing_and_changed_evidence_fail(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with patch.object(demo, "ROOT", root), patch.object(demo, "WORK", root / "work"):
                cfg = {"project_name": "sample"}
                with self.assertRaisesRegex(ValueError, "No captured HDL evidence"):
                    demo.load_evidence(root, cfg)
                waveform = root / "sample.wdb"
                waveform.write_bytes(b"original waveform")
                evidence = {"schema": 1, "config": cfg, "files": {"sample.wdb": demo.sha(waveform)},
                            "dumps": {"hw.txt": {"text": "1\n", "sha256": hashlib.sha256(b"1\n").hexdigest()}}}
                path = root / "work/evidence/sample.json"
                path.parent.mkdir(parents=True)
                path.write_text(json.dumps(evidence))
                self.assertEqual(demo.load_evidence(root, cfg)["config"], cfg)
                waveform.write_bytes(b"a new simulation")
                with self.assertRaisesRegex(ValueError, "stale"):
                    demo.load_evidence(root, cfg)
                waveform.write_bytes(b"original waveform")
                evidence["dumps"]["hw.txt"]["text"] = "2\n"
                path.write_text(json.dumps(evidence))
                with self.assertRaisesRegex(ValueError, "damaged"):
                    demo.load_evidence(root, cfg)

    def test_duplicate_layer_dump_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Duplicate HDL vector"):
            demo.read_vectors("step 0 logits: 1 2\nstep 0 logits: 1 2\n")


if __name__ == "__main__":
    unittest.main()
