"""Row-parallel matvec (``ROWS`` output rows per cycle): weight layout, packer and RTL flow.

The RTL tests use Icarus Verilog and the demo transformer that ``make transformer`` builds.
"""

import json
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

import export  # noqa: E402
import pack_transformer  # noqa: E402

DEMO = ROOT / "build/demo"
HAVE_SIM = shutil.which("iverilog") is not None and shutil.which("vvp") is not None
STORIES_260K = {"dim": 64, "hidden_dim": 172, "n_layers": 5, "n_heads": 8, "n_kv_heads": 4,
                "vocab_size": 512, "seq_len": 512}


class PackRowsTests(unittest.TestCase):
    def test_banks_for_any_rows_hold_the_same_weights(self):
        cfg, arrays = export.make_demo()
        reference = None
        for lanes in (1, 3, 16):
            for rows in (1, 2, 4):
                with self.subTest(lanes=lanes, rows=rows), tempfile.TemporaryDirectory() as tmp:
                    out = Path(tmp)
                    export.export_model(out, cfg, arrays, lanes, 1.0 / 32.0)
                    # pack() rebuilds every matrix from the banks and fails unless it round-trips
                    pack_transformer.pack(out / "model.json", out / "top", [1, 7, 3], 6, rows=rows)
                    files = sorted((out / "top").glob("w.lane*.mem"))
                    self.assertEqual(len(files), lanes * rows)
                    words = {len((f).read_text().split()) for f in files}
                    self.assertEqual(len(words), 1, "all banks have the same depth")
                    depth = words.pop()
                    total_words = depth * rows           # == rows * chunks summed over all matrices
                    params = json.loads((out / "top/top_params.json").read_text())
                    self.assertEqual(params["ROWS"], rows)
                    tokens = (out / "top/outputs.mem").read_text()
                    reference = reference or tokens
                    self.assertEqual(tokens, reference, "rows must not change the arithmetic")
                    # every weight appears exactly once across the banks (no replication)
                    stored = sum(len(f.read_text().split()) for f in files)
                    self.assertEqual(stored, lanes * total_words)

    def test_bank_layout_matches_the_documented_formula(self):
        rng = np.random.default_rng(7)
        weight = rng.integers(-128, 128, size=(8, 11)).astype(np.int8)
        lanes, rows = 4, 4
        banks = pack_transformer._pack_matrix(weight, lanes, rows)
        chunks = pack_transformer._chunks(11, lanes)
        padded = export.pad_columns(weight, lanes)
        self.assertEqual(len(banks), lanes * rows)
        for slot in range(rows):
            for lane in range(lanes):
                for group in range(8 // rows):
                    for chunk in range(chunks):
                        self.assertEqual(banks[slot * lanes + lane][group * chunks + chunk],
                                         padded[group * rows + slot, chunk * lanes + lane])
        np.testing.assert_array_equal(
            pack_transformer._rebuild(banks, 0, 8, 11, lanes, rows), weight)

    def test_rows_one_is_the_original_layout(self):
        rng = np.random.default_rng(3)
        weight = rng.integers(-128, 128, size=(6, 9)).astype(np.int8)
        banks = pack_transformer._pack_matrix(weight, 4, 1)
        flat = export.pad_columns(weight, 4).reshape(-1)
        for lane in range(4):
            self.assertEqual(banks[lane], flat[lane::4].astype(np.int16).tolist())

    def test_rows_that_do_not_divide_the_model_are_rejected(self):
        for rows in (3, 5, 7):      # odd
            with self.assertRaises(ValueError):
                pack_transformer.check_rows(STORIES_260K, rows)
        with self.assertRaises(ValueError):
            pack_transformer.check_rows(STORIES_260K, 8)      # 172 % 8 != 0
        with self.assertRaises(ValueError):
            pack_transformer.check_rows(STORIES_260K, 0)
        for rows in (1, 2, 4):
            pack_transformer.check_rows(STORIES_260K, rows)

    def test_repacking_removes_stale_banks(self):
        cfg, arrays = export.make_demo()
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            export.export_model(out, cfg, arrays, 4, 1.0 / 32.0)
            pack_transformer.pack(out / "model.json", out / "top", [1, 7, 3], 6, rows=4)
            self.assertEqual(len(list((out / "top").glob("w.lane*.mem"))), 16)
            pack_transformer.pack(out / "model.json", out / "top", [1, 7, 3], 6, rows=1)
            self.assertEqual(len(list((out / "top").glob("w.lane*.mem"))), 4)


@unittest.skipUnless(HAVE_SIM and (DEMO / "model.json").is_file(),
                     "needs iverilog and the demo transformer (make transformer)")
class RowsRtlTests(unittest.TestCase):
    def sim(self, *extra):
        with tempfile.TemporaryDirectory() as tmp:
            done = subprocess.run(
                [sys.executable, str(ROOT / "python/transformer_sim.py"),
                 "--model", str(DEMO / "model.json"), "--prompt", "1,7,3", "--forwards", "6",
                 "--context", "16", "--check-all-logits", "--simulator", "icarus",
                 "--output", str(Path(tmp) / "run"), *extra],
                cwd=ROOT, capture_output=True, text=True)
        return done

    def test_core_is_bit_exact_for_every_rows_and_gets_faster(self):
        cycles = {}
        for rows in (1, 2, 4):
            done = self.sim("--rows", str(rows))
            self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
            match = re.search(r"^PASS transformer_top forwards=6 total_cycles=(\d+)", done.stdout, re.M)
            self.assertIsNotNone(match, done.stdout)
            cycles[rows] = int(match.group(1))
        self.assertGreater(cycles[1], cycles[2])
        self.assertGreater(cycles[2], cycles[4])

    def test_on_chip_loop_and_skip_work_with_rows(self):
        done = self.sim("--rows", "4", "--on-chip-loop")
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertRegex(done.stdout, r"(?m)^PASS transformer_generate ")
        self.assertRegex(done.stdout, r"skip_prompt_logits skipped_passes=2 cycles_saved=\d+")

    def test_invalid_rows_are_refused_before_simulating(self):
        for rows in ("3", "16"):                 # odd; does not divide the demo's KV dimension (8)
            done = self.sim("--rows", rows)
            self.assertNotEqual(done.returncode, 0)
            self.assertIn("--rows", done.stderr + done.stdout)

    def test_row_engine_benches(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            cases = [("tb_matvec_rows", ["rtl/matvec_stream.sv", "tb/tb_matvec_rows.sv"],
                      {"LANES": 8, "ROWS": 4, "IN_DIM": 20, "OUT_DIM": 8}, r"^PASS matvec_rows: "),
                     ("tb_argmax_vec", ["rtl/argmax_unit.sv", "tb/tb_argmax_vec.sv"],
                      {"WIDTH": 4}, r"^PASS argmax_vec: WIDTH=4")]
            for top, files, params, marker in cases:
                vvp = tmp / f"{top}.vvp"
                command = ["iverilog", "-g2012", "-s", top, "-o", str(vvp)]
                command += [f"-P{top}.{k}={v}" for k, v in params.items()]
                command += [str(ROOT / f) for f in files]
                subprocess.run(command, check=True, cwd=ROOT, capture_output=True)
                done = subprocess.run(["vvp", "-n", str(vvp)], cwd=ROOT, capture_output=True, text=True)
                self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
                self.assertRegex(done.stdout, "(?m)" + marker)


if __name__ == "__main__":
    unittest.main()
