"""Prompt batching (``BATCH`` prompt tokens per core start): flow, constraints and RTL.

The RTL tests use Icarus Verilog and the demo transformer that ``make transformer`` builds.
"""

import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

DEMO = ROOT / "build/demo"
HAVE_SIM = shutil.which("iverilog") is not None and shutil.which("vvp") is not None
HAVE_DEMO = (DEMO / "model.json").is_file()
LONG_PROMPT = "1,7,3,5,2,9,4,6,8"          # 9 tokens (the demo vocabulary has 32)


def sim(*args, prompt="1,7,3", forwards="6"):
    with tempfile.TemporaryDirectory() as tmp:
        return subprocess.run(
            [sys.executable, str(ROOT / "python/transformer_sim.py"),
             "--model", str(DEMO / "model.json"), "--prompt", prompt, "--forwards", forwards,
             "--context", "16", "--check-all-logits", "--simulator", "icarus",
             "--output", str(Path(tmp) / "run"), *args],
            cwd=ROOT, capture_output=True, text=True)


def starts(out):
    """(run id, skip flag, core starts) of every request line the bench prints."""
    return [(int(m[1]), int(m[2]), int(m[3])) for m in
            re.finditer(r"^run (\d+): .* skip=(\d) -> \d+ tokens, (\d+) core starts", out, re.M)]


@unittest.skipUnless(HAVE_SIM and HAVE_DEMO, "needs iverilog and the demo transformer (make transformer)")
class BatchFlowTests(unittest.TestCase):
    def test_batch_needs_more_than_one_row(self):
        done = sim("--batch", "4", "--rows", "1", "--on-chip-loop")
        self.assertNotEqual(done.returncode, 0)
        self.assertIn("--batch", done.stderr + done.stdout)

    def test_batch_range_is_checked(self):
        for batch in ("0", "256"):
            done = sim("--batch", batch, "--rows", "4", "--on-chip-loop")
            self.assertNotEqual(done.returncode, 0, batch)

    def test_wide_datapath_with_single_token_starts_is_exact(self):
        # the host loop feeds one token per start, so the extra token slots must stay out of the way
        for rows, batch in ((2, 2), (4, 5)):
            done = sim("--rows", str(rows), "--batch", str(batch))
            self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
            self.assertRegex(done.stdout, r"(?m)^PASS transformer_top ")

    def test_batched_prompt_is_exact_and_uses_fewer_core_starts(self):
        # prompt of 3: one chunk for BATCH >= 3, two for BATCH = 2 (2 + 1)
        calls = {}
        for batch in (1, 2, 3, 4):
            done = sim("--rows", "4", "--batch", str(batch), "--on-chip-loop")
            self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
            self.assertRegex(done.stdout, r"(?m)^PASS transformer_generate ")
            requests = starts(done.stdout)
            skipped = [n for _, skip, n in requests if skip][0]       # first request with skipping
            calls[batch] = skipped
        self.assertEqual(calls, {1: 6, 2: 5, 3: 4, 4: 4})

    def test_prompt_spanning_several_chunks(self):
        # 9 prompt tokens, 11 passes: 4 + 4 + 1 with BATCH 4, 5 + 4 with BATCH 5
        expected = {4: 5, 5: 4}                       # core starts of a skip request = chunks + 2 generated
        for batch, want in expected.items():
            done = sim("--rows", "4", "--batch", str(batch), "--on-chip-loop",
                       prompt=LONG_PROMPT, forwards="11")
            self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
            self.assertRegex(done.stdout, r"(?m)^PASS transformer_generate ")
            first_skip = [n for _, skip, n in starts(done.stdout) if skip][0]
            self.assertEqual(first_skip, want)

    def test_batching_saves_core_cycles(self):
        cycles = {}
        for batch in (1, 4):
            done = sim("--rows", "4", "--batch", str(batch), "--on-chip-loop",
                       prompt=LONG_PROMPT, forwards="11")
            self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
            match = re.search(r"^run 0: .* skip=1 .* core_cycles=(\d+)", done.stdout, re.M)
            self.assertIsNotNone(match, done.stdout)
            cycles[batch] = int(match.group(1))
        self.assertLess(cycles[4], cycles[1])

    def test_loop_cost_counts_core_starts(self):
        # 5 cycles per core start + 2: the bench asserts it for every request, including batched ones
        done = sim("--rows", "4", "--batch", "4", "--on-chip-loop", prompt=LONG_PROMPT, forwards="11")
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertNotIn("loop overhead", done.stdout)

    def test_engine_and_controller_benches(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            cases = [("tb_matvec_rows", ["rtl/matvec_stream.sv", "tb/tb_matvec_rows.sv"],
                      {"LANES": 8, "ROWS": 4, "IN_DIM": 20, "OUT_DIM": 8, "TOKENS": 5},
                      r"^PASS matvec_rows: .*TOKENS=5"),
                     ("tb_generate_ctrl", ["rtl/generate_ctrl.sv", "tb/tb_generate_ctrl.sv"],
                      {"BATCH": 4}, r"^PASS generate_ctrl: "),
                     ("tb_generate_ctrl", ["rtl/generate_ctrl.sv", "tb/tb_generate_ctrl.sv"],
                      {"SEQ": 12, "PROMPT_DEPTH": 10, "BATCH": 3}, r"^PASS generate_ctrl: SEQ=12")]
            for i, (top, files, params, marker) in enumerate(cases):
                vvp = tmp / f"{top}_{i}.vvp"
                command = ["iverilog", "-g2012", "-s", top, "-o", str(vvp)]
                command += [f"-P{top}.{k}={v}" for k, v in params.items()]
                command += [str(ROOT / f) for f in files]
                subprocess.run(command, check=True, cwd=ROOT, capture_output=True)
                done = subprocess.run(["vvp", "-n", str(vvp)], cwd=ROOT, capture_output=True, text=True)
                self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
                self.assertRegex(done.stdout, "(?m)" + marker)

    def test_tokens_without_external_operands_are_refused(self):
        # the batched engine reads its operands from the caller's buffers
        with tempfile.TemporaryDirectory() as tmp:
            vvp = Path(tmp) / "bad.vvp"
            tb = Path(tmp) / "bad_tb.sv"
            tb.write_text("module bad_tb; wire [7:0] a; "
                          "matvec_stream #(.TOKENS(2), .EXTERNAL_X(0)) dut("
                          "  .clk(1'b0), .rst_n(1'b0), .start(1'b0), .cfg_in_dim(16'd1), .cfg_out_dim(16'd1),"
                          "  .base_w(16'd0), .base_coeff(16'd0), .x_we(1'b0), .x_addr(5'd0), .x_data(8'd0),"
                          "  .x_rd_idx(), .x_rd_data(64'd0), .w_addr(), .w_data(32'd0), .coeff_addr(),"
                          "  .coeff_mult(32'd0), .coeff_shift(8'd0), .busy(), .done(), .out_valid(),"
                          "  .out_index(), .out_data(), .out_vec()); endmodule\n")
            subprocess.run(["iverilog", "-g2012", "-s", "bad_tb", "-o", str(vvp),
                            str(ROOT / "rtl/matvec_stream.sv"), str(tb)],
                           check=True, cwd=ROOT, capture_output=True)
            done = subprocess.run(["vvp", "-n", str(vvp)], cwd=ROOT, capture_output=True, text=True)
            self.assertNotEqual(done.returncode, 0)
            self.assertIn("TOKENS > 1 needs EXTERNAL_X", done.stdout + done.stderr)


if __name__ == "__main__":
    unittest.main()
