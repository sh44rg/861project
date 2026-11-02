"""On-chip generation loop (rtl/generate_ctrl.sv, rtl/transformer_generate_top.sv).

These tests simulate the RTL with Icarus Verilog. They need the demo transformer
that ``make transformer`` builds (``make test-py`` depends on it).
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
from ref_int import IntegerTransformer  # noqa: E402

DEMO = ROOT / "build/demo"
CORE = ["rtl/matvec_stream.sv", "rtl/rmsnorm_unit.sv", "rtl/attention_unit.sv",
        "rtl/argmax_unit.sv", "rtl/op_sequencer.sv", "rtl/transformer_top.sv"]
HAVE_SIM = shutil.which("iverilog") is not None and shutil.which("vvp") is not None
HAVE_DEMO = (DEMO / "top/outputs.mem").is_file() and (DEMO / "model.json").is_file()


def simulate(tmp: Path, top: str, files: list[str], params: dict | None = None) -> str:
    vvp = tmp / f"{top}.vvp"
    command = ["iverilog", "-g2012", "-s", top, "-o", str(vvp)]
    command += [f"-P{top}.{name}={value}" for name, value in (params or {}).items()]
    command += [str(ROOT / name) for name in files]
    subprocess.run(command, check=True, cwd=ROOT, capture_output=True)
    done = subprocess.run(["vvp", "-n", str(vvp)], cwd=ROOT, capture_output=True, text=True)
    if done.returncode != 0:
        raise AssertionError(done.stdout + done.stderr)
    return done.stdout


@unittest.skipUnless(HAVE_SIM, "iverilog is not installed")
class SequencerTests(unittest.TestCase):
    def test_skip_head_ends_the_pass_after_the_last_layer(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = simulate(Path(tmp), "tb_op_sequencer",
                           ["rtl/op_sequencer.sv", "tb/tb_op_sequencer.sv"])
        self.assertRegex(out, r"(?m)^PASS op_sequencer: 17 operations")
        self.assertRegex(out, r"(?m)^PASS op_sequencer skip_head: 14 operations")


@unittest.skipUnless(HAVE_SIM, "iverilog is not installed")
class GenerateControllerTests(unittest.TestCase):
    def test_controller_against_mock_core(self):
        # power-of-two, non-power-of-two and degenerate buffer geometries
        configs = [(16, 32, 16), (12, 32, 10), (5, 7, 5), (1, 32, 1)]
        with tempfile.TemporaryDirectory() as tmp:
            for seq, vocab, depth in configs:
                with self.subTest(seq=seq, vocab=vocab, prompt_depth=depth):
                    out = simulate(Path(tmp), "tb_generate_ctrl",
                                   ["rtl/generate_ctrl.sv", "tb/tb_generate_ctrl.sv"],
                                   {"SEQ": seq, "VOCAB": vocab, "PROMPT_DEPTH": depth})
                    self.assertRegex(out, r"(?m)^PASS generate_ctrl: ")
                    self.assertNotIn("FAIL", out)


@unittest.skipUnless(HAVE_SIM and HAVE_DEMO, "needs iverilog and the demo transformer (make transformer)")
class GenerateTopTests(unittest.TestCase):
    FILES = CORE + ["rtl/generate_ctrl.sv", "rtl/transformer_generate_top.sv",
                    "tb/tb_transformer_generate.sv"]

    def test_single_start_matches_golden_tokens_and_logits(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = simulate(Path(tmp), "tb_transformer_generate", self.FILES,
                           {"CHECK_ALL_LOGITS": 1})
        self.assertRegex(out, r"(?m)^PASS transformer_generate ")
        self.assertNotIn("FAIL", out)
        match = re.search(r"onchip_loop total_cycles=(\d+) core_cycles=(\d+) overhead=(\d+) passes=(\d+)", out)
        self.assertIsNotNone(match)
        total, core, overhead, passes = (int(v) for v in match.groups())
        self.assertEqual(total - core, overhead)
        self.assertEqual(overhead, 5 * passes + 2)   # documented loop cost

    def test_skip_prompt_logits_saves_cycles_and_keeps_results(self):
        # The bench checks tokens, the remaining logits, token_valid and the logit-vector
        # count for skip requests; here the printed saving must be positive and the same
        # for every skipped pass (final norm + classifier + argmax do not depend on position).
        with tempfile.TemporaryDirectory() as tmp:
            out = simulate(Path(tmp), "tb_transformer_generate", self.FILES,
                           {"CHECK_ALL_LOGITS": 1})
        match = re.search(r"skip_prompt_logits skipped_passes=(\d+) cycles_saved=(\d+) per_pass=(\d+) "
                          r"core_cycles=(\d+) -> (\d+)", out)
        self.assertIsNotNone(match)
        skipped, saved, per_pass, before, after = (int(v) for v in match.groups())
        self.assertGreater(skipped, 0)
        self.assertGreater(saved, 0)
        self.assertEqual(saved, skipped * per_pass)
        self.assertEqual(before - after, saved)

    def test_loop_cost_is_independent_of_the_core(self):
        # The controller adds the same 5 * passes + 2 cycles on top of whatever the core takes.
        with tempfile.TemporaryDirectory() as tmp:
            out = simulate(Path(tmp), "tb_transformer_generate", self.FILES, {"RMS_OPC": 2})
        match = re.search(r"onchip_loop total_cycles=(\d+) core_cycles=(\d+) overhead=(\d+) passes=(\d+)", out)
        total, core, overhead, passes = (int(v) for v in match.groups())
        self.assertEqual(overhead, 5 * passes + 2)

    def test_hardware_contract_matches_reference_model(self):
        # N generated tokens take len(prompt) + N - 1 passes: the packed golden outputs are
        # the reference model's generated tokens, and the last token is never fed back.
        outputs = [int(v, 16) for v in (DEMO / "top/outputs.mem").read_text().split()]
        prompt = [int(v, 16) for v in (DEMO / "top/prompt.mem").read_text().split()]
        generated, _ = IntegerTransformer(DEMO / "model.json").generate(prompt, len(outputs) - len(prompt) + 1)
        self.assertEqual(outputs[len(prompt) - 1:], generated)
        for count in (1, 2):
            shorter, _ = IntegerTransformer(DEMO / "model.json").generate(prompt, count)
            self.assertEqual(shorter, generated[:count])

    def test_transformer_sim_on_chip_mode(self):
        with tempfile.TemporaryDirectory() as tmp:
            done = subprocess.run(
                [sys.executable, str(ROOT / "python/transformer_sim.py"),
                 "--model", str(DEMO / "model.json"), "--prompt", "1,7,3", "--forwards", "6",
                 "--context", "16", "--check-all-logits", "--on-chip-loop",
                 "--simulator", "icarus", "--output", str(Path(tmp) / "run")],
                cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertRegex(done.stdout, r"(?m)^PASS transformer_generate ")

    def test_on_chip_mode_rejects_layer_dump(self):
        done = subprocess.run(
            [sys.executable, str(ROOT / "python/transformer_sim.py"),
             "--model", str(DEMO / "model.json"), "--on-chip-loop", "--dump-layers",
             "--output", str(ROOT / "build/sim/unused_onchip_dump")],
            cwd=ROOT, capture_output=True, text=True)
        self.assertNotEqual(done.returncode, 0)
        self.assertIn("--on-chip-loop", done.stderr)


if __name__ == "__main__":
    unittest.main()
