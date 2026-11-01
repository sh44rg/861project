import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

import regress
import sim
import sweep
import demo


PASS_LOG = "layer 0: 2/2 INT8 values match the PyTorch reference, 10 cycles\nPASS cnn_accel class=1 label=1 cycles=10\n"


class SimulationTests(unittest.TestCase):
    def test_custom_demo_output_path(self):
        self.assertEqual(demo._display_path(Path("build/custom")), "build/custom")
        self.assertEqual(demo._display_path(ROOT / "build/custom"), "build/custom")
        outside = Path(tempfile.gettempdir()) / "other-output"
        # macOS resolves /tmp through a symlink, so compare against the resolved path
        self.assertEqual(demo._display_path(outside), str(outside.resolve()))

    def test_process_result_checks_all_expected_layers(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            process = subprocess.CompletedProcess([], 0, PASS_LOG, "")
            for expected in ([{"out_size": 2}, {"out_size": 2}], [{"out_size": 3}]):
                (directory / "reference.json").write_text(json.dumps({"prediction": 1, "layers": expected}))
                self.assertFalse(sim._result(directory, process)["passed"])

    def test_failed_process_cannot_report_pass(self):
        for run, builder in ((sim.run_icarus, "build"), (sim.run_verilator, "build_verilator")):
            with self.subTest(simulator=run.__name__), tempfile.TemporaryDirectory() as tmp, \
                    patch.object(sim, builder, return_value=Path("binary")), \
                    patch.object(sim.subprocess, "run", return_value=subprocess.CompletedProcess([], 1, PASS_LOG, "")):
                directory = Path(tmp)
                (directory / "reference.json").write_text(json.dumps({"prediction": 1, "layers": [{"out_size": 2}]}))
                self.assertFalse(run(directory)["passed"])

    def test_inconsistent_or_incomplete_log_is_not_a_pass(self):
        for log in (PASS_LOG.replace("2/2", "1/2"), PASS_LOG.splitlines()[1],
                    PASS_LOG + "FATAL: simulator error\n", PASS_LOG.replace("layer 0", "layer 1")):
            with self.subTest(log=log):
                self.assertFalse(sim.parse(log)["passed"])
        self.assertTrue(sim.parse(PASS_LOG)["passed"])

    def test_sweep_rejects_incorrect_output_even_with_correct_cycles(self):
        summary = {"layers": [{"cycles_model": 1, "type": 0}],
                   "params": {"FM_DEPTH": 1024, "W_ROWS": 1}}
        with patch.object(sweep.accel_compile, "compile_image", return_value=summary), \
                patch.object(sweep.sim, "run", return_value={"passed": False, "cycles": 10, "log": "FAIL"}):
            with self.assertRaises((RuntimeError, SystemExit)):
                sweep.measure("mlp", 0, "regression", {"lanes": 1, "par": 1}, 100)

    def test_random_regression_honors_selected_simulator(self):
        summary = {"spec": {"input": [1, 4, 4], "layers": [
            {"k": 1, "stride": 1, "pad": 0, "out": 1, "pool": None}]}}
        with patch.object(regress.accel_compile, "compile_random", return_value=summary), \
                patch.object(regress.sim, "run", return_value={"passed": True}) as run:
            regress._random_job((1, 0, "icarus"))
            self.assertEqual(run.call_args.args[1], "icarus")


class PackagingTests(unittest.TestCase):
    def test_relative_archive_path_is_relative_to_caller(self):
        with tempfile.TemporaryDirectory() as tmp:
            caller = Path(tmp)
            project = caller / "project with spaces"
            (project / "scripts").mkdir(parents=True)
            script = project / "scripts/package.sh"
            shutil.copyfile(ROOT / "scripts/package.sh", script)
            binaries = caller / "bin"
            binaries.mkdir()
            compiler = binaries / "compile-stub"
            compiler.write_text(f"#!{sys.executable}\n" +
                "import sys\nfrom pathlib import Path\n"
                "out=Path(sys.argv[sys.argv.index('--output')+1])\n"
                "out.mkdir(parents=True, exist_ok=True)\n(out/'image.mem').write_text('00\\n')\n")
            compiler.chmod(0o755)
            zipper = binaries / "zip"
            zipper.write_text(f"#!{sys.executable}\n" +
                "import sys, zipfile\nfrom pathlib import Path\n"
                "with zipfile.ZipFile(sys.argv[2], 'w') as archive:\n"
                " for path in Path(sys.argv[3]).rglob('*'):\n"
                "  if path.is_file(): archive.write(path, str(path))\n")
            zipper.chmod(0o755)
            env = dict(os.environ, PYTHON=str(compiler), PATH=str(binaries) + os.pathsep + os.environ["PATH"])
            result = subprocess.run(["bash", str(script), "artifacts/submission.zip"],
                                    cwd=caller, env=env, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            with zipfile.ZipFile(caller / "artifacts/submission.zip") as archive:
                self.assertIn("861project/mem_examples/mlp/image.mem", archive.namelist())
            # Repackaging into the source tree must not bundle the previous zip.
            output = project / "submission.zip"
            output.write_bytes(b"previous archive")
            result = subprocess.run(["bash", str(script), "project with spaces/submission.zip"],
                                    cwd=caller, env=env, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            with zipfile.ZipFile(output) as archive:
                self.assertNotIn("861project/submission.zip", archive.namelist())


@unittest.skipUnless(shutil.which("tclsh"), "requires Tcl")
class VivadoConfigurationTests(unittest.TestCase):
    def test_project_uses_compiled_parameters_for_both_filesets(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = Path(tmp) / "project with spaces"
            (project / "scripts").mkdir(parents=True)
            memories = project / "build/run"
            memories.mkdir(parents=True)
            (memories / "desc.mem").write_text("00000000\n")
            (memories / "params.tcl").write_text("set accel_generics {L=7 P=3 W_ROWS=99 RW=21}\n")
            script = project / "scripts/create_vivado_project.tcl"
            shutil.copyfile(ROOT / "scripts/create_vivado_project.tcl", script)
            harness = """
proc create_project {args} {}
proc add_files {args} {}
proc update_compile_order {args} {}
proc get_filesets {name} {return $name}
proc current_project {} {return test_project}
proc get_property {args} {return test_part}
proc set_property {name value target} {
    if {$name eq "generic"} {puts "GENERICS $target $value"}
}
set argv {build/vivado}
if {[catch {source $env(SOURCE_SCRIPT)} message]} {puts stderr $message; exit 1}
"""
            result = subprocess.run(["tclsh"], input=harness, text=True, capture_output=True,
                                    env=dict(os.environ, SOURCE_SCRIPT=str(script)))
            self.assertEqual(result.returncode, 0, result.stderr)
            for fileset in ("sources_1", "sim_1"):
                self.assertIn(f"GENERICS {fileset} L=7 P=3 W_ROWS=99 RW=21", result.stdout)


if __name__ == "__main__":
    unittest.main()
