#!/usr/bin/env python3

from __future__ import annotations
import json, shutil, subprocess, sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MEM = Path(__file__).resolve().parent / "mem_examples" / "tiny_stories_demo"
RTL = ["argmax_unit.sv", "attention_unit.sv", "matvec_stream.sv", "op_sequencer.sv", "rmsnorm_unit.sv", "transformer_top.sv"]
SIGNALS = ("clk", "rst_n", "start", "busy", "done", "cycle_count", "position", "logit_valid", "logit_index", "logit_data", "next_token", "dut.state", "dut.layer_index", "dut.phase", "dut.op_code", "dut.mv_busy", "dut.rms_busy")
def main():
    for tool in ("xvlog", "xelab", "xsim"):
        if not shutil.which(tool):
            raise SystemExit(f"{tool} not found; source Vivado's settings64.sh first.")
    config = json.loads((MEM / "run_config.json").read_text())
    with tempfile.TemporaryDirectory(prefix="transformer_submission_xsim_") as temp:
        work = Path(temp)
        project = work / "project"
        (project / "rtl").mkdir(parents=True)
        (project / "tb").mkdir()
        for filename in RTL:
            shutil.copy2(ROOT / "HDL Source codes" / "rtl" / filename, project / "rtl" / filename)
        shutil.copy2(ROOT / "HDL Source codes" / "tb" / "tb_transformer_top.sv", project / "tb" / "tb_transformer_top.sv")
        (work / "mem").symlink_to(MEM, target_is_directory=True)
        sources = [str(project / "rtl" / filename) for filename in RTL] + [str(project / "tb" / "tb_transformer_top.sv")]
        subprocess.run(["xvlog", "-sv", *sources], cwd=work, check=True)
        values = dict(config)
        values.pop("prompt_text", None); values.pop("prompt_ids", None); values.pop("generated_ids", None)
        values["MEM_DIR"] = '"mem/"'; values["EXP_FILE"] = '"mem/exp.mem"'
        generics = [part for key, value in values.items() for part in ("-generic_top", f"{key}={value}")]
        subprocess.run(["xelab", "tb_transformer_top", "-s", "tb_transformer_top_sim", "-timescale", "1ns/1ps", "-debug", "typical", *generics], cwd=work, check=True)
        wave = work / "capture_wave.tcl"
        wave.write_text("\n".join([f"log_wave /tb_transformer_top/{signal}" for signal in SIGNALS] + ["run all", "quit", ""]))
        result = subprocess.run(["xsim", "tb_transformer_top_sim", "-wdb", "tb_transformer_top_sim.wdb", "-tclbatch", wave.name], cwd=work, check=False, text=True, capture_output=True)
        sys.stdout.write(result.stdout + result.stderr)
        if result.returncode or "PASS transformer_top" not in result.stdout:
            raise SystemExit("Transformer Vivado simulation failed.")
        for filename in ("tb_transformer_top_sim.wdb", "capture_wave.tcl"):
            if (work / filename).is_file():
                shutil.copy2(work / filename, MEM / filename)
        print(f"Vivado waveform saved to {MEM / 'tb_transformer_top_sim.wdb'}")
        print(f"Hardware token trace: {MEM / 'hw_tokens.txt'}")
        print(f"Hardware layer/logit trace: {MEM / 'hw_layers.txt'}")
if __name__ == "__main__":
    main()
