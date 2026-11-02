#!/usr/bin/env python3

from __future__ import annotations
import argparse, json, shutil, subprocess, sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL_NAME = "alexnet"
MODEL_DIR = Path(__file__).resolve().parent / "mem_examples" / MODEL_NAME
RTL_NAMES = ["requant_relu.sv", "mac_engine.sv", "pool_fuse.sv", "pool_engine.sv", "feature_ram_replica.sv", "cnn_accel.sv"]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sim", choices=("icarus", "xsim"), default="icarus")
    args = parser.parse_args()
    if args.sim == "icarus":
        if not shutil.which("iverilog") or not shutil.which("vvp"):
            raise SystemExit("Install Icarus Verilog (iverilog and vvp) first.")
        reference = json.loads((MODEL_DIR / "reference.json").read_text())
        params = reference["params"]
        relative_mem = MODEL_DIR.relative_to(ROOT).as_posix() + "/"
        with tempfile.TemporaryDirectory(prefix="cnn_submission_") as temp:
            binary = Path(temp) / "cnn.vvp"
            command = ["iverilog", "-g2012", "-s", "tb_cnn_accel", "-o", str(binary)]
            command.extend(f"-Ptb_cnn_accel.{key}={value}" for key, value in params.items())
            command.append(f'-Ptb_cnn_accel.MEM_DIR="{relative_mem}"')
            command.extend(str(ROOT / "HDL Source codes" / "rtl" / name) for name in RTL_NAMES)
            command.append(str(ROOT / "HDL Source codes" / "tb" / "tb_cnn_accel.sv"))
            subprocess.run(command, cwd=ROOT, check=True)
            subprocess.run(["vvp", "-n", str(binary)], cwd=ROOT, check=True)
        return

    for tool in ("xvlog", "xelab", "xsim"):
        if not shutil.which(tool):
            raise SystemExit(f"{tool} not found; source Vivado's settings64.sh first.")
    reference = json.loads((MODEL_DIR / "reference.json").read_text())
    params = reference["params"]
    with tempfile.TemporaryDirectory(prefix="cnn_submission_xsim_") as temp:
        work = Path(temp)
        source = work / "source"
        (source / "rtl").mkdir(parents=True)
        (source / "tb").mkdir()
        for name in RTL_NAMES:
            shutil.copy2(ROOT / "HDL Source codes" / "rtl" / name, source / "rtl" / name)
        shutil.copy2(ROOT / "HDL Source codes" / "tb" / "tb_cnn_accel.sv", source / "tb" / "tb_cnn_accel.sv")
        for item in MODEL_DIR.iterdir():
            if item.is_file():
                shutil.copy2(item, work / item.name)
        sources = [str(source / "rtl" / name) for name in RTL_NAMES] + [str(source / "tb" / "tb_cnn_accel.sv")]
        subprocess.run(["xvlog", "-sv", "-d", "FLAT_MEM", *sources], cwd=work, check=True)
        generics = [part for key, value in params.items() for part in ("-generic_top", f"{key}={value}")]
        subprocess.run(["xelab", "tb_cnn_accel", "-s", "tb_cnn_accel_sim", "-timescale", "1ns/1ps", "-debug", "typical", *generics], cwd=work, check=True)
        wave = work / "capture_wave.tcl"
        wave.write_text("\n".join([f"log_wave /tb_cnn_accel/{signal}" for signal in ("clk", "rst_n", "start", "busy", "done", "layer_done", "layer_index", "cycle_count", "class_valid", "class_index", "dut/state", "dut/li", "dut/mac/out_valid", "dut/mac/out_data")] + ["run all", "quit", ""]))
        result = subprocess.run(["xsim", "tb_cnn_accel_sim", "-wdb", "tb_cnn_accel_sim.wdb", "-tclbatch", wave.name], cwd=work, text=True, capture_output=True)
        sys.stdout.write(result.stdout + result.stderr)
        if result.returncode or "PASS cnn_accel" not in result.stdout:
            raise SystemExit("CNN Vivado simulation failed.")
        for output in ("tb_cnn_accel_sim.wdb", "capture_wave.tcl", "hw_logits.txt", "hw_penultimate.txt"):
            if (work / output).is_file():
                shutil.copy2(work / output, MODEL_DIR / output)
        print(f"Vivado waveform saved to {MODEL_DIR / 'tb_cnn_accel_sim.wdb'}")

if __name__ == "__main__":
    main()
