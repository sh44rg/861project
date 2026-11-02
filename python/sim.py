#!/usr/bin/env python3
"""Build and run the tb_cnn_accel behavioural simulation for a compiled directory.

    python3 python/sim.py build/run                  # Verilator if installed, else Icarus
    python3 python/sim.py build/run --sim icarus     # force Icarus Verilog
    python3 python/sim.py build/run --xsim           # Vivado xsim

The simulator is elaborated once per parameter set and reused for every input
compiled into the same directory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RTL = ["rtl/requant_relu.sv", "rtl/mac_engine.sv", "rtl/pool_fuse.sv",
       "rtl/pool_engine.sv", "rtl/feature_ram_replica.sv", "rtl/cnn_accel.sv"]
BENCH = "tb/tb_cnn_accel.sv"


def _params(directory: Path) -> dict:
    return json.loads((directory / "reference.json").read_text())["params"]


def _mem_dir(directory: Path) -> str:
    resolved = directory.resolve()
    try:
        return str(resolved.relative_to(ROOT)) + "/"
    except ValueError:
        return str(resolved) + "/"


def build(directory: Path) -> Path:
    params = _params(directory)
    mem_dir = _mem_dir(directory)
    key = hashlib.sha1(json.dumps([params, mem_dir]).encode()).hexdigest()[:12]
    sim_dir = ROOT / "build" / "sim"
    sim_dir.mkdir(parents=True, exist_ok=True)
    vvp = sim_dir / f"accel_{key}.vvp"
    sources = [ROOT / path for path in RTL + [BENCH]]
    if vvp.exists() and all(vvp.stat().st_mtime > src.stat().st_mtime for src in sources):
        return vvp
    command = ["iverilog", "-g2012", "-o", str(vvp)]
    command += [f"-Ptb_cnn_accel.{name}={value}" for name, value in params.items()]
    command += [f'-Ptb_cnn_accel.MEM_DIR="{mem_dir}"']
    command += [str(src) for src in sources]
    subprocess.run(command, check=True, cwd=ROOT)
    return vvp


LAYER = re.compile(r"layer (\d+): (\d+)/(\d+) INT8 values match the PyTorch reference, (\d+) cycles")
PASS = re.compile(r"PASS cnn_accel class=(\d+) label=(-?\d+) cycles=(\d+)")


def parse(log: str, returncode: int = 0) -> dict:
    layers = [
        {"layer": int(m[0]), "match": int(m[1]), "count": int(m[2]), "cycles": int(m[3])}
        for m in LAYER.findall(log)
    ]
    found = PASS.search(log)
    layers_ok = bool(layers) and all(
        item["layer"] == index and item["match"] == item["count"] and item["count"] > 0
        for index, item in enumerate(layers)
    )
    return {
        "passed": returncode == 0 and found is not None and layers_ok
                  and re.search(r"\b(?:FAIL|FATAL|ERROR)\b|%Error", log, re.IGNORECASE) is None,
        "returncode": returncode,
        "class": int(found[1]) if found else None,
        "cycles": int(found[3]) if found else None,
        "layers": layers,
        "log": log,
    }


def build_verilator(directory: Path) -> Path:
    """Compile the same RTL and bench with Verilator (about 100x faster than Icarus)."""

    params = _params(directory)
    mem_dir = _mem_dir(directory)
    key = hashlib.sha1(json.dumps([params, mem_dir]).encode()).hexdigest()[:12]
    work = Path(tempfile.gettempdir()) / "cnn_accel_verilator" / key
    binary = work / "Vtb_cnn_accel"
    sources = [ROOT / path for path in RTL + [BENCH]]
    if binary.exists() and all(binary.stat().st_mtime > src.stat().st_mtime for src in sources):
        return binary
    work.mkdir(parents=True, exist_ok=True)
    command = ["verilator", "--binary", "--timing", "-j", "0", "-O3", "--x-assign", "fast",
               "--top-module", "tb_cnn_accel", "-Wno-fatal", "-Wno-lint", "-Wno-style",
               "--Mdir", str(work), "-o", "Vtb_cnn_accel"]
    command += [f"-G{name}={value}" for name, value in params.items()]
    command += [f'-GMEM_DIR="{mem_dir}"']
    command += [str(src) for src in sources]
    subprocess.run(command, check=True, cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return binary


def run_verilator(directory: Path) -> dict:
    binary = build_verilator(directory)
    result = subprocess.run([str(binary)], cwd=ROOT, capture_output=True, text=True)
    return _result(directory, result)


def run(directory: Path, simulator: str = "auto") -> dict:
    """auto: Verilator when installed, otherwise Icarus Verilog."""

    if simulator not in ("auto", "icarus", "verilator", "xsim"):
        raise ValueError(f"unknown simulator {simulator}")
    if simulator == "xsim":
        return run_xsim(directory)
    if simulator == "verilator" or (simulator == "auto" and shutil.which("verilator")):
        return run_verilator(directory)
    return run_icarus(directory)


def run_icarus(directory: Path) -> dict:
    vvp = build(directory)
    result = subprocess.run(["vvp", "-n", str(vvp)], cwd=ROOT, capture_output=True, text=True)
    return _result(directory, result)


def _result(directory: Path, process: subprocess.CompletedProcess) -> dict:
    result = parse(process.stdout + process.stderr, process.returncode)
    reference = json.loads((directory / "reference.json").read_text())
    expected = reference["layers"]
    result["passed"] = bool(result["passed"] and result["class"] == reference["prediction"]
                            and len(result["layers"]) == len(expected)
                            and all(item["count"] == layer["out_size"]
                                    for item, layer in zip(result["layers"], expected)))
    return result


def run_xsim(directory: Path) -> dict:
    """Vivado behavioural simulation (xvlog/xelab/xsim) run inside the compiled directory.

    FLAT_MEM makes the RTL open bare file names, so no string generic is needed;
    only the numeric memory sizes are passed with -generic_top.
    """

    for tool in ("xvlog", "xelab", "xsim"):
        if shutil.which(tool) is None:
            raise SystemExit(f"{tool} not found: source Vivado's settings64.sh first")
    params = _params(directory)
    cwd = directory.resolve()
    sources = [str(ROOT / p) for p in RTL + [BENCH]]
    subprocess.run(["xvlog", "-sv", "-d", "FLAT_MEM", *sources], cwd=cwd, check=True,
                   stdout=subprocess.DEVNULL)
    generics = []
    for name, value in params.items():
        generics += ["-generic_top", f"{name}={value}"]
    subprocess.run(["xelab", "tb_cnn_accel", "-s", "tb_cnn_accel_sim", "-timescale", "1ns/1ps",
                    "-debug", "typical", *generics], cwd=cwd, check=True, stdout=subprocess.DEVNULL)
    observed = (
        "clk", "rst_n", "start", "busy", "done", "layer_done", "layer_index",
        "cycle_count", "class_valid", "class_index", "dut/state", "dut/li",
        "dut/mac/issuing", "dut/mac/g", "dut/mac/out_valid", "dut/mac/out_data",
        "dut/fuse_we",
    )
    wave_script = cwd / "capture_wave.tcl"
    wave_script.write_text("\n".join(
        [f"log_wave /tb_cnn_accel/{signal}" for signal in observed] + ["run all", "quit", ""]
    ))
    waveform = "tb_cnn_accel_sim.wdb"
    result = subprocess.run(["xsim", "tb_cnn_accel_sim", "-wdb", waveform,
                             "-tclbatch", str(wave_script)],
                            cwd=cwd, capture_output=True, text=True)
    parsed = _result(directory, result)
    if parsed["passed"] and (cwd / waveform).is_file():
        print(f"Vivado waveform saved to {cwd / waveform}")
    return parsed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path, nargs="?", default=ROOT / "build" / "run")
    parser.add_argument("--sim", choices=("auto", "icarus", "verilator", "xsim"), default="auto",
                        help="auto = Verilator if installed, else Icarus")
    parser.add_argument("--xsim", action="store_true", help="same as --sim xsim")
    args = parser.parse_args()
    result = run(args.directory, "xsim" if args.xsim else args.sim)
    print(result["log"].rstrip())
    sys.exit(0 if result["passed"] else 1)


if __name__ == "__main__":
    main()

