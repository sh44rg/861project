#!/usr/bin/env python3
"""Out-of-context synthesis of each engine with Yosys (UltraScale+ cell library).

    python3 python/synth.py                 # default engine configurations
    python3 python/synth.py --mac 32x32 64x16

These are Yosys estimates for xcup (UltraScale+, the U250's family), used for
per-module resource numbers and the extrapolation in docs/RESULTS.md. Use
scripts/vivado_synth.tcl on the lab machine for the Vivado numbers in the report.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _parse(log: str, top: str) -> dict:
    """Cell counts from the flattened module's statistics block."""

    block = log[log.rfind(f"=== {top} ==="):]
    block = block[:block.find("=== design hierarchy")] if "=== design hierarchy" in block else block
    counts = {}
    for line in block.splitlines():
        match = re.match(r"^\s+(\d+)\s+(\$?[A-Za-z_]\w*)\s*$", line)
        if match:
            counts[match[2]] = counts.get(match[2], 0) + int(match[1])
    lut = sum(v for k, v in counts.items() if re.fullmatch(r"LUT\d", k)) + counts.get("INV", 0)
    lutram = sum(v for k, v in counts.items() if k.startswith("RAM") and "RAMB" not in k)
    ff = sum(v for k, v in counts.items() if re.fullmatch(r"FD\w+", k))
    return {
        "LUT": lut + lutram, "FF": ff, "DSP48E2": counts.get("DSP48E2", 0),
        "CARRY": counts.get("CARRY4", 0) + counts.get("CARRY8", 0),
        "BRAM36": counts.get("RAMB36E2", 0), "BRAM18": counts.get("RAMB18E2", 0),
        "cells": {k: v for k, v in counts.items() if k not in ("wires", "ports", "cells", "submodules")},
    }


def synthesise(top: str, files: list[str], params: dict) -> dict:
    chparam = " ".join(f"-set {k} {v}" for k, v in params.items())
    script = (
        f"read_verilog -sv -DSYNTHESIS {' '.join(files)}; "
        + (f"chparam {chparam} {top}; " if params else "")
        + f"synth_xilinx -family xcup -top {top} -flatten -noiopad; stat"
    )
    start = time.time()
    log = ROOT / "build" / "yosys" / f"yosys_{top}_{'_'.join(f'{k}{v}' for k, v in params.items())}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "w") as stream:
        result = subprocess.run(["yosys", "-p", script], cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
    text = log.read_text()
    if result.returncode != 0:
        raise SystemExit(text[-2000:])
    report = _parse(text, top)
    report.update(top=top, params=params, seconds=round(time.time() - start, 1))
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mac", nargs="*", default=["8x4", "16x8", "32x8", "32x16", "32x32", "64x16"],
                        help="LxP mac_engine configurations")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "synth_yosys.json",
                        help="JSON output path (default: results/synth_yosys.json)")
    parser.add_argument("--gpt", action="store_true",
                        help="synthesise the Tiny GPT modules instead (results/synth_gpt_yosys.json)")
    args = parser.parse_args()
    if args.gpt and args.output == ROOT / "results" / "synth_yosys.json":
        args.output = ROOT / "results" / "synth_gpt_yosys.json"
    tool_version = subprocess.run(["yosys", "-V"], cwd=ROOT, check=True,
                                  capture_output=True, text=True).stdout.split()[1]
    reports = []
    jobs = [("requant_relu", ["rtl/requant_relu.sv"], {}),
            ("pool_fuse", ["rtl/pool_fuse.sv"], {"P": 8}),
            ("pool_fuse", ["rtl/pool_fuse.sv"], {"P": 16}),
            ("pool_fuse", ["rtl/pool_fuse.sv"], {"P": 32})]
    # pool_engine uses SystemVerilog array ports that Yosys cannot parse; it is
    # covered by scripts/vivado_synth.tcl.
    if args.gpt:
        # stories260K geometry: dim 64, hidden 172, vocab 512, head dim 8
        jobs = []
        for lanes in (1, 4, 8, 16, 32, 64):
            jobs.append(("matvec_stream", ["rtl/matvec_stream.sv"],
                         {"MAX_IN": 172, "MAX_OUT": 512, "LANES": lanes, "WEIGHT_AW": 20, "EXTERNAL_X": 1}))
        # output rows per matvec cycle (G11): 64 lanes with 2 and 4 row slots
        for rows in (2, 4):
            jobs.append(("matvec_stream", ["rtl/matvec_stream.sv"],
                         {"MAX_IN": 172, "MAX_OUT": 512, "LANES": 64, "WEIGHT_AW": 20, "EXTERNAL_X": 1,
                          "ROWS": rows}))
        # prompt batching (G12): 4 rows, TOKENS prompt tokens through the same weights
        for tokens in (4, 8):
            jobs.append(("matvec_stream", ["rtl/matvec_stream.sv"],
                         {"MAX_IN": 172, "MAX_OUT": 512, "LANES": 64, "WEIGHT_AW": 20, "EXTERNAL_X": 1,
                          "ROWS": 4, "TOKENS": tokens}))
        jobs.append(("rmsnorm_unit", ["rtl/rmsnorm_unit.sv"], {"DIM": 64, "EXTERNAL_X": 1}))
        for context in (16, 32, 64):
            jobs.append(("attention_unit", ["rtl/attention_unit.sv"],
                         {"HEAD_DIM": 8, "MAX_CONTEXT": context, "SCORE_DIVISOR": 32}))
        jobs.append(("argmax_unit", ["rtl/argmax_unit.sv"], {"INDEX_WIDTH": 16}))
        jobs.append(("argmax_unit", ["rtl/argmax_unit.sv"], {"INDEX_WIDTH": 16, "WIDTH": 4}))
        jobs.append(("op_sequencer", ["rtl/op_sequencer.sv"], {"N_LAYERS": 5}))
        # on-chip generation loop: the context-16 build used above, and the full 512-token context
        for seq in (16, 512):
            jobs.append(("generate_ctrl", ["rtl/generate_ctrl.sv"],
                         {"SEQ": seq, "VOCAB": 512, "PROMPT_DEPTH": seq}))
        jobs.append(("generate_ctrl", ["rtl/generate_ctrl.sv"],
                     {"SEQ": 16, "VOCAB": 512, "PROMPT_DEPTH": 16, "BATCH": 8}))
        args.mac = []
    for config in args.mac:
        lanes, par = (int(v) for v in config.split("x"))
        jobs.append(("mac_engine", ["rtl/requant_relu.sv", "rtl/mac_engine.sv"], {"L": lanes, "P": par}))
    for top, files, params in jobs:
        report = synthesise(top, files, params)
        report["tool_version"] = tool_version
        reports.append(report)
        print(f"{top:12} {json.dumps(params):22} LUT {report['LUT']:7d}  FF {report['FF']:7d}  "
              f"DSP {report['DSP48E2']:5d}  CARRY {report['CARRY']:5d}  ({report['seconds']}s)", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(reports, indent=2) + "\n")


if __name__ == "__main__":
    main()
