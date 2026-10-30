#!/usr/bin/env python3
"""Pack a one-token Transformer case and run its RTL with Verilator."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RTL = [
    "rtl/matvec_stream.sv",
    "rtl/rope_stream.sv",
    "rtl/rmsnorm_unit.sv",
    "rtl/attention_unit.sv",
    "rtl/argmax_unit.sv",
    "rtl/op_sequencer.sv",
    "rtl/transformer_top.sv",
    "tb/tb_transformer_top.sv",
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True, help="export model.json")
    parser.add_argument("--token", type=int, default=1)
    parser.add_argument("--cache-bits", type=int, choices=(4, 8), default=8)
    parser.add_argument("--context", type=int, default=16,
                        help="simulation context cap; position-zero run is context independent")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    meta = json.loads(args.model.read_text())
    cfg = meta["config"]
    lanes = int(meta["memory"]["lanes"])
    if not 1 <= lanes <= 4:
        parser.error("export must use 1..4 lanes")
    if not 1 <= args.context <= int(cfg["seq_len"]):
        parser.error("context must fit the exported checkpoint")

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    subprocess.run([
        sys.executable, str(ROOT / "python/pack_transformer.py"),
        "--model", str(args.model.resolve()), "--output", str(output),
        "--tokens", str(args.token), "--forwards", "1",
        "--cache-bits", str(args.cache_bits),
        "--context", str(args.context),
    ], check=True, cwd=ROOT)

    params = {
        "DIM": cfg["dim"], "HIDDEN": cfg["hidden_dim"],
        "N_LAYERS": cfg["n_layers"], "N_HEADS": cfg["n_heads"],
        "N_KV_HEADS": cfg["n_kv_heads"], "VOCAB": cfg["vocab_size"],
        "SEQ": args.context, "LANES": lanes, "CACHE_BITS": args.cache_bits,
        "TIMEOUT_CYCLES": 1000000,
        "N_PROMPT": 1, "N_FORWARD": 1,
        "MEM_DIR": f'"{output}/"',
        "EXP_FILE": f'"{ROOT}/build/vectors/attention_exp.mem"',
    }
    work = ROOT / "build" / "verilator" / f"transformer_{output.name}"
    work.mkdir(parents=True, exist_ok=True)
    command = [
        "verilator", "--binary", "--timing", "-j", "0", "-O3",
        "--top-module", "tb_transformer_top", "-Wno-fatal", "-Wno-lint",
        "-Wno-style", "--Mdir", str(work), "-o", "transformer_sim",
    ]
    command.extend(f"-G{name}={value}" for name, value in params.items())
    command.extend(str(ROOT / name) for name in RTL)
    subprocess.run(command, check=True, cwd=ROOT)
    subprocess.run([str(work / "transformer_sim")], check=True, cwd=ROOT)


if __name__ == "__main__":
    main()
