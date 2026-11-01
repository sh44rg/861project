#!/usr/bin/env python3
"""Pack a Transformer test case and run its RTL (Verilator, or Icarus Verilog).

Single token (the original behaviour):
    python3 python/transformer_sim.py --model build/gpt/stories260k/model.json --output build/gpt/run

Prompt plus generated tokens, every logit vector of every step checked:
    python3 python/transformer_sim.py --model ... --prompt 1,403,407 --forwards 24 \
        --check-all-logits --dump-layers --output build/gpt/run

The reference (python/ref_int.py) decides what the hardware must produce; the
testbench fails unless every generated token (and, with --check-all-logits, every
INT8 logit of every step) matches it.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RTL = [
    "rtl/matvec_stream.sv",
    "rtl/rmsnorm_unit.sv",
    "rtl/attention_unit.sv",
    "rtl/argmax_unit.sv",
    "rtl/op_sequencer.sv",
    "rtl/transformer_top.sv",
    "tb/tb_transformer_top.sv",
]


def build_params(meta: dict, output: Path, prompt: list[int], forwards: int, context: int,
                 cache_bits: int, check_all: bool, dump_layers: bool, profile: bool = False,
                 rms_opc: int = 1) -> dict:
    cfg = meta["config"]
    lanes = int(meta["memory"]["lanes"])
    top = json.loads((output / "top_params.json").read_text())
    return {
        "DIM": cfg["dim"], "HIDDEN": cfg["hidden_dim"],
        "N_LAYERS": cfg["n_layers"], "N_HEADS": cfg["n_heads"],
        "N_KV_HEADS": cfg["n_kv_heads"], "VOCAB": cfg["vocab_size"],
        "SEQ": context, "LANES": lanes, "CACHE_BITS": cache_bits,
        "NORM_SCALE": top["NORM_SCALE"], "SCORE_DIV": top["SCORE_DIV"],
        "SILU_SHIFT": top["SILU_SHIFT"],
        "CHECK_ALL_LOGITS": int(check_all), "DUMP_LAYERS": int(dump_layers),
        "PROFILE": int(profile), "RMS_OPC": rms_opc,
        "TIMEOUT_CYCLES": 2_000_000_000,
        "N_PROMPT": len(prompt), "N_FORWARD": forwards,
        "MEM_DIR": f'"{output}/"',
        "EXP_FILE": f'"{output}/exp.mem"',
    }


def run_verilator(params: dict, output: Path) -> str:
    work = ROOT / "build" / "verilator" / f"transformer_{output.name}"
    work.mkdir(parents=True, exist_ok=True)
    command = [
        "verilator", "--binary", "--timing", "-j", "0", "-O3",
        "--top-module", "tb_transformer_top", "-Wno-fatal", "-Wno-lint",
        "-Wno-style", "--Mdir", str(work), "-o", "transformer_sim",
    ]
    command.extend(f"-G{name}={value}" for name, value in params.items())
    command.extend(str(ROOT / name) for name in RTL)
    subprocess.run(command, check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
    return run_binary([str(work / "transformer_sim")])


def run_icarus(params: dict, output: Path) -> str:
    binary = ROOT / "build" / "sim" / f"transformer_{output.name}.vvp"
    binary.parent.mkdir(parents=True, exist_ok=True)
    command = ["iverilog", "-g2012", "-s", "tb_transformer_top", "-o", str(binary)]
    command.extend(f"-Ptb_transformer_top.{name}={value}" for name, value in params.items())
    command.extend(str(ROOT / name) for name in RTL)
    subprocess.run(command, check=True, cwd=ROOT)
    return run_binary(["vvp", "-n", str(binary)])


def run_binary(command: list[str]) -> str:
    process = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
    sys.stdout.write(process.stdout)
    if process.returncode != 0:
        sys.stderr.write(process.stderr)
        raise SystemExit(f"simulation failed with exit code {process.returncode}")
    if not re.search(r"^PASS transformer_top", process.stdout, re.MULTILINE):
        raise SystemExit("simulation finished without a PASS marker")
    return process.stdout


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True, help="export model.json")
    parser.add_argument("--token", type=int, default=1, help="single prompt token (default 1)")
    parser.add_argument("--prompt", help="comma-separated prompt token ids (overrides --token)")
    parser.add_argument("--forwards", type=int, default=1,
                        help="total forward passes: prompt tokens plus generated ones")
    parser.add_argument("--cache-bits", type=int, choices=(4, 8), default=8)
    parser.add_argument("--context", type=int,
                        help="simulation context cap (default: max(16, forwards))")
    parser.add_argument("--check-all-logits", action="store_true")
    parser.add_argument("--dump-layers", action="store_true",
                        help="write hw_layers.txt: last two layers and logits per step")
    parser.add_argument("--rms-opc", type=int, default=8,
                        help="RMSNorm elements per cycle (falls back to 1 if it does not divide dim)")
    parser.add_argument("--profile", action="store_true", help="print cycles spent per sequencer op")
    parser.add_argument("--simulator", choices=("auto", "verilator", "icarus"), default="auto")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    meta = json.loads(args.model.read_text())
    cfg = meta["config"]
    lanes = int(meta["memory"]["lanes"])
    if not 1 <= lanes <= 64:
        parser.error("export must use 1..64 lanes")
    prompt = [int(v) for v in args.prompt.split(",") if v] if args.prompt else [args.token]
    if args.forwards < len(prompt):
        parser.error("--forwards must cover the prompt")
    context = args.context or max(16, args.forwards)
    if context < args.forwards:
        parser.error("--context must hold every forward pass")
    if context > int(cfg["seq_len"]):
        parser.error("context must fit the exported checkpoint")

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    subprocess.run([
        sys.executable, str(ROOT / "python/pack_transformer.py"),
        "--model", str(args.model.resolve()), "--output", str(output),
        "--tokens", ",".join(map(str, prompt)), "--forwards", str(args.forwards),
        "--cache-bits", str(args.cache_bits), "--context", str(context),
    ], check=True, cwd=ROOT)

    params = build_params(meta, output, prompt, args.forwards, context, args.cache_bits,
                          args.check_all_logits, args.dump_layers, args.profile,
                          args.rms_opc if cfg["dim"] % args.rms_opc == 0 else 1)
    simulator = args.simulator
    if simulator == "auto":
        simulator = "verilator" if shutil.which("verilator") else "icarus"
    (run_verilator if simulator == "verilator" else run_icarus)(params, output)


if __name__ == "__main__":
    main()
