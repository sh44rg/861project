#!/usr/bin/env python3
"""Pack a Transformer test case and run its RTL (Verilator, or Icarus Verilog).

Single token (the original behaviour):
    python3 python/transformer_sim.py --model build/gpt/stories260k/model.json --output build/gpt/run

Prompt plus generated tokens, every logit vector of every step checked:
    python3 python/transformer_sim.py --model ... --prompt 1,403,407 --forwards 24 \
        --check-all-logits --dump-layers --output build/gpt/run

Same request, but the token loop runs on chip (rtl/transformer_generate_top.sv):
the testbench writes the prompt buffer, pulses start once and reads the generated
tokens back. Every token, every logit, restart / EOS / rejected-request cases are
checked, and the loop overhead is reported:
    python3 python/transformer_sim.py --model ... --prompt 1,403,407 --forwards 24 \
        --check-all-logits --on-chip-loop --output build/gpt/run_onchip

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
sys.path.insert(0, str(ROOT / "python"))
from pack_transformer import check_rows  # noqa: E402

CORE_RTL = [
    "rtl/matvec_stream.sv",
    "rtl/rmsnorm_unit.sv",
    "rtl/attention_unit.sv",
    "rtl/argmax_unit.sv",
    "rtl/op_sequencer.sv",
    "rtl/transformer_top.sv",
]
RTL = CORE_RTL + ["tb/tb_transformer_top.sv"]
ONCHIP_RTL = CORE_RTL + [
    "rtl/generate_ctrl.sv",
    "rtl/transformer_generate_top.sv",
    "tb/tb_transformer_generate.sv",
]
# Parameters of tb_transformer_generate (it has no layer dump or op profile).
ONCHIP_PARAMS = {
    "DIM", "HIDDEN", "N_LAYERS", "N_HEADS", "N_KV_HEADS", "VOCAB", "SEQ", "LANES",
    "CACHE_BITS", "NORM_SCALE", "SCORE_DIV", "SILU_SHIFT", "RMS_OPC", "ROWS", "BATCH", "CHECK_ALL_LOGITS",
    "TIMEOUT_CYCLES", "N_PROMPT", "N_FORWARD", "MEM_DIR", "EXP_FILE",
}


def build_params(meta: dict, output: Path, prompt: list[int], forwards: int, context: int,
                 cache_bits: int, check_all: bool, dump_layers: bool, profile: bool = False,
                 rms_opc: int = 1, rows: int = 1, batch: int = 1) -> dict:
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
        "PROFILE": int(profile), "RMS_OPC": rms_opc, "ROWS": rows, "BATCH": batch,
        "TIMEOUT_CYCLES": 2_000_000_000,
        "N_PROMPT": len(prompt), "N_FORWARD": forwards,
        "MEM_DIR": f'"{output}/"',
        "EXP_FILE": f'"{output}/exp.mem"',
    }


def _target(on_chip: bool) -> tuple[str, list[str], str, str]:
    """(testbench top, RTL files, PASS marker, build-name prefix)"""
    if on_chip:
        return "tb_transformer_generate", ONCHIP_RTL, "PASS transformer_generate", "transformer_generate"
    return "tb_transformer_top", RTL, "PASS transformer_top", "transformer"


def run_verilator(params: dict, output: Path, on_chip: bool = False) -> str:
    top, files, marker, prefix = _target(on_chip)
    work = ROOT / "build" / "verilator" / f"{prefix}_{output.name}"
    work.mkdir(parents=True, exist_ok=True)
    command = [
        "verilator", "--binary", "--timing", "-j", "0", "-O3",
        "--top-module", top, "-Wno-fatal", "-Wno-lint",
        "-Wno-style", "--Mdir", str(work), "-o", "transformer_sim",
    ]
    command.extend(f"-G{name}={value}" for name, value in params.items())
    command.extend(str(ROOT / name) for name in files)
    subprocess.run(command, check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
    return run_binary([str(work / "transformer_sim")], marker)


def run_icarus(params: dict, output: Path, on_chip: bool = False) -> str:
    top, files, marker, prefix = _target(on_chip)
    binary = ROOT / "build" / "sim" / f"{prefix}_{output.name}.vvp"
    binary.parent.mkdir(parents=True, exist_ok=True)
    command = ["iverilog", "-g2012", "-s", top, "-o", str(binary)]
    command.extend(f"-P{top}.{name}={value}" for name, value in params.items())
    command.extend(str(ROOT / name) for name in files)
    subprocess.run(command, check=True, cwd=ROOT)
    return run_binary(["vvp", "-n", str(binary)], marker)


def run_binary(command: list[str], marker: str = "PASS transformer_top") -> str:
    process = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
    sys.stdout.write(process.stdout)
    if process.returncode != 0:
        sys.stderr.write(process.stderr)
        raise SystemExit(f"simulation failed with exit code {process.returncode}")
    if not re.search(f"^{re.escape(marker)}", process.stdout, re.MULTILINE):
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
    parser.add_argument("--rows", type=int, default=1,
                        help="output rows computed per matvec cycle (1 or even, must divide DIM, KV dim, "
                             "hidden dim and vocabulary); the weight banks are packed for it")
    parser.add_argument("--batch", type=int, default=1,
                        help="prompt tokens carried through the layers together (BATCH > 1 needs --rows >= 2 and "
                             "--on-chip-loop with the classifier skip to use it; without them it only widens the datapath)")
    parser.add_argument("--profile", action="store_true", help="print cycles spent per sequencer op")
    parser.add_argument("--on-chip-loop", action="store_true",
                        help="simulate rtl/transformer_generate_top.sv: the prompt buffer and the token "
                             "loop are on chip, the testbench issues one start per request")
    parser.add_argument("--simulator", choices=("auto", "verilator", "icarus"), default="auto")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    meta = json.loads(args.model.read_text())
    cfg = meta["config"]
    lanes = int(meta["memory"]["lanes"])
    if not 1 <= lanes <= 64:
        parser.error("export must use 1..64 lanes")
    if args.on_chip_loop and (args.dump_layers or args.profile):
        parser.error("--dump-layers and --profile are only available without --on-chip-loop")
    prompt = [int(v) for v in args.prompt.split(",") if v] if args.prompt else [args.token]
    if args.forwards < len(prompt):
        parser.error("--forwards must cover the prompt")
    context = args.context or max(16, args.forwards)
    if context < args.forwards:
        parser.error("--context must hold every forward pass")
    if context > int(cfg["seq_len"]):
        parser.error("context must fit the exported checkpoint")

    try:
        check_rows(cfg, args.rows)
    except ValueError as exc:
        parser.error(str(exc))
    if args.batch < 1 or args.batch > 255 or (args.batch > 1 and args.rows < 2):
        parser.error("--batch must be 1..255 and needs --rows >= 2 when above 1")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    subprocess.run([
        sys.executable, str(ROOT / "python/pack_transformer.py"),
        "--model", str(args.model.resolve()), "--output", str(output),
        "--tokens", ",".join(map(str, prompt)), "--forwards", str(args.forwards),
        "--cache-bits", str(args.cache_bits), "--context", str(context),
        "--rows", str(args.rows),
    ], check=True, cwd=ROOT)

    params = build_params(meta, output, prompt, args.forwards, context, args.cache_bits,
                          args.check_all_logits, args.dump_layers, args.profile,
                          args.rms_opc if cfg["dim"] % args.rms_opc == 0 else 1, args.rows, args.batch)
    if args.on_chip_loop:
        params = {name: value for name, value in params.items() if name in ONCHIP_PARAMS}
        if context < args.forwards:
            parser.error("--context must hold every forward pass")
    simulator = args.simulator
    if simulator == "auto":
        simulator = "verilator" if shutil.which("verilator") else "icarus"
    (run_verilator if simulator == "verilator" else run_icarus)(params, output, args.on_chip_loop)


if __name__ == "__main__":
    main()
