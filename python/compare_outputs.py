#!/usr/bin/env python3
"""Run CNN/Transformer reference comparisons and audit the Transformer ROM images.

Run from the project root:
    python python/compare_outputs.py
    python python/compare_outputs.py --cnn-simulator xsim --transformer-simulator xsim

The CNN demos compare all layer outputs and final logits to PyTorch INT8. The
Transformer demo compares FP32 PyTorch, the integer reference and RTL. After
that, this runner reads every packed Transformer memory word back and checks it
against the exported INT8 tensors and arithmetic tables used by the reference.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from fixed import arithmetic_contract  # noqa: E402
from llama_float import Tokenizer  # noqa: E402
from pack_transformer import _pack_matrix, _rope_table, _shapes  # noqa: E402
from ref_int import IntegerTransformer  # noqa: E402


def read_hex(path: Path, bits: int, signed: bool = True) -> np.ndarray:
    """Read a $readmemh-style one-word-per-line file, with explicit signedness."""

    if not path.is_file():
        raise SystemExit(f"required memory image is missing: {path}")
    mask = (1 << bits) - 1
    sign = 1 << (bits - 1)
    values = []
    for line_no, line in enumerate(path.read_text().splitlines(), 1):
        word = line.split("//", 1)[0].strip()
        if not word:
            continue
        try:
            value = int(word, 16) & mask
        except ValueError as exc:
            raise SystemExit(f"invalid hex word in {path}:{line_no}: {word!r}") from exc
        values.append(value - (1 << bits) if signed and value & sign else value)
    return np.asarray(values, dtype=np.int64)


def _same(name: str, expected, actual, sample_count: int = 8, report: bool = True) -> None:
    expected = np.asarray(expected, dtype=np.int64).reshape(-1)
    actual = np.asarray(actual, dtype=np.int64).reshape(-1)
    if expected.size != actual.size:
        raise SystemExit(f"FAIL {name}: expected {expected.size} words, read {actual.size}")
    bad = np.flatnonzero(expected != actual)
    if bad.size:
        examples = ", ".join(
            f"[{i}] expected {int(expected[i])}, read {int(actual[i])}"
            for i in bad[:5]
        )
        raise SystemExit(f"FAIL {name}: {bad.size}/{expected.size} words differ: {examples}")
    if report:
        n = min(sample_count, expected.size)
        sample = " ".join(str(int(x)) for x in actual[:n])
        print(f"  PASS {name}: {actual.size} words exact; first {n}: {sample}")


def _integer_trace(model_json: Path, prompt_ids: list[int], forwards: int) -> tuple[list[int], list[np.ndarray]]:
    model = IntegerTransformer(model_json, None, cache_bits=8)
    predicted: list[int] = []
    logits: list[np.ndarray] = []
    for step in range(forwards):
        token = prompt_ids[step] if step < len(prompt_ids) else predicted[-1]
        values = np.asarray(model.forward_token(token), dtype=np.int64).copy()
        logits.append(values)
        predicted.append(int(np.argmax(values)))
    return predicted, logits


def audit_transformer_images(model_json: Path, output: Path, prompt_ids: list[int],
                              forwards: int, rows: int) -> None:
    """Read all packed ROM files back and compare every word with its INT8 source."""

    meta = json.loads(model_json.read_text())
    cfg = meta["config"]
    lanes = int(meta["memory"]["lanes"])
    bank_count = lanes * rows
    weights = np.load(model_json.parent / meta["weights"])
    banks = [read_hex(output / f"w.lane{bank}.mem", 8) for bank in range(bank_count)]
    if len({bank.size for bank in banks}) != 1:
        raise SystemExit("FAIL weight BRAM images: lane banks have different depths")

    print("\n[Transformer BRAM image readback vs exported INT8 PyTorch tensors]")
    cursor = 0
    multiplier_expected: list[int] = []
    shift_expected: list[int] = []
    bank_words_checked = 0
    for layer in range(int(cfg["n_layers"])):
        for name, out_dim, in_dim in _shapes(cfg):
            key = f"layer{layer}.{name}"
            matrix = np.asarray(weights[f"{key}.weight"], dtype=np.int8)
            if matrix.shape != (out_dim, in_dim):
                raise SystemExit(f"FAIL {key}: export shape {matrix.shape}, expected {(out_dim, in_dim)}")
            expected_banks = _pack_matrix(matrix, lanes, rows)
            depth = len(expected_banks[0])
            for bank in range(bank_count):
                readback = banks[bank][cursor:cursor + depth]
                _same(f"{key} bank{bank}", expected_banks[bank], readback,
                      sample_count=0, report=False)
            sample_expected = " ".join(str(int(v)) for v in expected_banks[0][:4])
            sample_read = " ".join(str(int(v)) for v in banks[0][cursor:cursor + 4])
            print(f"  PASS {key}: {depth * bank_count} packed words exact; "
                  f"bank0 first words expected/readback: {sample_expected} / {sample_read}")
            bank_words_checked += depth * bank_count
            cursor += depth
            multiplier_expected.extend(int(v) for v in weights[f"{key}.multiplier"])
            shift_expected.extend(int(v) for v in weights[f"{key}.shift"])

    matrix = np.asarray(weights["classifier.weight"], dtype=np.int8)
    expected_banks = _pack_matrix(matrix, lanes, rows)
    depth = len(expected_banks[0])
    for bank in range(bank_count):
        readback = banks[bank][cursor:cursor + depth]
        _same(f"classifier bank{bank}", expected_banks[bank], readback,
              sample_count=0, report=False)
    sample_expected = " ".join(str(int(v)) for v in expected_banks[0][:4])
    sample_read = " ".join(str(int(v)) for v in banks[0][cursor:cursor + 4])
    print(f"  PASS classifier: {depth * bank_count} packed words exact; "
          f"bank0 first words expected/readback: {sample_expected} / {sample_read}")
    bank_words_checked += depth * bank_count
    cursor += depth
    if cursor != banks[0].size:
        raise SystemExit(f"FAIL weight BRAM images: checked {cursor} of {banks[0].size} words per bank")
    multiplier_expected.extend(int(v) for v in weights["classifier.multiplier"])
    shift_expected.extend(int(v) for v in weights["classifier.shift"])
    print(f"  PASS weight BRAM total: {bank_words_checked} words across {bank_count} banks")

    _same("embedding.mem", weights["embedding"], read_hex(output / "embedding.mem", 8))
    _same("multiplier.mem", multiplier_expected, read_hex(output / "multiplier.mem", 32))
    _same("shift.mem", shift_expected, read_hex(output / "shift.mem", 8))

    head_dim = int(cfg["dim"]) // int(cfg["n_heads"])
    pairs = head_dim // 2
    rope_words = read_hex(output / "rope_cos.mem", 16).size
    if rope_words % pairs:
        raise SystemExit("FAIL RoPE BRAM images: table length is not a whole number of positions")
    context = rope_words // pairs
    cos_expected, sin_expected = _rope_table(context, head_dim)
    _same("rope_cos.mem", cos_expected, read_hex(output / "rope_cos.mem", 16))
    _same("rope_sin.mem", sin_expected, read_hex(output / "rope_sin.mem", 16))
    contract = arithmetic_contract(meta["arithmetic"], head_dim)
    _same("silu.mem", contract["silu_lut"], read_hex(output / "silu.mem", 16))
    _same("exp.mem", contract["exp_lut"], read_hex(output / "exp.mem", 16, signed=False))

    # The RTL testbench reads these expected-output ROMs too. Recompute them
    # independently from the integer reference to catch stale/corrupt vectors.
    predicted, all_logits = _integer_trace(model_json, prompt_ids, forwards)
    _same("prompt.mem", prompt_ids, read_hex(output / "prompt.mem", 16))
    _same("outputs.mem", predicted, read_hex(output / "outputs.mem", 16))
    _same("logits0.mem", all_logits[0], read_hex(output / "logits0.mem", 8))
    _same("logits.mem", all_logits[len(prompt_ids) - 1], read_hex(output / "logits.mem", 8))
    _same("logits_all.mem", np.concatenate(all_logits), read_hex(output / "logits_all.mem", 8))

    hw_tokens = output / "hw_tokens.txt"
    if not hw_tokens.is_file():
        raise SystemExit(f"RTL did not write its token output file: {hw_tokens}")
    rows_read = [[int(value) for value in line.split()] for line in hw_tokens.read_text().splitlines()
                 if line.strip()]
    expected_inputs = [prompt_ids[i] if i < len(prompt_ids) else predicted[i - 1]
                       for i in range(forwards)]
    if len(rows_read) != forwards or any(
        len(row) < 2 or row[0] != expected_inputs[i] or row[1] != predicted[i]
        for i, row in enumerate(rows_read[:forwards])
    ):
        raise SystemExit("FAIL transformer RTL token trace: hardware input/output IDs differ from reference")
    print(f"  PASS transformer RTL token trace: {forwards}/{forwards} steps exact")

    layer_file = output / "hw_layers.txt"
    if not layer_file.is_file():
        raise SystemExit(f"RTL did not write its layer output file: {layer_file}")
    hardware_logits: dict[int, list[int]] = {}
    for line in layer_file.read_text().splitlines():
        header, sep, values = line.partition(":")
        fields = header.split()
        if sep and len(fields) == 3 and fields[0] == "step" and fields[2] == "logits":
            hardware_logits[int(fields[1])] = [int(x) for x in values.split()]
    for step, expected in enumerate(all_logits):
        if hardware_logits.get(step) != [int(v) for v in expected]:
            raise SystemExit(f"FAIL transformer RTL logits at step {step}")
    print(f"  PASS transformer RTL final logits: all {forwards} vectors match the integer reference")

    last = forwards - 1
    print("  Final integer-reference logits, read back from RTL layer dump:")
    values = hardware_logits[last]
    for start in range(0, len(values), 16):
        print("   " + " ".join(f"{value:5d}" for value in values[start:start + 16]))


def run_cnn(name: str, index: int, simulator: str, output_root: Path) -> None:
    output = output_root / f"cnn_{name}"
    command = [sys.executable, str(ROOT / "python/demo.py"), "--model", name,
               "--index", str(index), "--sim", simulator, "--output", str(output)]
    print(f"\n{'=' * 76}\nCNN comparison: {name}, test image {index}, simulator={simulator}\n{'=' * 76}", flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def run_transformer(args, output_root: Path) -> None:
    model_json = args.transformer_model.resolve()
    for path, label in ((model_json, "exported transformer model"),
                        (args.checkpoint.resolve(), "FP32 checkpoint"),
                        (args.tokenizer.resolve(), "tokenizer")):
        if not path.is_file():
            raise SystemExit(f"Missing {label}: {path}\n"
                             "Prepare the real TinyStories export with `make gpt-data gpt-export`.")
    output = output_root / "transformer"
    print(f"\n{'=' * 76}\nTransformer comparison: {model_json}\n"
          f"simulator={args.transformer_simulator}, rows={args.rows}\n{'=' * 76}", flush=True)
    command = [sys.executable, str(ROOT / "python/gpt_demo.py"),
               "--model", str(model_json), "--checkpoint", str(args.checkpoint.resolve()),
               "--tokenizer", str(args.tokenizer.resolve()), "--prompt", args.prompt,
               "--new-tokens", str(args.new_tokens), "--rows", str(args.rows),
               "--sim", args.transformer_simulator, "--output", str(output)]
    subprocess.run(command, cwd=ROOT, check=True)

    tok = Tokenizer(args.tokenizer.resolve(), int(json.loads(model_json.read_text())["config"]["vocab_size"]))
    prompt_ids = tok.encode(args.prompt)
    forwards = len(prompt_ids) + args.new_tokens - 1
    audit_transformer_images(model_json, output, prompt_ids, forwards, args.rows)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--only", choices=("all", "cnn", "mlp", "lenet5", "alexnet", "transformer"),
                        default="all",
                        help="run both model families or one family")
    parser.add_argument("--index", type=int, default=0,
                        help="CNN test image index, used for all three CNN models")
    parser.add_argument("--cnn-simulator", choices=("auto", "verilator", "icarus", "xsim"), default="auto")
    parser.add_argument("--transformer-simulator", choices=("auto", "verilator", "icarus", "xsim"),
                        default="auto")
    parser.add_argument("--transformer-model", type=Path,
                        default=ROOT / "build/gpt/stories260k/model.json",
                        help="calibrated INT8 TinyStories export")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints/stories260K.bin",
                        help="FP32 TinyStories checkpoint")
    parser.add_argument("--tokenizer", type=Path, default=ROOT / "checkpoints/tok512.bin")
    parser.add_argument("--prompt", default="Once upon a time")
    parser.add_argument("--new-tokens", type=int, default=4)
    parser.add_argument("--rows", type=int, choices=(1, 2, 4), default=1,
                        help="transformer output rows per matvec cycle")
    parser.add_argument("--output", type=Path, default=ROOT / "build/output_check")
    args = parser.parse_args()
    if args.index < 0:
        parser.error("--index must be nonnegative")
    if args.new_tokens < 1:
        parser.error("--new-tokens must be at least 1")
    output_root = args.output.resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    if args.only in ("all", "cnn", "mlp", "lenet5", "alexnet"):
        names = ("mlp", "lenet5", "alexnet") if args.only in ("all", "cnn") else (args.only,)
        for name in names:
            run_cnn(name, args.index, args.cnn_simulator, output_root)
    if args.only in ("all", "transformer"):
        run_transformer(args, output_root)
    print("\nALL REQUESTED PYTORCH/RTL/MEMORY COMPARISONS PASSED", flush=True)


if __name__ == "__main__":
    main()
