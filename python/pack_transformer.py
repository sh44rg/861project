#!/usr/bin/env python3
"""Pack the demo transformer into the memories read by rtl/transformer_top.sv.

Weight layout (``--rows R``): bank ``s * lanes + l`` holds lane ``l`` of the rows with
``row % R == s``; its word ``base + g * chunks + c`` is ``weight[g * R + s][c * lanes + l]``
(columns zero-padded to ``chunks * lanes``). With ``R = 1`` this is the original layout
(bank = lane, word = row * chunks + chunk). R rows are then read in the same cycle from R
different banks at one common word address, without duplicating any weight, and the file
count is ``lanes * R``. ``R`` must be 1 or even and divide every output dimension.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from export import pad_columns, write_hex  # noqa: E402
from fixed import arithmetic_contract  # noqa: E402
from ref_int import IntegerTransformer  # noqa: E402


NAMES = ("wq", "wk", "wv", "wo", "w1", "w2", "w3")


def _shapes(cfg: dict) -> list[tuple[str, int, int]]:
    dim = int(cfg["dim"])
    hidden = int(cfg["hidden_dim"])
    kv_dim = dim * int(cfg["n_kv_heads"]) // int(cfg["n_heads"])
    return [
        ("wq", dim, dim),
        ("wk", kv_dim, dim),
        ("wv", kv_dim, dim),
        ("wo", dim, dim),
        ("w1", hidden, dim),
        ("w2", dim, hidden),
        ("w3", hidden, dim),
    ]


def _rope_table(seq_len: int, head_dim: int) -> tuple[np.ndarray, np.ndarray]:
    pairs = head_dim // 2
    cos = np.empty(seq_len * pairs, dtype=np.int16)
    sin = np.empty(seq_len * pairs, dtype=np.int16)
    for position in range(seq_len):
        for pair in range(pairs):
            frequency = 1.0 / (10000.0 ** ((2.0 * pair) / head_dim))
            angle = position * frequency
            index = position * pairs + pair
            cos[index] = int(np.clip(math.floor(math.cos(angle) * 16384 + 0.5), -32768, 32767))
            sin[index] = int(np.clip(math.floor(math.sin(angle) * 16384 + 0.5), -32768, 32767))
    return cos, sin


def _chunks(in_dim: int, lanes: int) -> int:
    return -(-in_dim // lanes)


def check_rows(cfg: dict, rows: int) -> None:
    """ROWS must be 1 or even and divide every output dimension (DIM, KV_DIM, HIDDEN, VOCAB)."""

    if rows < 1 or (rows > 1 and rows % 2):
        raise ValueError("--rows must be 1 or an even number")
    dims = {"dim": int(cfg["dim"]), "kv_dim": int(cfg["dim"]) * int(cfg["n_kv_heads"]) // int(cfg["n_heads"]),
            "hidden_dim": int(cfg["hidden_dim"]), "vocab_size": int(cfg["vocab_size"])}
    bad = {name: value for name, value in dims.items() if value % rows}
    if bad:
        raise ValueError(f"--rows {rows} does not divide {bad}")


def _pack_matrix(weight: np.ndarray, lanes: int, rows: int = 1) -> list[list[int]]:
    """Banks of a matrix: bank[s * lanes + lane][group * chunks + chunk] = weight[group * rows + s]
    [chunk * lanes + lane] (zero-padded columns). rows = 1: bank[lane][row * chunks + chunk]."""

    padded = pad_columns(weight, lanes)
    if padded.shape[0] % rows:
        raise ValueError("output dimension is not a multiple of --rows")
    banks = []
    for slot in range(rows):
        flat = padded[slot::rows].reshape(-1)
        banks.extend(flat[lane::lanes].astype(np.int16).tolist() for lane in range(lanes))
    return banks


def _rebuild(banks: list[list[int]], base: int, out_dim: int, in_dim: int,
             lanes: int, rows: int = 1) -> np.ndarray:
    """Inverse of _pack_matrix; ``base`` is the first word of the matrix in each bank."""

    chunks = _chunks(in_dim, lanes)
    rebuilt = np.zeros((out_dim, chunks * lanes), dtype=np.int8)
    for row in range(out_dim):
        group, slot = divmod(row, rows)
        for chunk in range(chunks):
            for lane in range(lanes):
                rebuilt[row, chunk * lanes + lane] = np.int8(
                    banks[slot * lanes + lane][base + group * chunks + chunk])
    return rebuilt[:, :in_dim]


def pack(model_path: Path, output: Path, prompt: list[int], forwards: int,
         golden_path: Path | None = None, cache_bits: int = 8,
         context_len: int | None = None, rows: int = 1) -> None:
    meta = json.loads(model_path.read_text())
    cfg = meta["config"]
    context_len = int(cfg["seq_len"]) if context_len is None else int(context_len)
    if not 1 <= context_len <= int(cfg["seq_len"]):
        raise ValueError("context must fit the exported model")
    if not prompt or not len(prompt) <= forwards <= int(cfg["seq_len"]):
        raise ValueError("forwards must cover a nonempty prompt and fit the model context")
    if any(not 0 <= token < int(cfg["vocab_size"]) for token in prompt):
        raise ValueError("prompt token outside vocabulary")
    lanes = int(meta["memory"]["lanes"])
    if not 1 <= lanes <= 64:
        raise SystemExit("transformer_top supports --lanes 1..64")
    check_rows(cfg, rows)
    weights = np.load(model_path.parent / meta["weights"])
    output.mkdir(parents=True, exist_ok=True)

    banks: list[list[int]] = [[] for _ in range(lanes * rows)]
    multipliers: list[int] = []
    shifts: list[int] = []
    cursor = 0
    for layer in range(int(cfg["n_layers"])):
        for name, out_dim, in_dim in _shapes(cfg):
            key = f"layer{layer}.{name}"
            matrix = weights[f"{key}.weight"]
            if tuple(matrix.shape) != (out_dim, in_dim):
                raise SystemExit(f"{key} shape {matrix.shape} != {(out_dim, in_dim)}")
            parts = _pack_matrix(matrix, lanes, rows)
            for bank in range(lanes * rows):
                banks[bank].extend(parts[bank])
            rebuilt = _rebuild(banks, cursor, out_dim, in_dim, lanes, rows)
            if not np.array_equal(rebuilt, matrix):
                raise SystemExit(f"lane packing did not round-trip {key}")
            cursor += (out_dim // rows) * _chunks(in_dim, lanes)
            multipliers.extend(int(value) for value in weights[f"{key}.multiplier"])
            shifts.extend(int(value) for value in weights[f"{key}.shift"])

    classifier = weights["classifier.weight"]
    parts = _pack_matrix(classifier, lanes, rows)
    for bank in range(lanes * rows):
        banks[bank].extend(parts[bank])
    rebuilt = _rebuild(banks, cursor, classifier.shape[0], classifier.shape[1], lanes, rows)
    if not np.array_equal(rebuilt, classifier):
        raise SystemExit("lane packing did not round-trip classifier")
    multipliers.extend(int(value) for value in weights["classifier.multiplier"])
    shifts.extend(int(value) for value in weights["classifier.shift"])
    if len({len(bank) for bank in banks}) != 1:
        raise SystemExit("lane banks have different lengths")

    for stale in output.glob("w.lane*.mem"):      # a previous pack with another --rows
        stale.unlink()
    for bank in range(lanes * rows):
        write_hex(output / f"w.lane{bank}.mem", np.array(banks[bank], dtype=np.int8), 8)
    write_hex(output / "multiplier.mem", np.array(multipliers, dtype=np.int32), 32)
    write_hex(output / "shift.mem", np.array(shifts, dtype=np.int32), 8)
    write_hex(output / "embedding.mem", weights["embedding"], 8)
    head_dim = int(cfg["dim"]) // int(cfg["n_heads"])
    cos, sin = _rope_table(context_len, head_dim)
    write_hex(output / "rope_cos.mem", cos, 16)
    write_hex(output / "rope_sin.mem", sin, 16)
    contract = arithmetic_contract(meta["arithmetic"], head_dim)
    write_hex(output / "silu.mem", contract["silu_lut"], 16)
    write_hex(output / "exp.mem", contract["exp_lut"], 16)
    (output / "top_params.json").write_text(json.dumps({
        "NORM_SCALE": contract["norm_scale"],
        "SCORE_DIV": contract["score_divisor"],
        "SILU_SHIFT": contract["silu_shift"],
        "ROWS": rows,
    }, indent=2) + "\n")

    model = IntegerTransformer(model_path, None, cache_bits=cache_bits)
    seen: list[int] = []
    logits = None
    first_logits = None
    prompt_logits = None
    all_logits: list[np.ndarray] = []
    for step in range(forwards):
        token = prompt[step] if step < len(prompt) else seen[-1]
        logits = model.forward_token(token)
        all_logits.append(np.asarray(logits).copy())
        if step == 0:
            first_logits = np.asarray(logits).copy()
        if step == len(prompt) - 1:
            prompt_logits = np.asarray(logits).copy()
        seen.append(int(np.argmax(logits)))
    if golden_path is not None:
        golden = [int(line) for line in golden_path.read_text().split() if line.strip()]
        if seen[len(prompt) - 1 :] != golden:
            raise SystemExit(f"packed trace {seen[len(prompt) - 1 :]} != golden {golden}")
    write_hex(output / "prompt.mem", np.array(prompt, dtype=np.int32), 16)
    write_hex(output / "outputs.mem", np.array(seen, dtype=np.int32), 16)
    write_hex(output / "logits0.mem", np.asarray(first_logits), 8)
    write_hex(output / "logits.mem", np.asarray(prompt_logits), 8)
    write_hex(output / "logits_all.mem", np.concatenate(all_logits), 8)
    print(
        f"packed transformer banks={len(banks[0])} coeffs={len(multipliers)} "
        f"forwards={forwards} outputs={' '.join(map(str, seen))}"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=Path("build/demo/model.json"))
    parser.add_argument("--output", type=Path, default=Path("build/demo/top"))
    parser.add_argument("--tokens", default="1,7,3")
    parser.add_argument("--forwards", type=int, default=6)
    parser.add_argument("--golden", type=Path, help="optional matching golden token stream")
    parser.add_argument("--cache-bits", type=int, choices=(4, 8), default=8)
    parser.add_argument("--context", type=int, help="limit the packed RoPE table to this context")
    parser.add_argument("--rows", type=int, default=1,
                        help="output rows computed per matvec cycle; the banks are laid out for it "
                             "(1 or even, must divide every output dimension; default 1)")
    args = parser.parse_args()
    prompt = [int(value) for value in args.tokens.split(",") if value]
    if args.forwards < len(prompt):
        parser.error("--forwards must cover the prompt")
    try:
        pack(args.model, args.output, prompt, args.forwards, args.golden,
             args.cache_bits, args.context, args.rows)
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
