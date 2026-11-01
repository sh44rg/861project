#!/usr/bin/env python3
"""Generate deterministic bit-exact vectors for RTL unit tests."""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fixed import matvec, rmsnorm, rope, softmax_weighted_value  # noqa: E402
from export import pad_columns, write_hex, write_lane_banks  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lanes", type=int, default=4)
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(8085)

    x = rng.integers(-40, 41, size=8, dtype=np.int8)
    weights = rng.integers(-7, 8, size=(5, 8), dtype=np.int8)
    multiplier = np.array([1, 3, 5, 7, 2], dtype=np.int32)
    shift = np.array([0, 2, 3, 4, 1], dtype=np.int32)
    expected = matvec(weights, x, multiplier, shift)
    write_hex(out / "matvec_x.mem", x, 8)
    write_lane_banks(out, "matvec_weight", weights, args.lanes)
    write_hex(out / "matvec_multiplier.mem", multiplier, 32)
    write_hex(out / "matvec_shift.mem", shift, 8)
    write_hex(out / "matvec_expected.mem", expected, 8)

    for dim in (5, 6, 7):
        prefix = f"matvec{dim}"
        write_hex(out / f"{prefix}_x.mem", x[:dim], 8)
        write_lane_banks(out, f"{prefix}_weight", weights[:, :dim], args.lanes)
        write_hex(out / f"{prefix}_multiplier.mem", multiplier, 32)
        write_hex(out / f"{prefix}_shift.mem", shift, 8)
        write_hex(out / f"{prefix}_expected.mem", matvec(weights[:, :dim], x[:dim], multiplier, shift), 8)

    # matvec_stream vectors: row-padded banks for IN_DIM not divisible by the lane count
    for dim in (5, 6, 7):
        prefix = f"mvs{dim}"
        padded = pad_columns(weights[:, :dim], args.lanes)
        write_hex(out / f"{prefix}_x.mem", x[:dim], 8)
        for lane in range(args.lanes):
            write_hex(out / f"{prefix}_weight.lane{lane}.mem", padded.reshape(-1)[lane::args.lanes], 8)
        write_hex(out / f"{prefix}_multiplier.mem", multiplier, 32)
        write_hex(out / f"{prefix}_shift.mem", shift, 8)
        write_hex(out / f"{prefix}_expected.mem", matvec(weights[:, :dim], x[:dim], multiplier, shift), 8)

    norm_x = np.array([-31, 12, 47, -8, 3, 27, -42, 19], dtype=np.int8)
    write_hex(out / "rmsnorm_x.mem", norm_x, 8)
    write_hex(out / "rmsnorm_expected.mem", rmsnorm(norm_x), 8)

    rope_x = np.array([18, -7, 31, 12, -23, 4, 8, -15], dtype=np.int8)
    angles = np.array([0.37, 0.11, 0.03, 0.007])
    cos_q14 = np.floor(np.cos(angles) * 16384 + 0.5).astype(np.int16)
    sin_q14 = np.floor(np.sin(angles) * 16384 + 0.5).astype(np.int16)
    write_hex(out / "rope_x.mem", rope_x, 8)
    write_hex(out / "rope_cos.mem", cos_q14, 16)
    write_hex(out / "rope_sin.mem", sin_q14, 16)
    write_hex(out / "rope_expected.mem", rope(rope_x, cos_q14, sin_q14), 8)

    logits = np.array([-9, 4, 17, 17, -128, 2, 99, 41, 98, -1, 7], dtype=np.int8)
    # Tie handling is first maximum; token 6 is the unique winner here.
    write_hex(out / "argmax_logits.mem", logits, 8)
    (out / "argmax_expected.txt").write_text(f"{int(np.argmax(logits))}\n")

    attention_q = np.array([18, -7, 11, 4], dtype=np.int8)
    attention_k = np.array(
        [[12, -3, 7, 9], [-8, 14, 5, -2], [17, -9, 3, 6]], dtype=np.int8
    )
    attention_v = np.array(
        [[20, -10, 7, 31], [-15, 8, 27, -4], [5, 19, -12, 11]], dtype=np.int8
    )
    dots = attention_k.astype(np.int32) @ attention_q.astype(np.int32)
    scores = np.array(
        [int(v) // 8 if v >= 0 else -((-int(v)) // 8) for v in dots], dtype=np.int8
    )
    attention_expected = softmax_weighted_value(scores, attention_v)
    exp_lut = np.array(
        [int(math.floor(math.exp(-d / 16.0) * 65535.0 + 0.5)) for d in range(256)],
        dtype=np.uint16,
    )
    write_hex(out / "attention_q.mem", attention_q, 8)
    write_hex(out / "attention_k.mem", attention_k, 8)
    write_hex(out / "attention_v.mem", attention_v, 8)
    write_hex(out / "attention_exp.mem", exp_lut, 16)
    write_hex(out / "attention_expected.mem", attention_expected, 8)

    (out / "manifest.txt").write_text(
        "\n".join(
            [
                "matvec: IN_DIM=8 OUT_DIM=5 LANES=4",
                "rmsnorm: DIM=8 NORM_SCALE=32",
                "rope: DIM=8 FRAC_BITS=14",
                "argmax: LENGTH=11",
                "attention: HEAD_DIM=4 CONTEXT=3 MAX_CONTEXT=8",
            ]
        )
        + "\n"
    )
    print(f"wrote RTL vectors to {out}")


if __name__ == "__main__":
    main()
