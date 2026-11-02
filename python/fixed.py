"""Bit-exact fixed-point operators shared by export and reference code."""

from __future__ import annotations

import math
from typing import Tuple

import numpy as np


INT8_MIN = -128
INT8_MAX = 127


def clip_int8(x: np.ndarray | int) -> np.ndarray:
    return np.clip(x, INT8_MIN, INT8_MAX).astype(np.int8)


def round_shift_scalar(value: int, shift: int) -> int:
    """Round |value| half-up, then restore sign.

    This definition is intentionally explicit: Python/NumPy bankers rounding
    and implementation-defined signed shifts must not leak into the golden
    model.
    """

    value = int(value)
    if shift < 0:
        return value << -shift
    if shift == 0:
        return value
    magnitude = abs(int(value))
    rounded = (magnitude + (1 << (shift - 1))) >> shift
    return -rounded if value < 0 else rounded


def requantize(acc: np.ndarray, multiplier: np.ndarray, shift: np.ndarray) -> np.ndarray:
    acc64 = np.asarray(acc, dtype=np.int64)
    mul64 = np.broadcast_to(np.asarray(multiplier, dtype=np.int64), acc64.shape)
    shifts = np.broadcast_to(np.asarray(shift, dtype=np.int64), acc64.shape)
    out = np.empty(acc64.shape, dtype=np.int8)
    for idx in np.ndindex(acc64.shape):
        value = round_shift_scalar(int(acc64[idx]) * int(mul64[idx]), int(shifts[idx]))
        out[idx] = max(INT8_MIN, min(INT8_MAX, value))
    return out


def choose_multiplier(real_scale: np.ndarray, max_shift: int = 30) -> Tuple[np.ndarray, np.ndarray]:
    """Approximate positive scales as M / 2**S with signed 31-bit M."""

    scales = np.asarray(real_scale, dtype=np.float64)
    if not isinstance(max_shift, (int, np.integer)) or not 0 <= max_shift <= 63:
        raise ValueError("max_shift must be an integer in 0..63")
    multipliers = np.zeros(scales.shape, dtype=np.int32)
    shifts = np.zeros(scales.shape, dtype=np.int32)
    for idx in np.ndindex(scales.shape):
        scale = float(scales[idx])
        if not math.isfinite(scale) or not 0 <= scale <= (1 << 31) - 1:
            raise ValueError(f"invalid scale {scale}")
        if scale == 0:
            continue
        shift = max_shift
        multiplier = int(math.floor(scale * (1 << shift) + 0.5))
        while multiplier >= (1 << 31):
            shift -= 1
            multiplier = int(math.floor(scale * (1 << shift) + 0.5))
        multipliers[idx] = multiplier
        shifts[idx] = shift
    return multipliers, shifts


def quantize_rows(matrix: np.ndarray, input_scale: float, output_scale: float):
    matrix = np.asarray(matrix, dtype=np.float32)
    if matrix.ndim != 2:
        raise ValueError("row quantization expects a matrix")
    max_abs = np.max(np.abs(matrix), axis=1)
    weight_scale = np.where(max_abs == 0, 1.0, max_abs / 127.0)
    weights = np.clip(
        np.floor(np.abs(matrix / weight_scale[:, None]) + 0.5) * np.sign(matrix),
        INT8_MIN,
        INT8_MAX,
    ).astype(np.int8)
    real_scale = input_scale * weight_scale / output_scale
    multiplier, shift = choose_multiplier(real_scale)
    return weights, multiplier, shift, weight_scale.astype(np.float32)


def matvec(
    weights: np.ndarray,
    vector: np.ndarray,
    multiplier: np.ndarray,
    shift: np.ndarray,
) -> np.ndarray:
    acc = np.asarray(weights, dtype=np.int64) @ np.asarray(vector, dtype=np.int64)
    return requantize(acc, multiplier, shift)


def integer_sqrt(value: int) -> int:
    return math.isqrt(max(0, int(value)))


def rmsnorm(vector: np.ndarray, norm_scale: int = 32) -> np.ndarray:
    """Hardware-friendly gain-free RMS normalization.

    RMSNorm gains are folded into the next matrix. Mean and square root both
    round down, matching ``rtl/rmsnorm_unit.sv``.
    """

    x = np.asarray(vector, dtype=np.int64)
    mean_square = int(np.sum(x * x)) // int(x.size)
    rms = max(1, integer_sqrt(mean_square))
    out = np.array(
        [
            (int(v) * norm_scale) // rms
            if v >= 0
            else -((-int(v) * norm_scale) // rms)
            for v in x
        ],
        dtype=np.int64,
    )
    return clip_int8(out)


def rope(vector: np.ndarray, cos_q14: np.ndarray, sin_q14: np.ndarray) -> np.ndarray:
    x = np.asarray(vector, dtype=np.int64)
    if x.size % 2:
        raise ValueError("RoPE dimension must be even")
    out = np.empty_like(x)
    for pair in range(x.size // 2):
        a, b = int(x[2 * pair]), int(x[2 * pair + 1])
        c, s = int(cos_q14[pair]), int(sin_q14[pair])
        out[2 * pair] = round_shift_scalar(a * c - b * s, 14)
        out[2 * pair + 1] = round_shift_scalar(a * s + b * c, 14)
    return clip_int8(out)


def silu_lut_table(gate_scale: float = 1.0 / 16.0, amplitude: float = 16.0) -> np.ndarray:
    """256-entry INT16 table of ``amplitude * silu(g * gate_scale)`` for INT8 g.

    The defaults (1/16, 16) are the original table ``g / (1 + exp(-g / 16))``.
    Entries round half away from zero, matching ``rtl/transformer_top.sv``.
    """

    entries = []
    for x in range(-128, 128):
        value = (amplitude * gate_scale * x) / (1.0 + math.exp(-x * gate_scale))
        magnitude = int(math.floor(abs(value) + 0.5))
        entries.append(-magnitude if value < 0 else magnitude)
    table = np.array(entries, dtype=np.int64)
    if table.min() < -32768 or table.max() > 32767:
        raise ValueError("SiLU table does not fit INT16; reduce the amplitude")
    return table.astype(np.int16)


def silu_gate(up: np.ndarray, gate: np.ndarray, lut: np.ndarray | None = None,
              shift: int = 5) -> np.ndarray:
    """INT8 SiLU(gate) * up using an exact 256-entry integer LUT.

    ``out = round_half_away(up * lut[gate] / 2**shift)``, saturated to INT8.
    """

    up64 = np.asarray(up, dtype=np.int64)
    gate_i8 = np.asarray(gate, dtype=np.int8)
    table = silu_lut_table() if lut is None else np.asarray(lut)
    activated = table[gate_i8.astype(np.int16) + 128].astype(np.int64)
    return clip_int8(
        np.array([round_shift_scalar(int(a * b), shift) for a, b in zip(up64, activated)])
    )


def residual_add(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return clip_int8(np.asarray(a, dtype=np.int16) + np.asarray(b, dtype=np.int16))


def exp_lut_table(tau: float = 1.0 / 16.0) -> np.ndarray:
    """Q0.16 table of ``exp(-d * tau)`` for score differences d = 0..255."""

    return np.array([int(math.floor(math.exp(-d * tau) * 65535.0 + 0.5)) for d in range(256)],
                    dtype=np.int64)


def softmax_weighted_value(scores: np.ndarray, values: np.ndarray,
                           exp_lut: np.ndarray | None = None) -> np.ndarray:
    """Integer softmax with Q0.16 exponent weights."""

    scores64 = np.asarray(scores, dtype=np.int64)
    values64 = np.asarray(values, dtype=np.int64)
    delta = np.clip(scores64 - int(np.max(scores64)), -255, 0)
    table = exp_lut_table() if exp_lut is None else np.asarray(exp_lut, dtype=np.int64)
    weights = table[-delta]
    denominator = max(1, int(np.sum(weights)))
    numerators = weights @ values64
    out = np.array(
        [
            (int(n) + denominator // 2) // denominator
            if n >= 0
            else -((-int(n) + denominator // 2) // denominator)
            for n in numerators
        ]
    )
    return clip_int8(out)


def arithmetic_contract(arith: dict, head_dim: int) -> dict:
    """Resolve the hardware arithmetic constants stored in model.json.

    Models exported before calibration support lack these keys; the defaults
    reproduce the original hard-wired behaviour bit for bit.
    """

    silu = arith.get("silu", {})
    contract = {
        "norm_scale": int(arith.get("norm_scale", 32)),
        "score_divisor": int(arith.get("score_divisor", max(1, math.isqrt(head_dim) * 4))),
        "exp_tau": float(arith.get("exp_tau", 1.0 / 16.0)),
        "silu_gate_scale": float(silu.get("gate_scale", 1.0 / 16.0)),
        "silu_amplitude": float(silu.get("amplitude", 16.0)),
        "silu_shift": int(silu.get("shift", 5)),
    }
    if contract["score_divisor"] < 1 or not 1 <= contract["silu_shift"] <= 20:
        raise ValueError("invalid score_divisor or silu shift")
    if contract["norm_scale"] < 1:
        raise ValueError("norm_scale must be positive")
    contract["silu_lut"] = silu_lut_table(contract["silu_gate_scale"], contract["silu_amplitude"])
    contract["exp_lut"] = exp_lut_table(contract["exp_tau"])
    return contract

