"""PyTorch execution of the INT8 transformer used by the Vivado demos.

Weights and lookup tables are inputs read from the same memory images as HDL.
No expected outputs or NumPy inference functions are used in this module.
INT64 tensors implement exact integer arithmetic, including HDL rounding.
"""
from __future__ import annotations

import math
from pathlib import Path

import torch


def read_mem(path: Path, bits: int = 8, signed: bool = True) -> torch.Tensor:
    values = []
    for line in path.read_text().splitlines():
        for word in line.split("//", 1)[0].split():
            value = int(word, 16)
            if not 0 <= value < 1 << bits:
                raise ValueError(f"{path}: value {word} does not fit {bits} bits")
            if signed and value >= 1 << (bits - 1):
                value -= 1 << bits
            values.append(value)
    return torch.tensor(values, dtype=torch.int64)


def round_shift(value: torch.Tensor, shift) -> torch.Tensor:
    """Round magnitude half up, then restore sign; also support zero/left shifts."""
    shift = torch.as_tensor(shift, dtype=torch.int64)
    right = shift.clamp(min=0)
    offset = torch.where(right > 0, 1 << (right - 1).clamp(min=0), 0)
    magnitude = (value.abs() + offset) >> right
    magnitude = magnitude << (-shift).clamp(min=0)
    return torch.where(value < 0, -magnitude, magnitude)


class TorchIntegerTransformer:
    def __init__(self, memory: Path, params: dict):
        self.p = params
        dim, hidden = params["DIM"], params["HIDDEN"]
        self.head_dim = dim // params["N_HEADS"]
        kv_dim = self.head_dim * params["N_KV_HEADS"]
        rows, lanes = params["ROWS"], params["LANES"]
        banks = torch.stack([read_mem(memory / f"w.lane{i}.mem")
                             for i in range(rows * lanes)]).reshape(rows, lanes, -1)
        multipliers = read_mem(memory / "multiplier.mem", 32)
        shifts = read_mem(memory / "shift.mem", 8, False)
        self.matrices = {}
        cursor = coef = 0
        shapes = [("wq", dim, dim), ("wk", kv_dim, dim), ("wv", kv_dim, dim),
                  ("wo", dim, dim), ("w1", hidden, dim), ("w2", dim, hidden),
                  ("w3", hidden, dim)]
        all_shapes = [(f"layer{layer}.{name}", out_dim, in_dim)
                      for layer in range(params["N_LAYERS"])
                      for name, out_dim, in_dim in shapes]
        all_shapes.append(("classifier", params["VOCAB"], dim))
        for name, out_dim, in_dim in all_shapes:
            chunks = (in_dim + lanes - 1) // lanes
            depth = (out_dim // rows) * chunks
            # Bank order is output-lane, input-lane, matrix-row/chunk.
            weight = banks[:, :, cursor:cursor + depth].permute(0, 2, 1)
            weight = weight.reshape(rows, out_dim // rows, chunks * lanes)
            weight = weight.permute(1, 0, 2).reshape(out_dim, chunks * lanes)[:, :in_dim]
            self.matrices[name] = (weight.contiguous(), multipliers[coef:coef + out_dim],
                                   shifts[coef:coef + out_dim])
            cursor += depth
            coef += out_dim
        if cursor != banks.shape[-1] or coef != multipliers.numel() or coef != shifts.numel():
            raise ValueError("Transformer weight/coefficient memory size differs from configuration")
        self.embedding = read_mem(memory / "embedding.mem").reshape(params["VOCAB"], dim)
        self.cos = read_mem(memory / "rope_cos.mem", 16).reshape(-1, self.head_dim // 2)
        self.sin = read_mem(memory / "rope_sin.mem", 16).reshape_as(self.cos)
        self.silu = read_mem(memory / "silu.mem", 16)
        self.exp = read_mem(memory / "exp.mem", 16, False)
        self.reset()

    def reset(self):
        self.position = 0
        self.keys = [[] for _ in range(self.p["N_LAYERS"])]
        self.values = [[] for _ in range(self.p["N_LAYERS"])]

    def norm(self, x):
        mean_square = int((x * x).sum()) // x.numel()
        denominator = max(1, math.isqrt(mean_square))
        return torch.div(x * self.p["NORM_SCALE"], denominator,
                         rounding_mode="trunc").clamp(-128, 127)

    def matrix(self, name, x):
        weight, multiplier, shift = self.matrices[name]
        return round_shift((weight @ x) * multiplier, shift).clamp(-128, 127)

    def rope(self, x):
        even, odd = x[..., 0::2], x[..., 1::2]
        c, s = self.cos[self.position], self.sin[self.position]
        out = torch.empty_like(x)
        out[..., 0::2] = round_shift(even * c - odd * s, 14)
        out[..., 1::2] = round_shift(even * s + odd * c, 14)
        return out.clamp(-128, 127)

    @torch.inference_mode()
    def forward_token(self, token: int, skip_head: bool = False):
        p = self.p
        if not 0 <= token < p["VOCAB"] or self.position >= p["SEQ"]:
            raise ValueError("Token or position outside the configured transformer")
        x = self.embedding[token].clone()
        self.layer_outputs = []
        for layer in range(p["N_LAYERS"]):
            prefix = f"layer{layer}."
            norm = self.norm(x)
            q = self.rope(self.matrix(prefix + "wq", norm).reshape(p["N_HEADS"], -1))
            k = self.rope(self.matrix(prefix + "wk", norm).reshape(p["N_KV_HEADS"], -1))
            v = self.matrix(prefix + "wv", norm).reshape(p["N_KV_HEADS"], -1)
            if p.get("CACHE_BITS", 8) == 4:
                k, v = k.clamp(-8, 7), v.clamp(-8, 7)
            self.keys[layer].append(k)
            self.values[layer].append(v)
            keys, values = torch.stack(self.keys[layer]), torch.stack(self.values[layer])
            heads = []
            for head in range(p["N_HEADS"]):
                kv_head = head * p["N_KV_HEADS"] // p["N_HEADS"]
                scores = torch.div(keys[:, kv_head] @ q[head], p["SCORE_DIV"],
                                   rounding_mode="trunc").clamp(-128, 127)
                weights = self.exp[(scores.max() - scores).clamp(0, 255)]
                denominator = weights.sum().clamp(min=1)
                numerator = weights @ values[:, kv_head]
                magnitude = torch.div(numerator.abs() + denominator // 2,
                                      denominator, rounding_mode="floor")
                heads.append(torch.where(numerator < 0, -magnitude, magnitude).clamp(-128, 127))
            x = (x + self.matrix(prefix + "wo", torch.cat(heads))).clamp(-128, 127)
            norm = self.norm(x)
            gate, up = self.matrix(prefix + "w1", norm), self.matrix(prefix + "w3", norm)
            hidden = round_shift(up * self.silu[gate + 128], p["SILU_SHIFT"]).clamp(-128, 127)
            x = (x + self.matrix(prefix + "w2", hidden)).clamp(-128, 127)
            self.layer_outputs.append(x.clone())
        logits = None if skip_head else self.matrix("classifier", self.norm(x))
        self.position += 1
        return logits
