#!/usr/bin/env python3
"""Export llama2.c or deterministic demo weights to bit-exact INT8 files."""

from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fixed import quantize_rows  # noqa: E402


def _take(data: np.ndarray, offset: int, shape: Tuple[int, ...]):
    size = int(np.prod(shape))
    end = offset + size
    if end > data.size:
        raise ValueError(f"checkpoint ended at float {data.size}, need {end}")
    return data[offset:end].reshape(shape).copy(), end


def load_llama2_checkpoint(path: Path):
    with path.open("rb") as stream:
        header = stream.read(7 * 4)
        if len(header) != 28:
            raise ValueError("checkpoint is too short for a llama2.c header")
        dim, hidden, layers, heads, kv_heads, signed_vocab, seq_len = struct.unpack(
            "<7i", header
        )
        shared_classifier = signed_vocab > 0
        vocab = abs(signed_vocab)
        payload = np.frombuffer(stream.read(), dtype="<f4")

    if min(dim, hidden, layers, heads, kv_heads, vocab, seq_len) <= 0:
        raise ValueError("invalid checkpoint dimensions")
    if dim % heads or heads % kv_heads:
        raise ValueError("dim must be divisible by heads and heads by KV heads")
    if (dim // heads) % 2:
        raise ValueError("RoPE head dimension must be even")
    kv_dim = dim * kv_heads // heads
    cfg = {
        "dim": dim,
        "hidden_dim": hidden,
        "n_layers": layers,
        "n_heads": heads,
        "n_kv_heads": kv_heads,
        "vocab_size": vocab,
        "seq_len": seq_len,
        "shared_classifier": shared_classifier,
    }

    arrays: Dict[str, np.ndarray] = {}
    off = 0
    arrays["token_embedding"], off = _take(payload, off, (vocab, dim))
    arrays["rms_att"], off = _take(payload, off, (layers, dim))
    arrays["wq"], off = _take(payload, off, (layers, dim, dim))
    arrays["wk"], off = _take(payload, off, (layers, kv_dim, dim))
    arrays["wv"], off = _take(payload, off, (layers, kv_dim, dim))
    arrays["wo"], off = _take(payload, off, (layers, dim, dim))
    arrays["rms_ffn"], off = _take(payload, off, (layers, dim))
    arrays["w1"], off = _take(payload, off, (layers, hidden, dim))
    arrays["w2"], off = _take(payload, off, (layers, dim, hidden))
    arrays["w3"], off = _take(payload, off, (layers, hidden, dim))
    arrays["rms_final"], off = _take(payload, off, (dim,))

    # Legacy llama2.c checkpoints include two RoPE tables. They are deliberately
    # ignored because this project generates an integer Q1.14 table.
    rope_floats = seq_len * (dim // heads) // 2
    classifier_floats = 0 if shared_classifier else vocab * dim
    if payload.size - off == classifier_floats + 2 * rope_floats:
        off += 2 * rope_floats
    elif payload.size - off != classifier_floats:
        raise ValueError("checkpoint tail must contain the classifier and optional RoPE tables")

    if shared_classifier:
        arrays["classifier"] = arrays["token_embedding"].copy()
    else:
        arrays["classifier"], off = _take(payload, off, (vocab, dim))
    if off != payload.size:
        print(f"warning: {payload.size - off} unused float values at checkpoint end")
    return cfg, arrays


def make_demo(seed: int = 861):
    rng = np.random.default_rng(seed)
    cfg = {
        "dim": 16,
        "hidden_dim": 32,
        "n_layers": 2,
        "n_heads": 4,
        "n_kv_heads": 2,
        "vocab_size": 32,
        "seq_len": 16,
        "shared_classifier": True,
    }
    dim, hidden, layers = cfg["dim"], cfg["hidden_dim"], cfg["n_layers"]
    kv_dim = dim * cfg["n_kv_heads"] // cfg["n_heads"]

    def normal(shape, scale=0.16):
        return rng.normal(0.0, scale, shape).astype(np.float32)

    arrays = {
        "token_embedding": normal((cfg["vocab_size"], dim), 0.7),
        "rms_att": rng.uniform(0.75, 1.25, (layers, dim)).astype(np.float32),
        "wq": normal((layers, dim, dim)),
        "wk": normal((layers, kv_dim, dim)),
        "wv": normal((layers, kv_dim, dim)),
        "wo": normal((layers, dim, dim)),
        "rms_ffn": rng.uniform(0.75, 1.25, (layers, dim)).astype(np.float32),
        "w1": normal((layers, hidden, dim)),
        "w2": normal((layers, dim, hidden)),
        "w3": normal((layers, hidden, dim)),
        "rms_final": rng.uniform(0.75, 1.25, dim).astype(np.float32),
    }
    arrays["classifier"] = arrays["token_embedding"].copy()
    return cfg, arrays


def write_hex(path: Path, values: np.ndarray, bits: int):
    mask = (1 << bits) - 1
    width = (bits + 3) // 4
    with path.open("w", encoding="ascii") as stream:
        for value in np.asarray(values).reshape(-1):
            stream.write(f"{int(value) & mask:0{width}x}\n")


def pad_columns(weights: np.ndarray, lanes: int) -> np.ndarray:
    """Zero-pad each row to a multiple of ``lanes`` (the final chunk is masked in RTL)."""

    weights = np.asarray(weights, dtype=np.int8)
    if weights.ndim != 2:
        return weights
    chunks = -(-weights.shape[1] // lanes)
    padded = np.zeros((weights.shape[0], chunks * lanes), dtype=np.int8)
    padded[:, : weights.shape[1]] = weights
    return padded


def write_lane_banks(
    directory: Path, name: str, weights: np.ndarray, lanes: int
) -> list[str]:
    # Flat row-major banking (flat_index % lanes), as read by matvec_engine.
    # transformer_top uses the row-padded layout written by pack_transformer.py.
    flat = np.asarray(weights, dtype=np.int8).reshape(-1)
    files = []
    for lane in range(lanes):
        path = directory / f"{name}.lane{lane}.mem"
        write_hex(path, flat[lane::lanes], 8)
        files.append(path.name)
    return files


def export_model(
    output: Path,
    cfg: dict,
    source: Dict[str, np.ndarray],
    lanes: int,
    activation_scale: float,
    plan: dict | None = None,
):
    if lanes <= 0 or not np.isfinite(activation_scale) or activation_scale <= 0:
        raise ValueError("lanes and activation_scale must be positive and finite")
    output.mkdir(parents=True, exist_ok=True)
    mem_dir = output / "mem"
    mem_dir.mkdir(exist_ok=True)
    exported: Dict[str, np.ndarray] = {}
    manifest: Dict[str, dict] = {}

    # With a calibration plan (calibrate.make_plan) every tensor gets its own
    # scale; without one the original single-scale export is reproduced exactly.
    embedding_scale = plan["residual_scale"] if plan else activation_scale
    embedding = np.clip(
        np.floor(np.abs(source["token_embedding"] / embedding_scale) + 0.5)
        * np.sign(source["token_embedding"]),
        -128,
        127,
    ).astype(np.int8)
    exported["embedding"] = embedding
    write_hex(mem_dir / "embedding.mem", embedding, 8)

    def add_matrix(name: str, matrix: np.ndarray, in_scale: float | None = None,
                   out_scale: float | None = None):
        q, multiplier, shift, weight_scale = quantize_rows(
            matrix,
            activation_scale if in_scale is None else in_scale,
            activation_scale if out_scale is None else out_scale,
        )
        exported[f"{name}.weight"] = q
        exported[f"{name}.multiplier"] = multiplier
        exported[f"{name}.shift"] = shift
        exported[f"{name}.weight_scale"] = weight_scale
        files = write_lane_banks(mem_dir, name, q, lanes)
        write_hex(mem_dir / f"{name}.multiplier.mem", multiplier, 32)
        write_hex(mem_dir / f"{name}.shift.mem", shift, 8)
        manifest[name] = {
            "shape": list(q.shape),
            "lane_files": files,
            "multiplier_file": f"{name}.multiplier.mem",
            "shift_file": f"{name}.shift.mem",
        }

    norm_in = 1.0 / plan["norm_scale"] if plan else None   # RMSNorm output scale
    residual = plan["residual_scale"] if plan else None
    for layer in range(cfg["n_layers"]):
        att_gain = source["rms_att"][layer][None, :]
        ffn_gain = source["rms_ffn"][layer][None, :]
        sc = plan["layers"][layer] if plan else {}
        add_matrix(f"layer{layer}.wq", source["wq"][layer] * att_gain, norm_in, sc.get("q"))
        add_matrix(f"layer{layer}.wk", source["wk"][layer] * att_gain, norm_in, sc.get("k"))
        add_matrix(f"layer{layer}.wv", source["wv"][layer] * att_gain, norm_in, sc.get("v"))
        # attention output is a weighted average of V, so it keeps V's scale
        add_matrix(f"layer{layer}.wo", source["wo"][layer], sc.get("v"), residual)
        add_matrix(f"layer{layer}.w1", source["w1"][layer] * ffn_gain, norm_in,
                   plan["silu"]["gate_scale"] if plan else None)
        add_matrix(f"layer{layer}.w2", source["w2"][layer], sc.get("hidden"), residual)
        add_matrix(f"layer{layer}.w3", source["w3"][layer] * ffn_gain, norm_in, sc.get("up"))
    add_matrix("classifier", source["classifier"] * source["rms_final"][None, :], norm_in,
               plan["logit_scale"] if plan else None)

    np.savez_compressed(output / "weights.npz", **exported)
    arithmetic = {
        "activation_scale": activation_scale,
        "norm_scale": 32,
        "accumulator_bits": 32,
        "rounding": "symmetric-half-up",
        "rope_fraction_bits": 14,
    }
    if plan:
        arithmetic.update({
            "norm_scale": plan["norm_scale"],
            "score_divisor": plan["score_divisor"],
            "exp_tau": plan["exp_tau"],
            "silu": plan["silu"],
            "plan": plan,
        })
    metadata = {
        "format_version": 1,
        "config": cfg,
        "arithmetic": arithmetic,
        "weights": "weights.npz",
        "memory": {"lanes": lanes, "directory": "mem", "matrices": manifest},
    }
    (output / "model.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(
        f"exported {cfg['n_layers']}-layer, dim={cfg['dim']}, "
        f"vocab={cfg['vocab_size']} model to {output}"
    )


def main():
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint", type=Path)
    source.add_argument("--demo", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lanes", type=int, default=8)
    parser.add_argument("--activation-scale", type=float, default=1.0 / 32.0)
    args = parser.parse_args()
    if args.lanes <= 0:
        parser.error("--lanes must be positive")
    cfg, arrays = make_demo() if args.demo else load_llama2_checkpoint(args.checkpoint)
    export_model(args.output, cfg, arrays, args.lanes, args.activation_scale)


if __name__ == "__main__":
    main()
