#!/usr/bin/env python3
"""Compare one real-checkpoint token in FP32 and the project's INT8 reference."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from export import load_llama2_checkpoint  # noqa: E402
from ref_int import IntegerTransformer  # noqa: E402


def fp32_one_token(cfg: dict, weights: dict[str, np.ndarray], token: int) -> np.ndarray:
    """Llama-style FP32 forward for position zero, where RoPE is identity."""

    dim = cfg["dim"]
    heads = cfg["n_heads"]
    kv_heads = cfg["n_kv_heads"]
    head_dim = dim // heads
    x = weights["token_embedding"][token].astype(np.float64).copy()

    def rmsnorm(vector, scale):
        denom = np.sqrt(np.mean(vector * vector) + 1e-5)
        return vector * (scale.astype(np.float64) / denom)

    for layer in range(cfg["n_layers"]):
        norm = rmsnorm(x, weights["rms_att"][layer])
        q = weights["wq"][layer] @ norm
        k = weights["wk"][layer] @ norm
        v = weights["wv"][layer] @ norm
        v_heads = v.reshape(kv_heads, head_dim)
        # At position zero, there is a single causal key, so softmax weight is 1.
        attention = np.stack([
            v_heads[head * kv_heads // heads] for head in range(heads)
        ]).reshape(dim)
        x = x + weights["wo"][layer] @ attention

        norm = rmsnorm(x, weights["rms_ffn"][layer])
        gate = weights["w1"][layer] @ norm
        up = weights["w3"][layer] @ norm
        hidden = (gate / (1.0 + np.exp(-gate))) * up
        x = x + weights["w2"][layer] @ hidden

    final = rmsnorm(x, weights["rms_final"])
    return weights["classifier"] @ final


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--export", type=Path, required=True)
    parser.add_argument("--token", type=int, default=1)
    parser.add_argument("--cache-bits", type=int, choices=(4, 8), default=8)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    cfg, source = load_llama2_checkpoint(args.checkpoint)
    if not 0 <= args.token < cfg["vocab_size"]:
        parser.error("token is outside this checkpoint's vocabulary")
    fp_logits = fp32_one_token(cfg, source, args.token)
    fp_token = int(np.argmax(fp_logits))
    integer = IntegerTransformer(args.export / "model.json", cache_bits=args.cache_bits)
    int_logits = integer.forward_token(args.token)
    int_token = int(np.argmax(int_logits))
    weights = np.load(args.export / "weights.npz")
    # load_llama2_checkpoint materializes a second classifier array when the
    # checkpoint ties classifier weights to token embeddings. Count the shared
    # tensor once for the source model, but also report the export's actual
    # stored values because the current RTL packing keeps separate tables.
    params = sum(int(np.asarray(value).size) for key, value in source.items()
                 if not (cfg["shared_classifier"] and key == "classifier"))
    head_dim = int(cfg["dim"]) // int(cfg["n_heads"])
    lanes = int(integer.meta["memory"]["lanes"])
    kv_cache_bytes = (
        int(cfg["n_layers"]) * int(cfg["n_heads"]) * int(cfg["seq_len"])
        * head_dim * 2 * args.cache_bits // 8
    )
    stored_int8_values = sum(int(np.asarray(value).size) for key, value in weights.items()
                             if key.endswith(".weight") or key == "embedding")
    unique_int8_values = stored_int8_values
    if cfg["shared_classifier"]:
        unique_int8_values -= int(np.asarray(weights["classifier.weight"]).size)
    report = {
        "checkpoint": str(args.checkpoint),
        "config": cfg,
        "parameter_count_including_norm_scales": params,
        "input_token_id": args.token,
        "kv_cache_bits": args.cache_bits,
        "matvec_lanes": lanes,
        "fp32_position0_argmax": fp_token,
        "int8_position0_argmax": int_token,
        "top1_agreement": fp_token == int_token,
        "fp32_top5_token_ids": np.argsort(fp_logits)[-5:][::-1].astype(int).tolist(),
        "int8_top5_token_ids": np.argsort(int_logits)[-5:][::-1].astype(int).tolist(),
        "artifact_bytes": {
            "llama2_c_checkpoint": args.checkpoint.stat().st_size,
            "compressed_export_weights_npz": (args.export / "weights.npz").stat().st_size,
            "model_metadata_json": (args.export / "model.json").stat().st_size,
            "unique_int8_weight_and_embedding_values": unique_int8_values,
            "currently_stored_int8_values_in_export": stored_int8_values,
            "raw_int8_savings_vs_checkpoint_parameter_bytes": 1.0 - unique_int8_values / (params * 4),
            "declared_kv_cache_capacity": kv_cache_bytes,
        },
        "quality_scope": "one token at position zero only; no tokenizer/text corpus, so this is not accuracy or perplexity",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
