#!/usr/bin/env python3
"""Integer-only Llama-style transformer reference model."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fixed import (  # noqa: E402
    arithmetic_contract,
    clip_int8,
    matvec,
    residual_add,
    rmsnorm,
    rope,
    silu_gate,
    softmax_weighted_value,
)


class IntegerTransformer:
    def __init__(self, model_path: Path, debug_dir: Path | None = None,
                 cache_bits: int = 8):
        self.model_path = model_path
        self.meta = json.loads(model_path.read_text())
        self.cfg = self.meta["config"]
        self.weights = np.load(model_path.parent / self.meta["weights"])
        self.debug_dir = debug_dir
        head_dim = self.cfg["dim"] // self.cfg["n_heads"]
        self.contract = arithmetic_contract(self.meta["arithmetic"], head_dim)
        if cache_bits not in (4, 8):
            raise ValueError("cache_bits must be 4 or 8")
        self.cache_bits = cache_bits
        if debug_dir:
            debug_dir.mkdir(parents=True, exist_ok=True)
        self.position = 0
        self.k_cache: list[list[np.ndarray]] = [
            [] for _ in range(self.cfg["n_layers"])
        ]
        self.v_cache: list[list[np.ndarray]] = [
            [] for _ in range(self.cfg["n_layers"])
        ]

    def _matrix(self, name: str, vector: np.ndarray) -> np.ndarray:
        return matvec(
            self.weights[f"{name}.weight"],
            vector,
            self.weights[f"{name}.multiplier"],
            self.weights[f"{name}.shift"],
        )

    def _dump(self, token_position: int, layer: int | str, name: str, value):
        if self.debug_dir is None:
            return
        array = np.asarray(value)
        prefix = f"token{token_position:04d}.layer{layer}.{name}"
        np.save(self.debug_dir / f"{prefix}.npy", array)
        with (self.debug_dir / f"{prefix}.txt").open("w") as stream:
            for item in array.reshape(-1):
                stream.write(f"{int(item)}\n")

    def _rope_table(self, position: int, head_dim: int):
        pairs = head_dim // 2
        cos = np.empty(pairs, dtype=np.int16)
        sin = np.empty(pairs, dtype=np.int16)
        for pair in range(pairs):
            frequency = 1.0 / (10000.0 ** ((2.0 * pair) / head_dim))
            angle = position * frequency
            cos[pair] = int(np.clip(math.floor(math.cos(angle) * 16384 + 0.5), -32768, 32767))
            sin[pair] = int(np.clip(math.floor(math.sin(angle) * 16384 + 0.5), -32768, 32767))
        return cos, sin

    def _attention(self, layer: int, q: np.ndarray, k: np.ndarray, v: np.ndarray):
        cfg = self.cfg
        head_dim = cfg["dim"] // cfg["n_heads"]
        q_heads = q.reshape(cfg["n_heads"], head_dim).copy()
        k_heads = k.reshape(cfg["n_kv_heads"], head_dim).copy()
        v_heads = v.reshape(cfg["n_kv_heads"], head_dim).copy()
        cos, sin = self._rope_table(self.position, head_dim)
        for head in range(cfg["n_heads"]):
            q_heads[head] = rope(q_heads[head], cos, sin)
        for head in range(cfg["n_kv_heads"]):
            k_heads[head] = rope(k_heads[head], cos, sin)

        if self.cache_bits == 4:
            k_heads = np.clip(k_heads, -8, 7).astype(np.int8)
            v_heads = np.clip(v_heads, -8, 7).astype(np.int8)

        self.k_cache[layer].append(k_heads)
        self.v_cache[layer].append(v_heads)
        output = np.empty_like(q_heads)
        score_divisor = self.contract["score_divisor"]
        for q_head in range(cfg["n_heads"]):
            kv_head = q_head * cfg["n_kv_heads"] // cfg["n_heads"]
            keys = np.stack([item[kv_head] for item in self.k_cache[layer]])
            values = np.stack([item[kv_head] for item in self.v_cache[layer]])
            dots = keys.astype(np.int32) @ q_heads[q_head].astype(np.int32)
            scores = clip_int8(
                np.array(
                    [
                        int(dot) // score_divisor
                        if dot >= 0
                        else -((-int(dot)) // score_divisor)
                        for dot in dots
                    ]
                )
            )
            output[q_head] = softmax_weighted_value(scores, values, self.contract["exp_lut"])
        return output.reshape(-1), q_heads.reshape(-1), k_heads.reshape(-1)

    def forward_token(self, token: int) -> np.ndarray:
        cfg = self.cfg
        if not 0 <= token < cfg["vocab_size"]:
            raise ValueError(f"token {token} outside vocabulary")
        if self.position >= cfg["seq_len"]:
            raise ValueError("sequence exceeds configured context")
        position = self.position
        self.layer_outputs: list[np.ndarray] = []   # residual stream after every layer
        x = self.weights["embedding"][token].astype(np.int8)
        self._dump(position, "in", "embedding", x)

        for layer in range(cfg["n_layers"]):
            norm = rmsnorm(x, self.contract["norm_scale"])
            self._dump(position, layer, "att_norm", norm)
            q = self._matrix(f"layer{layer}.wq", norm)
            k = self._matrix(f"layer{layer}.wk", norm)
            v = self._matrix(f"layer{layer}.wv", norm)
            attention, q_rope, k_rope = self._attention(layer, q, k, v)
            self._dump(position, layer, "q_rope", q_rope)
            self._dump(position, layer, "k_rope", k_rope)
            self._dump(position, layer, "attention", attention)
            projected = self._matrix(f"layer{layer}.wo", attention)
            x = residual_add(x, projected)
            self._dump(position, layer, "att_residual", x)

            norm = rmsnorm(x, self.contract["norm_scale"])
            gate = self._matrix(f"layer{layer}.w1", norm)
            up = self._matrix(f"layer{layer}.w3", norm)
            hidden = silu_gate(up, gate, self.contract["silu_lut"], self.contract["silu_shift"])
            down = self._matrix(f"layer{layer}.w2", hidden)
            x = residual_add(x, down)
            self.layer_outputs.append(x.copy())
            self._dump(position, layer, "ffn_residual", x)

        final_norm = rmsnorm(x, self.contract["norm_scale"])
        logits = self._matrix("classifier", final_norm)
        self._dump(position, "final", "norm", final_norm)
        self._dump(position, "final", "logits", logits)
        self.position += 1
        return logits

    def generate(self, prompt: list[int], new_tokens: int):
        if not prompt:
            raise ValueError("prompt must contain at least one token")
        if not isinstance(new_tokens, (int, np.integer)) or new_tokens < 0:
            raise ValueError("new_tokens must be a nonnegative integer")
        if any(not isinstance(token, (int, np.integer)) or not 0 <= token < self.cfg["vocab_size"] for token in prompt):
            raise ValueError("prompt token outside vocabulary")
        # Every token we return has been fed through the model, so the logits
        # and KV cache always cover the whole sequence. Check the tests before
        # changing this.
        if self.position + len(prompt) + new_tokens > self.cfg["seq_len"]:
            raise ValueError("sequence exceeds configured context")
        logits = None
        for token in prompt:
            logits = self.forward_token(token)
        generated = []
        for _ in range(new_tokens):
            token = int(np.argmax(logits))
            generated.append(token)
            logits = self.forward_token(token)
        return generated, logits


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--tokens", default="1,7,3")
    parser.add_argument("--new-tokens", type=int, default=4)
    parser.add_argument("--debug-dir", type=Path)
    parser.add_argument("--cache-bits", type=int, choices=(4, 8), default=8)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    prompt = [int(value) for value in args.tokens.split(",") if value]
    output = args.output or args.model.parent / "golden_tokens.txt"
    debug = args.debug_dir or args.model.parent / "debug"
    model = IntegerTransformer(args.model, debug, cache_bits=args.cache_bits)
    generated, logits = model.generate(prompt, args.new_tokens)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("".join(f"{token}\n" for token in generated))
    np.save(args.model.parent / "final_logits.npy", logits)
    print("prompt:", " ".join(map(str, prompt)))
    print("generated:", " ".join(map(str, generated)))
    print(f"wrote {output} and {debug}")


if __name__ == "__main__":
    main()
