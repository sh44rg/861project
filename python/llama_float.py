#!/usr/bin/env python3
"""Float32 Llama reference model and llama2.c tokenizer (no external deps).

This is the "FP32 baseline" for the Tiny GPT flow. It follows llama2.c's
``run.c`` operation for operation (RMSNorm eps 1e-5, adjacent-pair RoPE,
grouped-query attention, SwiGLU) and is cross-checked against ``run.c`` greedy
output in tests/test_llama_float.py. The calibration code in calibrate.py
attaches a ``probe`` callback to record activation statistics.
"""

from __future__ import annotations

import argparse
import struct
import sys
from pathlib import Path
from typing import Callable

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from export import load_llama2_checkpoint  # noqa: E402

BOS, EOS = 1, 2


class Tokenizer:
    """Port of llama2.c's tokenizer.bin reader, encoder, and decoder."""

    def __init__(self, path: Path, vocab_size: int):
        self.vocab: list[bytes] = []
        self.scores: list[float] = []
        with Path(path).open("rb") as stream:
            self.max_token_length = struct.unpack("<i", stream.read(4))[0]
            for _ in range(vocab_size):
                score = struct.unpack("<f", stream.read(4))[0]
                length = struct.unpack("<i", stream.read(4))[0]
                self.vocab.append(stream.read(length))
                self.scores.append(score)
        self.lookup = {piece: index for index, piece in enumerate(self.vocab)}

    def encode(self, text: str, bos: bool = True, eos: bool = False) -> list[int]:
        tokens: list[int] = [BOS] if bos else []
        if text:
            tokens.append(self.lookup[b" "])
        data = text.encode("utf-8")
        index = 0
        while index < len(data):
            # one UTF-8 character: a lead byte plus its continuation bytes
            end = index + 1
            while end < len(data) and (data[end] & 0xC0) == 0x80:
                end += 1
            piece = data[index:end]
            if piece in self.lookup:
                tokens.append(self.lookup[piece])
            else:  # byte fallback: ids 3..258 are the raw bytes
                tokens.extend(byte + 3 for byte in piece)
            index = end
        while True:  # greedy BPE merges by score
            best_score, best_id, best_at = -1e10, -1, -1
            for at in range(len(tokens) - 1):
                merged = self.vocab[tokens[at]] + self.vocab[tokens[at + 1]]
                found = self.lookup.get(merged)
                if found is not None and self.scores[found] > best_score:
                    best_score, best_id, best_at = self.scores[found], found, at
            if best_at < 0:
                break
            tokens[best_at:best_at + 2] = [best_id]
        if eos:
            tokens.append(EOS)
        return tokens

    def decode_piece(self, previous: int, token: int) -> bytes:
        piece = self.vocab[token]
        if previous == BOS and piece.startswith(b" "):
            piece = piece[1:]
        if len(piece) == 6 and piece.startswith(b"<0x") and piece.endswith(b">"):
            try:
                return bytes([int(piece[3:5], 16)])
            except ValueError:
                pass
        return piece

    def decode(self, tokens: list[int]) -> str:
        out = b""
        previous = BOS
        for token in tokens:
            out += self.decode_piece(previous, token)
            previous = token
        return out.decode("utf-8", errors="replace")


class FloatLlama:
    """FP32 incremental decoder with a KV cache."""

    def __init__(self, checkpoint: Path, probe: Callable[[str, np.ndarray], None] | None = None):
        self.cfg, source = load_llama2_checkpoint(Path(checkpoint))
        self.w = {key: value.astype(np.float32) for key, value in source.items()}
        self.probe = probe
        self.reset()

    def reset(self):
        self.position = 0
        layers = self.cfg["n_layers"]
        self.k_cache: list[list[np.ndarray]] = [[] for _ in range(layers)]
        self.v_cache: list[list[np.ndarray]] = [[] for _ in range(layers)]

    def _p(self, name: str, value: np.ndarray):
        if self.probe is not None:
            self.probe(name, value)

    def _rms(self, x: np.ndarray, gain: np.ndarray, name: str) -> np.ndarray:
        ss = np.float32(np.mean(x * x, dtype=np.float32) + np.float32(1e-5))
        unit = x * (np.float32(1.0) / np.sqrt(ss))
        self._p(name, unit)  # gain-free normalised activation (the hardware norm output)
        return unit * gain

    def forward(self, token: int) -> np.ndarray:
        cfg, w = self.cfg, self.w
        dim, heads, kv_heads = cfg["dim"], cfg["n_heads"], cfg["n_kv_heads"]
        head = dim // heads
        pos = self.position
        if pos >= cfg["seq_len"]:
            raise ValueError("sequence exceeds the model context")
        x = w["token_embedding"][token].copy()
        self._p("embedding", x)
        pair_index = np.arange(0, head, 2)
        freq = 1.0 / np.power(10000.0, pair_index / head)
        cos = np.cos(pos * freq).astype(np.float32)
        sin = np.sin(pos * freq).astype(np.float32)

        def rope(vec: np.ndarray) -> np.ndarray:
            v = vec.reshape(-1, head // 2, 2)
            out = np.empty_like(v)
            out[..., 0] = v[..., 0] * cos - v[..., 1] * sin
            out[..., 1] = v[..., 0] * sin + v[..., 1] * cos
            return out.reshape(-1)

        for layer in range(cfg["n_layers"]):
            self._p(f"l{layer}.x_in", x)
            xb = self._rms(x, w["rms_att"][layer], f"l{layer}.u_att")
            q = w["wq"][layer] @ xb
            k = w["wk"][layer] @ xb
            v = w["wv"][layer] @ xb
            self._p(f"l{layer}.q", q)
            self._p(f"l{layer}.k", k)
            self._p(f"l{layer}.v", v)
            q, k = rope(q), rope(k)
            self._p(f"l{layer}.q_rope", q)
            self._p(f"l{layer}.k_rope", k)
            self.k_cache[layer].append(k.reshape(kv_heads, head))
            self.v_cache[layer].append(v.reshape(kv_heads, head))
            keys = np.stack(self.k_cache[layer])      # (T, kv_heads, head)
            values = np.stack(self.v_cache[layer])
            out = np.empty((heads, head), dtype=np.float32)
            for h in range(heads):
                kv = h * kv_heads // heads
                scores = keys[:, kv, :] @ q.reshape(heads, head)[h] / np.float32(np.sqrt(head))
                self._p(f"l{layer}.score", scores)
                scores = np.exp(scores - scores.max())
                scores /= scores.sum()
                out[h] = scores @ values[:, kv, :]
            attention = out.reshape(-1)
            self._p(f"l{layer}.attn", attention)
            proj = w["wo"][layer] @ attention
            self._p(f"l{layer}.proj", proj)
            x = x + proj
            self._p(f"l{layer}.x_mid", x)
            xb = self._rms(x, w["rms_ffn"][layer], f"l{layer}.u_ffn")
            gate = w["w1"][layer] @ xb
            up = w["w3"][layer] @ xb
            self._p(f"l{layer}.gate", gate)
            self._p(f"l{layer}.up", up)
            hidden = gate * (np.float32(1.0) / (np.float32(1.0) + np.exp(-gate))) * up
            self._p(f"l{layer}.hidden", hidden)
            down = w["w2"][layer] @ hidden
            self._p(f"l{layer}.down", down)
            x = x + down
        self._p("x_final_in", x)
        xb = self._rms(x, w["rms_final"], "u_final")
        logits = w["classifier"] @ xb
        self._p("logits", logits)
        self.position += 1
        return logits

    def generate(self, prompt: list[int], new_tokens: int) -> list[int]:
        """Greedy decoding; returns prompt + generated tokens."""

        self.reset()
        tokens = list(prompt)
        logits = None
        for token in prompt:
            logits = self.forward(token)
        for _ in range(new_tokens):
            nxt = int(np.argmax(logits))
            tokens.append(nxt)
            logits = self.forward(nxt)
        return tokens


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--prompt", default="Once upon a time")
    parser.add_argument("--new-tokens", type=int, default=60)
    args = parser.parse_args()
    model = FloatLlama(args.checkpoint)
    tok = Tokenizer(args.tokenizer, model.cfg["vocab_size"])
    ids = tok.encode(args.prompt)
    out = model.generate(ids, args.new_tokens)
    print("prompt ids:", ids)
    print(tok.decode(out[1:]))


if __name__ == "__main__":
    main()
