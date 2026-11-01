#!/usr/bin/env python3
"""PyTorch float32 Llama decoder (the "PyTorch model" shown in the GPT demo).

Mirrors python/llama_float.py (which is checked against llama2.c's run.c) using
torch tensors; tests/test_llama_float.py checks that both agree.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from export import load_llama2_checkpoint  # noqa: E402


class TorchLlama:
    def __init__(self, checkpoint: Path):
        self.cfg, source = load_llama2_checkpoint(Path(checkpoint))
        self.w = {key: torch.from_numpy(value).float() for key, value in source.items()}
        self.reset()

    def reset(self):
        self.position = 0
        self.k = [[] for _ in range(self.cfg["n_layers"])]
        self.v = [[] for _ in range(self.cfg["n_layers"])]

    @staticmethod
    def _rms(x, gain):
        return x * torch.rsqrt(torch.mean(x * x) + 1e-5) * gain

    @torch.no_grad()
    def forward(self, token: int) -> torch.Tensor:
        cfg, w = self.cfg, self.w
        dim, heads, kv_heads = cfg["dim"], cfg["n_heads"], cfg["n_kv_heads"]
        head = dim // heads
        freq = 1.0 / torch.pow(10000.0, torch.arange(0, head, 2).float() / head)
        angle = self.position * freq
        cos, sin = torch.cos(angle), torch.sin(angle)

        def rope(vec):
            pair = vec.reshape(-1, head // 2, 2)
            a, b = pair[..., 0], pair[..., 1]
            return torch.stack((a * cos - b * sin, a * sin + b * cos), dim=-1).reshape(-1)

        x = w["token_embedding"][token].clone()
        for layer in range(cfg["n_layers"]):
            xb = self._rms(x, w["rms_att"][layer])
            q = rope(w["wq"][layer] @ xb)
            k = rope(w["wk"][layer] @ xb)
            v = w["wv"][layer] @ xb
            self.k[layer].append(k.reshape(kv_heads, head))
            self.v[layer].append(v.reshape(kv_heads, head))
            keys = torch.stack(self.k[layer])
            values = torch.stack(self.v[layer])
            out = torch.empty(heads, head)
            for h in range(heads):
                kv = h * kv_heads // heads
                scores = keys[:, kv, :] @ q.reshape(heads, head)[h] / head ** 0.5
                out[h] = torch.softmax(scores, dim=0) @ values[:, kv, :]
            x = x + w["wo"][layer] @ out.reshape(-1)
            xb = self._rms(x, w["rms_ffn"][layer])
            gate = w["w1"][layer] @ xb
            x = x + w["w2"][layer] @ (torch.nn.functional.silu(gate) * (w["w3"][layer] @ xb))
        self.position += 1
        return w["classifier"] @ self._rms(x, w["rms_final"])
