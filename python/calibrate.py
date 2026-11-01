#!/usr/bin/env python3
"""Activation calibration and quality evaluation for the Tiny GPT INT8 export.

The RTL fixes a handful of arithmetic constants (RMSNorm output scale, softmax
table, SiLU table and shift, score divisor). Everything else is data: every
matrix carries per-row multiplier/shift pairs, so each activation tensor can
have its own scale. This module

1. runs the FP32 model (llama_float.py) over real TinyStories text and records
   activation ranges,
2. derives one consistent scale plan (``make_plan``),
3. exports the INT8 model with it (export.export_model(..., plan=...)), and
4. measures token agreement and perplexity of the integer model against FP32.

Usage:
    python3 python/calibrate.py --checkpoint checkpoints/stories260K.bin \
        --tokenizer checkpoints/tok512.bin --corpus data/tinystories/valid.txt \
        --output build/gpt/stories260k --lanes 4 --eval-tokens 3000
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from export import export_model, load_llama2_checkpoint  # noqa: E402
from llama_float import FloatLlama, Tokenizer  # noqa: E402
from ref_int import IntegerTransformer  # noqa: E402

# Chosen by a percentile sweep on held-out TinyStories (docs/EFFICIENCY_GAINS.md):
# clipping the rare residual/activation outliers beats covering them.
DEFAULT_PERCENTILES = {"res": 98.5, "act": 99.9, "score": 99.0, "logit": 99.99, "norm": 99.9}


# --------------------------------------------------------------------------- data
def load_sequences(corpus: Path, tokenizer: Tokenizer, seq_len: int, stories: slice,
                   max_len: int) -> list[list[int]]:
    """Tokenised stories (BOS-prefixed, truncated to max_len and the model context)."""

    text = Path(corpus).read_text(encoding="utf-8", errors="replace")
    pieces = [part.strip() for part in text.split("<|endoftext|>") if part.strip()]
    limit = min(max_len, seq_len)
    return [tokenizer.encode(story)[:limit] for story in pieces[stories]]


# ----------------------------------------------------------------------- statistics
def collect_stats(checkpoint: Path, sequences: list[list[int]]) -> dict[str, np.ndarray]:
    store: dict[str, list[np.ndarray]] = {}

    def probe(name: str, value: np.ndarray):
        store.setdefault(name, []).append(np.abs(np.asarray(value, dtype=np.float64)).reshape(-1))

    model = FloatLlama(checkpoint, probe)
    for tokens in sequences:
        model.reset()
        for token in tokens:
            model.forward(token)
    return {name: np.concatenate(parts) for name, parts in store.items()}


def _pct(stats: dict[str, np.ndarray], names: list[str], percentile: float) -> float:
    return float(max(np.percentile(stats[name], percentile) for name in names))


# --------------------------------------------------------------------------- plan
def make_plan(stats: dict[str, np.ndarray], cfg: dict, percentiles: dict | None = None,
              silu_shift: int | None = None, logit_mode: str = "all") -> dict:
    """Derive the per-tensor scales and RTL constants from activation statistics."""

    pc = dict(DEFAULT_PERCENTILES)
    pc.update(percentiles or {})
    layers = cfg["n_layers"]
    head_dim = cfg["dim"] // cfg["n_heads"]

    # residual stream: one scale shared by embedding, x, and the wo / w2 outputs
    names = ["embedding", "x_final_in"]
    for l in range(layers):
        names += [f"l{l}.x_in", f"l{l}.x_mid", f"l{l}.proj", f"l{l}.down"]
    residual_scale = _pct(stats, names, pc["res"]) / 127.0

    # RMSNorm output scale 1/norm_scale; the hardware divides x*norm_scale by rms
    unit_names = [f"l{l}.u_att" for l in range(layers)] + [f"l{l}.u_ffn" for l in range(layers)] + ["u_final"]
    norm_scale = int(max(1, min(127, math.floor(127.0 / _pct(stats, unit_names, pc["norm"])))))

    # attention scores: tau is the real score per integer score unit
    score_range = _pct(stats, [f"l{l}.score" for l in range(layers)], pc["score"])
    tau = max(score_range, 1e-6) / 127.0
    q_max = [_pct(stats, [f"l{l}.q", f"l{l}.q_rope"], pc["act"]) for l in range(layers)]
    k_max = [_pct(stats, [f"l{l}.k", f"l{l}.k_rope"], pc["act"]) for l in range(layers)]
    # largest divisor D for which q and k still fill (at most) the INT8 range
    d_limit = min(127.0 * score_range * math.sqrt(head_dim) / (q * k) for q, k in zip(q_max, k_max))
    divisor = 1 << max(0, int(math.floor(math.log2(max(d_limit, 1.0)))))
    product = tau * math.sqrt(head_dim) / divisor          # sq * sk, identical for every layer

    # SiLU table: gate scale is global (the table is one ROM)
    gate_scale = _pct(stats, [f"l{l}.gate" for l in range(layers)], pc["act"]) / 127.0
    real_peak = max(abs(g * gate_scale / (1.0 + math.exp(-g * gate_scale))) for g in range(-128, 128))
    amplitude = float(math.floor(32000.0 / max(real_peak, 1e-9)))
    up_max = [_pct(stats, [f"l{l}.up"], pc["act"]) for l in range(layers)]
    hidden_max = [_pct(stats, [f"l{l}.hidden"], pc["act"]) for l in range(layers)]
    if silu_shift is None:
        ratio = max(h / max(u, 1e-12) for h, u in zip(hidden_max, up_max))
        silu_shift = int(min(20, max(1, math.ceil(math.log2(max(amplitude * ratio, 2.0))))))

    plan_layers = []
    for l in range(layers):
        sq = math.sqrt(product * q_max[l] / k_max[l])
        sk = product / sq
        sv = _pct(stats, [f"l{l}.v"], pc["act"]) / 127.0
        su = max(up_max[l] / 127.0, amplitude * hidden_max[l] / (127.0 * (1 << silu_shift)))
        sh = (1 << silu_shift) * su / amplitude
        plan_layers.append({"q": sq, "k": sk, "v": sv, "up": su, "hidden": sh})

    if logit_mode == "top1":
        top = np.asarray(stats["logits_top1"])
        logit_scale = float(np.percentile(top, pc["logit"])) / 127.0
    else:
        logit_scale = _pct(stats, ["logits"], pc["logit"]) / 127.0

    return {
        "residual_scale": residual_scale,
        "norm_scale": norm_scale,
        "score_divisor": divisor,
        "exp_tau": tau,
        "silu": {"gate_scale": gate_scale, "amplitude": amplitude, "shift": silu_shift},
        "logit_scale": logit_scale,
        "layers": plan_layers,
        "percentiles": pc,
    }


# ---------------------------------------------------------------------- evaluation
def evaluate(checkpoint: Path, model_json: Path, sequences: list[list[int]],
             cache_bits: int = 8) -> dict:
    """Teacher-forced token agreement and perplexity: FP32 vs integer model."""

    meta = json.loads(model_json.read_text())
    plan = meta["arithmetic"].get("plan")
    logit_scale = plan["logit_scale"] if plan else meta["arithmetic"]["activation_scale"]
    float_model = FloatLlama(checkpoint)
    int_model = IntegerTransformer(model_json, None, cache_bits=cache_bits)
    positions = agree = 0
    nll_float = nll_int = 0.0
    scored = 0
    for tokens in sequences:
        float_model.reset()
        int_model.position = 0
        int_model.k_cache = [[] for _ in range(int_model.cfg["n_layers"])]
        int_model.v_cache = [[] for _ in range(int_model.cfg["n_layers"])]
        for index, token in enumerate(tokens):
            f_logits = float_model.forward(token).astype(np.float64)
            i_logits = int_model.forward_token(token).astype(np.float64) * logit_scale
            positions += 1
            agree += int(np.argmax(f_logits) == np.argmax(i_logits))
            if index + 1 < len(tokens):
                target = tokens[index + 1]
                nll_float += _log_softmax(f_logits)[target] * -1.0
                nll_int += _log_softmax(i_logits)[target] * -1.0
                scored += 1
    return {
        "positions": positions,
        "top1_agreement": agree / positions,
        "perplexity_fp32": math.exp(nll_float / scored),
        "perplexity_int8": math.exp(nll_int / scored),
    }


def _log_softmax(values: np.ndarray) -> np.ndarray:
    shifted = values - values.max()
    return shifted - math.log(float(np.exp(shifted).sum()))


# ------------------------------------------------------------------------- driver
def build(checkpoint: Path, stats: dict, output: Path, lanes: int, percentiles: dict | None = None,
          silu_shift: int | None = None, logit_mode: str = "all") -> dict:
    cfg, source = load_llama2_checkpoint(checkpoint)
    plan = make_plan(stats, cfg, percentiles, silu_shift, logit_mode)
    export_model(output, cfg, source, lanes, plan["residual_scale"], plan=plan)
    return plan


def _top1_stat(checkpoint: Path, sequences: list[list[int]], stats: dict):
    """Per-position top-1 logit magnitude (used by --logit-mode top1)."""

    tops: list[float] = []

    def probe(name: str, value: np.ndarray):
        if name == "logits":
            tops.append(float(np.max(np.abs(value))))

    model = FloatLlama(checkpoint, probe)
    for tokens in sequences:
        model.reset()
        for token in tokens:
            model.forward(token)
    stats["logits_top1"] = np.asarray(tops)


def _worker(job):
    checkpoint, stats, output, lanes, pct, shift, mode, eval_seqs = job
    plan = build(Path(checkpoint), stats, Path(output), lanes, pct, shift, mode)
    result = evaluate(Path(checkpoint), Path(output) / "model.json", eval_seqs)
    return {"percentiles": pct, "silu_shift": plan["silu"]["shift"], "norm_scale": plan["norm_scale"],
            "score_divisor": plan["score_divisor"], "logit_mode": mode, **result}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lanes", type=int, default=4)
    parser.add_argument("--calib-stories", type=int, default=60)
    parser.add_argument("--eval-stories", type=int, default=40)
    parser.add_argument("--eval-offset", type=int, default=2000,
                        help="first held-out story (selection sweeps used stories 1000-1015)")
    parser.add_argument("--max-len", type=int, default=128)
    parser.add_argument("--p-res", type=float, default=DEFAULT_PERCENTILES["res"])
    parser.add_argument("--p-act", type=float, default=DEFAULT_PERCENTILES["act"])
    parser.add_argument("--p-score", type=float, default=DEFAULT_PERCENTILES["score"])
    parser.add_argument("--p-logit", type=float, default=DEFAULT_PERCENTILES["logit"])
    parser.add_argument("--p-norm", type=float, default=DEFAULT_PERCENTILES["norm"])
    parser.add_argument("--silu-shift", type=int)
    parser.add_argument("--logit-mode", choices=("all", "top1"), default="all")
    parser.add_argument("--sweep", action="store_true", help="grid-search percentiles in parallel")
    parser.add_argument("--grid-res", default="99.9,99.99,100")
    parser.add_argument("--grid-act", default="99.9,99.99")
    parser.add_argument("--grid-score", default="99.99")
    parser.add_argument("--grid-logit-mode", default="all")
    parser.add_argument("--p-logit-top1", type=float, default=99.9)
    parser.add_argument("--no-eval", action="store_true")
    parser.add_argument("--report", type=Path, help="write the evaluation JSON here")
    args = parser.parse_args()

    cfg, _ = load_llama2_checkpoint(args.checkpoint)
    tok = Tokenizer(args.tokenizer, cfg["vocab_size"])
    calib = load_sequences(args.corpus, tok, cfg["seq_len"], slice(0, args.calib_stories), args.max_len)
    held_out = load_sequences(args.corpus, tok, cfg["seq_len"],
                              slice(args.eval_offset, args.eval_offset + args.eval_stories), args.max_len)
    print(f"calibration: {len(calib)} stories / {sum(map(len, calib))} tokens; "
          f"held-out: {len(held_out)} stories / {sum(map(len, held_out))} tokens")
    stats = collect_stats(args.checkpoint, calib)
    if args.logit_mode == "top1" or args.sweep:
        _top1_stat(args.checkpoint, calib, stats)

    if args.sweep:
        def values(text):
            return [float(v) for v in text.split(",")]

        grid = []
        for p_res in values(args.grid_res):
            for p_act in values(args.grid_act):
                for p_score in values(args.grid_score):
                    for mode in args.grid_logit_mode.split(","):
                        pct = {"res": p_res, "act": p_act, "score": p_score, "norm": args.p_norm,
                               "logit": args.p_logit_top1 if mode == "top1" else args.p_logit}
                        grid.append((str(args.checkpoint), stats, str(args.output.parent / f"sweep_{len(grid)}"),
                                     args.lanes, pct, args.silu_shift, mode, held_out))
        with ProcessPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(_worker, grid))
        results.sort(key=lambda r: r["perplexity_int8"])
        for r in results:
            print(json.dumps(r))
        if args.report:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_text(json.dumps(results, indent=2) + "\n")
        return

    pct = {"res": args.p_res, "act": args.p_act, "score": args.p_score, "logit": args.p_logit,
           "norm": args.p_norm}
    plan = build(args.checkpoint, stats, args.output, args.lanes, pct, args.silu_shift, args.logit_mode)
    print("plan:", json.dumps({k: v for k, v in plan.items() if k != "layers"}, indent=1))
    if not args.no_eval:
        result = evaluate(args.checkpoint, args.output / "model.json", held_out)
        print(json.dumps(result, indent=2))
        if args.report:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_text(json.dumps({"plan_percentiles": pct, **result}, indent=2) + "\n")


if __name__ == "__main__":
    main()
