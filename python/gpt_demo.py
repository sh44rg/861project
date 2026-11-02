#!/usr/bin/env python3
"""One-command Tiny GPT demo: PyTorch vs the integer golden model vs the RTL.

    python3 python/gpt_demo.py --prompt "Once upon a time" --new-tokens 24

Steps (mirroring python/demo.py for the CNNs):
  [1] tokenise the prompt (software pre-processing, as the brief allows)
  [2] PyTorch FP32 model: greedy continuation and final logits
  [3] INT8 golden model (python/ref_int.py): every token, logit and layer output
  [4] behavioural simulation of rtl/transformer_top.sv; the testbench itself
      fails unless every token and every INT8 logit of every step matches [3]
  [5] last two layers and final logits, golden model vs hardware, plus text
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from llama_float import Tokenizer  # noqa: E402
from ref_int import IntegerTransformer  # noqa: E402

MODEL_SEARCH = (ROOT / "build/gpt/stories260k/model.json", ROOT / "mem_examples/gpt/stories260k/model.json")


def _find_model(explicit: Path | None) -> Path:
    candidates = (explicit,) if explicit else MODEL_SEARCH
    for path in candidates:
        if path and path.is_file():
            return path
    raise SystemExit("no exported GPT model found; run `make gpt-export` first "
                     "(or pass --model path/to/model.json)")


def _rows(values, width=16, indent="        "):
    values = list(values)
    return "\n".join(indent + " ".join(f"{int(v):5d}" for v in values[i:i + width])
                     for i in range(0, len(values), width))


def _read_hw_layers(path: Path):
    layers, logits = {}, {}
    for line in path.read_text().splitlines():
        head, _, tail = line.partition(":")
        words = head.split()
        values = [int(v) for v in tail.split()]
        if words[2] == "logits":
            logits[int(words[1])] = values
        else:
            layers[(int(words[1]), int(words[3]))] = values
    return layers, logits


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", default="Once upon a time")
    parser.add_argument("--new-tokens", type=int, default=24)
    parser.add_argument("--model", type=Path, help="exported model.json (default: build/gpt/stories260k)")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints/stories260K.bin")
    parser.add_argument("--tokenizer", type=Path, default=ROOT / "checkpoints/tok512.bin")
    parser.add_argument("--sim", choices=("auto", "verilator", "icarus"), default="auto")
    parser.add_argument("--rows", type=int, default=1,
                        help="output rows computed per matvec cycle in the RTL (1, 2 or 4 for stories260K)")
    parser.add_argument("--output", type=Path, default=ROOT / "build/gpt/demo_run")
    args = parser.parse_args()
    if args.new_tokens < 1:
        parser.error("--new-tokens must be at least 1")

    model_json = _find_model(args.model)
    meta = json.loads(model_json.read_text())
    cfg = meta["config"]
    tok = Tokenizer(args.tokenizer, cfg["vocab_size"])
    ids = tok.encode(args.prompt)
    forwards = len(ids) + args.new_tokens - 1
    if forwards > cfg["seq_len"]:
        raise SystemExit(f"prompt plus new tokens need {forwards} positions; the model context is {cfg['seq_len']}")
    print(f"=== Tiny GPT ({cfg['n_layers']} layers, dim {cfg['dim']}, vocab {cfg['vocab_size']}) "
          f"prompt: {args.prompt!r} ===")
    print(f"\n[1] tokenised prompt ({len(ids)} tokens, BOS first): {ids}")

    # 2. PyTorch FP32
    import torch  # noqa: F401  (import error is clearer here than inside the class)
    from llama_torch import TorchLlama

    fmodel = TorchLlama(args.checkpoint)
    seen = []
    for step in range(forwards):
        logits = fmodel.forward(ids[step] if step < len(ids) else seen[-1])
        seen.append(int(torch.argmax(logits)))
    fp32_generated = seen[len(ids) - 1:]
    print(f"\n[2] PyTorch FP32 model -> generated ids {fp32_generated}")
    print(f"    text: {tok.decode(ids[1:] + fp32_generated)!r}")

    # 3. integer golden model
    golden = IntegerTransformer(model_json, None, cache_bits=8)
    plan = meta["arithmetic"].get("plan")
    logit_scale = plan["logit_scale"] if plan else meta["arithmetic"]["activation_scale"]
    records, seen = [], []
    for step in range(forwards):
        token = ids[step] if step < len(ids) else seen[-1]
        logits = golden.forward_token(token)
        records.append((token, np.asarray(logits).copy(), [o.copy() for o in golden.layer_outputs]))
        seen.append(int(np.argmax(logits)))
    int_generated = seen[len(ids) - 1:]
    print(f"\n[3] INT8 golden model  -> generated ids {int_generated}")
    print(f"    text: {tok.decode(ids[1:] + int_generated)!r}")
    print(f"    agrees with FP32 on {sum(a == b for a, b in zip(fp32_generated, int_generated))}"
          f"/{len(int_generated)} generated tokens (INT8 may legitimately diverge from FP32)")

    # 4. RTL
    print("\n[4] behavioural simulation of rtl/transformer_top.sv "
          "(testbench checks every token and every INT8 logit of every step)")
    started = time.time()
    command = [sys.executable, str(ROOT / "python/transformer_sim.py"), "--model", str(model_json),
               "--prompt", ",".join(map(str, ids)), "--forwards", str(forwards),
               "--check-all-logits", "--dump-layers", "--simulator", args.sim,
               "--rows", str(args.rows), "--output", str(args.output)]
    process = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
    if process.returncode != 0:
        sys.stdout.write(process.stdout[-3000:])
        sys.stderr.write(process.stderr[-3000:])
        print("\nFAIL: hardware simulation did not pass")
        raise SystemExit(1)
    print(f"    simulation passed in {time.time() - started:.1f}s")

    hw_tokens = [tuple(int(v) for v in line.split())
                 for line in (args.output / "hw_tokens.txt").read_text().splitlines() if line.strip()]
    hw_layers, hw_logits = _read_hw_layers(args.output / "hw_layers.txt")
    hw_generated = [out for _, out, _ in hw_tokens[len(ids) - 1:]]
    cycles = [c for _, _, c in hw_tokens]

    # 5. comparison
    last = forwards - 1
    token, ref_logits, ref_layers = records[last]
    n_layers = cfg["n_layers"]
    print(f"\n[5] last two layers and final logits at the last forward pass "
          f"(token {token}, position {last})")
    ok = True
    for layer in range(max(0, n_layers - 2), n_layers):
        match = list(ref_layers[layer]) == hw_layers[(last, layer)]
        ok &= match
        print(f"    layer {layer} output (residual stream, INT8, {cfg['dim']} values) "
              f"{'identical' if match else 'DIFFERENT'}:")
        print("      golden:\n" + _rows(ref_layers[layer]))
        print("      hardware:\n" + _rows(hw_layers[(last, layer)]))
    match = list(ref_logits) == hw_logits[last]
    ok &= match
    top5 = np.argsort(-ref_logits.astype(np.int32), kind="stable")[:5]
    print(f"    final logits {'identical' if match else 'DIFFERENT'}; top 5 (INT8, ~real = INT8 x {logit_scale:.4g}):")
    for t in top5:
        print(f"      id {t:4d} {tok.decode([int(t)])!r:12s} golden {int(ref_logits[t]):5d}  hardware {hw_logits[last][t]:5d}"
              f"  (~{int(ref_logits[t]) * logit_scale:6.2f})")

    all_steps = all(list(records[s][1]) == hw_logits[s] for s in range(forwards)) and \
        all(list(records[s][2][n]) == hw_layers[(s, n)] for s in range(forwards)
            for n in range(max(0, n_layers - 2), n_layers))
    ok &= all_steps and hw_generated == int_generated
    print(f"\n    every step's last-two-layer outputs and logits identical: {all_steps}")
    print(f"    hardware generated ids == golden ids: {hw_generated == int_generated}")
    print(f"    hardware text: {tok.decode(ids[1:] + hw_generated)!r}")
    print(f"    cycles: {sum(cycles)} for {forwards} forward passes "
          f"(mean {sum(cycles) / forwards:.0f}/token; grows ~80 cycles per cached position)")
    print("\n" + ("PASS: hardware matches the INT8 golden model bit for bit"
                  if ok else "FAIL: hardware differs from the golden model"))
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
