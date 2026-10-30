#!/usr/bin/env python3
"""Small Network Slimming fine-tune for AlexNet conv2 channel pruning.

The output is an experimental checkpoint and JSON report under build/efficiency;
the checked-in baseline model files are never overwritten.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

import datasets  # noqa: E402
import nets  # noqa: E402


def accuracy(model, images, labels, device, batch=128):
    import torch

    model.eval()
    total = 0
    with torch.no_grad():
        for start in range(0, len(images), batch):
            x = torch.from_numpy(datasets.normalise("cifar10", images[start:start + batch])).to(device)
            yhat = model(x).argmax(1).cpu().numpy()
            total += int(np.sum(yhat == labels[start:start + batch]))
    return total / len(labels)


def compact_copy(source, target, keep):
    import torch
    import torch.nn as nn

    src_convs = [m for m in source.modules() if isinstance(m, nn.Conv2d)]
    dst_convs = [m for m in target.modules() if isinstance(m, nn.Conv2d)]
    src_bns = [m for m in source.modules() if isinstance(m, nn.BatchNorm2d)]
    dst_bns = [m for m in target.modules() if isinstance(m, nn.BatchNorm2d)]
    src_fcs = [m for m in source.modules() if isinstance(m, nn.Linear)]
    dst_fcs = [m for m in target.modules() if isinstance(m, nn.Linear)]
    with torch.no_grad():
        for i, (src, dst) in enumerate(zip(src_convs, dst_convs)):
            if i == 1:
                dst.weight.copy_(src.weight[keep])
                dst.bias.copy_(src.bias[keep])
            elif i == 2:
                dst.weight.copy_(src.weight[:, keep])
                dst.bias.copy_(src.bias)
            else:
                dst.load_state_dict(src.state_dict())
        for i, (src, dst) in enumerate(zip(src_bns, dst_bns)):
            if i == 1:
                for name in ("weight", "bias", "running_mean", "running_var"):
                    getattr(dst, name).copy_(getattr(src, name)[keep])
                dst.num_batches_tracked.copy_(src.num_batches_tracked)
            else:
                dst.load_state_dict(src.state_dict())
        for src, dst in zip(src_fcs, dst_fcs):
            dst.load_state_dict(src.state_dict())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--keep", type=int, default=96)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--samples", type=int, default=5000)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--gamma-l1", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=861)
    args = parser.parse_args()
    if not (1 <= args.keep < 128 and args.epochs > 0 and args.samples > 0 and args.batch > 0):
        parser.error("keep must be 1..127, epochs/samples/batch positive")

    import torch
    import torch.nn as nn

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise SystemExit("This experiment is intended for the available CUDA GPU")
    spec = copy.deepcopy(nets.SPECS["alexnet"])
    train_x, train_y, test_x, test_y = datasets.load("cifar10")
    order = np.random.default_rng(args.seed).permutation(len(train_x))
    heldout, fitting = order[:5000], order[5000:]
    fitting = np.random.default_rng(args.seed + 1).choice(
        fitting, min(args.samples, len(fitting)), replace=False
    )
    val_idx = np.random.default_rng(args.seed + 2).choice(heldout, min(1000, len(heldout)), replace=False)
    x_train = torch.from_numpy(datasets.normalise("cifar10", train_x[fitting])).to(device)
    y_train = torch.from_numpy(train_y[fitting]).to(device)
    model = nets.build_torch(spec).to(device)
    state = torch.load(ROOT / "models/alexnet/model.pt", map_location=device, weights_only=True)
    model.load_state_dict(state)
    baseline_val = accuracy(model, train_x[val_idx], train_y[val_idx], device)
    baseline_test = accuracy(model, test_x, test_y, device)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.002, momentum=0.9, weight_decay=5e-4)
    loss_fn = nn.CrossEntropyLoss()
    bn2 = [m for m in model.modules() if isinstance(m, nn.BatchNorm2d)][1]
    model.train()
    start = time.perf_counter()
    for epoch in range(args.epochs):
        permutation = torch.randperm(len(x_train), device=device)
        total_loss = 0.0
        for offset in range(0, len(x_train), args.batch):
            ids = permutation[offset:offset + args.batch]
            logits = model(x_train[ids])
            loss = loss_fn(logits, y_train[ids]) + args.gamma_l1 * bn2.weight.abs().sum()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach()) * len(ids)
        print(f"sparsity epoch {epoch + 1}/{args.epochs}: loss={total_loss / len(x_train):.4f}", flush=True)

    gamma = bn2.weight.detach().abs().cpu().numpy()
    keep = np.sort(np.argsort(-gamma, kind="stable")[:args.keep])
    compact_spec = copy.deepcopy(spec)
    compact_spec["layers"][1]["out"] = args.keep
    compact = nets.build_torch(compact_spec).to(device)
    compact_copy(model, compact, torch.as_tensor(keep, device=device))
    compact_val_before = accuracy(compact, train_x[val_idx], train_y[val_idx], device)

    optimizer = torch.optim.SGD(compact.parameters(), lr=0.001, momentum=0.9, weight_decay=5e-4)
    compact.train()
    for epoch in range(args.epochs):
        permutation = torch.randperm(len(x_train), device=device)
        total_loss = 0.0
        for offset in range(0, len(x_train), args.batch):
            ids = permutation[offset:offset + args.batch]
            loss = loss_fn(compact(x_train[ids]), y_train[ids])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach()) * len(ids)
        print(f"compact fine-tune {epoch + 1}/{args.epochs}: loss={total_loss / len(x_train):.4f}", flush=True)

    compact_val = accuracy(compact, train_x[val_idx], train_y[val_idx], device)
    compact_test = accuracy(compact, test_x, test_y, device)
    output = ROOT / "build/efficiency/network_slimming"
    output.mkdir(parents=True, exist_ok=True)
    torch.save(compact.cpu().state_dict(), output / "alexnet_conv2_pruned.pt")
    report = {
        "method": "conv2 BatchNorm gamma L1 regularization, channel excision, then compact-model fine-tuning",
        "seed": args.seed,
        "training_examples": len(x_train),
        "epochs_per_phase": args.epochs,
        "gamma_l1": args.gamma_l1,
        "channels_kept": args.keep,
        "retained_conv2_indices": keep.tolist(),
        "baseline": {"validation_1000_accuracy": baseline_val, "test_10000_accuracy": baseline_test,
                     "macs": nets.count_macs(spec), "weights": nets.count_weights(spec)},
        "pruned_before_compact_finetune": {"validation_1000_accuracy": compact_val_before},
        "pruned_after_compact_finetune": {"validation_1000_accuracy": compact_val,
                                           "test_10000_accuracy": compact_test,
                                           "macs": nets.count_macs(compact_spec),
                                           "weights": nets.count_weights(compact_spec)},
        "elapsed_seconds": round(time.perf_counter() - start, 1),
        "note": "FP32 software result only; this checkpoint is not exported to the INT8 RTL compiler.",
    }
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
