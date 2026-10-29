#!/usr/bin/env python3
"""Train a model from nets.SPECS in PyTorch, fold BatchNorm, and quantise to INT8.

    python3 python/train.py --model lenet5
    python3 python/train.py --model alexnet --epochs 40
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import datasets  # noqa: E402
import nets  # noqa: E402
import qnet  # noqa: E402

DEFAULTS = {
    "mlp": {"epochs": 12, "lr": 2e-3, "batch": 256},
    "lenet5": {"epochs": 15, "lr": 2e-3, "batch": 256},
    "alexnet": {"epochs": 40, "lr": 0.08, "batch": 256},
}


def _device():
    import torch

    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _augment(batch, dataset: str):
    """Random 4-pixel-pad crop and horizontal flip for CIFAR-10; none for MNIST."""

    import torch
    import torch.nn.functional as F

    if dataset != "cifar10":
        return batch
    count = batch.shape[0]
    padded = F.pad(batch, (4, 4, 4, 4), mode="reflect")
    dx = torch.randint(0, 9, (count,), device=batch.device)
    dy = torch.randint(0, 9, (count,), device=batch.device)
    rows = (dy.view(-1, 1) + torch.arange(32, device=batch.device)).view(count, 1, 32, 1)
    cols = (dx.view(-1, 1) + torch.arange(32, device=batch.device)).view(count, 1, 1, 32)
    channel = torch.arange(batch.shape[1], device=batch.device).view(1, -1, 1, 1)
    index = torch.arange(count, device=batch.device).view(-1, 1, 1, 1)
    cropped = padded[index, channel, rows, cols]
    flip = torch.rand(count, device=batch.device) < 0.5
    cropped[flip] = cropped[flip].flip(3)
    return cropped


def train(name: str, epochs: int, lr: float, batch: int, seed: int):
    import torch
    import torch.nn as nn

    torch.manual_seed(seed)
    np.random.seed(seed)
    spec = nets.SPECS[name]
    dataset = spec["dataset"]
    train_x, train_y, test_x, test_y = datasets.load(dataset)
    # A fixed 5,000-image validation split is held out of training; it chooses
    # the activation percentile without touching the test set.
    order = np.random.default_rng(seed).permutation(len(train_x))
    val_x, val_y = train_x[order[:5000]], train_y[order[:5000]]
    train_x, train_y = train_x[order[5000:]], train_y[order[5000:]]
    device = _device()
    print(f"{name}: {len(train_x)} training images on {device}, "
          f"{nets.count_macs(spec):,} MACs, {nets.count_weights(spec):,} weights")

    x = torch.from_numpy(datasets.normalise(dataset, train_x)).to(device)
    y = torch.from_numpy(train_y).to(device)
    model = nets.build_torch(spec).to(device)
    steps = epochs * ((len(x) + batch - 1) // batch)
    if dataset == "cifar10":
        optimiser = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, nesterov=True, weight_decay=5e-4)
        loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)
    else:
        optimiser = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        loss_fn = nn.CrossEntropyLoss()
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, max_lr=lr, total_steps=steps)

    for epoch in range(epochs):
        model.train()
        order = torch.randperm(len(x), device=device)
        start_time = time.time()
        total = 0.0
        for start in range(0, len(x), batch):
            index = order[start:start + batch]
            inputs = _augment(x[index], dataset)
            loss = loss_fn(model(inputs), y[index])
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            optimiser.step()
            schedule.step()
            total += float(loss) * len(index)
        accuracy = evaluate_float(model, dataset, test_x, test_y, device, limit=2000)
        print(f"epoch {epoch + 1:2d}/{epochs} loss {total / len(x):.4f} "
              f"test(2k) {accuracy:.4f} {time.time() - start_time:.1f}s", flush=True)

    model = model.cpu().eval()
    directory = qnet.model_dir(name)
    directory.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), directory / "model.pt")
    return model, (train_x, train_y, val_x, val_y, test_x, test_y)


def evaluate_float(model, dataset, images, labels, device, limit=None) -> float:
    import torch

    model.eval()
    if limit:
        images, labels = images[:limit], labels[:limit]
    correct = 0
    with torch.no_grad():
        for start in range(0, len(images), 1000):
            inputs = torch.from_numpy(datasets.normalise(dataset, images[start:start + 1000])).to(device)
            correct += int((model(inputs).argmax(1).cpu().numpy() == labels[start:start + 1000]).sum())
    return correct / len(images)


def quantise_and_report(name: str, model, data, seed: int):
    import torch

    spec = nets.SPECS[name]
    train_x, _, val_x, val_y, test_x, test_y = data
    folded = nets.fold_batchnorm(model, spec)

    # The folded float network must reproduce the trained network.
    probe = torch.from_numpy(datasets.normalise(spec["dataset"], test_x[:256]))
    with torch.no_grad():
        reference = model.double()(probe.double()).numpy()
    model.float()
    folded_out = nets.float_forward(folded, spec, probe).numpy()
    if not np.allclose(reference, folded_out, atol=1e-6):
        raise SystemExit("BatchNorm folding changed the network output")

    calibration = train_x[np.random.default_rng(seed).permutation(len(train_x))[:2000]]

    study = {}
    best = None
    for percentile in qnet.PERCENTILES:
        scales = qnet.calibrate(folded, spec, calibration, percentile)
        layers = qnet.quantise(folded, spec, scales)
        accuracy = float((qnet.int_predict(layers, spec, val_x) == val_y).mean())
        study[str(percentile)] = accuracy
        print(f"percentile {percentile}: validation INT8 accuracy {accuracy:.4f}")
        if best is None or accuracy > best[0]:
            best = (accuracy, percentile, scales, layers)
    _, percentile, scales, layers = best

    # A single float64 AlexNet forward over 10,000 images allocates multi-GB
    # intermediate feature maps. Keep evaluation bounded like INT8 inference.
    float_pred = predict_folded(folded, spec, test_x)
    int_pred = qnet.int_predict(layers, spec, test_x)
    info = {
        "model": name,
        "dataset": spec["dataset"],
        "test_images": int(len(test_x)),
        "float_accuracy": float((float_pred == test_y).mean()),
        "int8_accuracy": float((int_pred == test_y).mean()),
        "int8_float_agreement": float((int_pred == float_pred).mean()),
        "percentile": percentile,
        "percentile_study_validation": study,
        "input_scale": datasets.input_scale(spec["dataset"]),
        "output_scales": scales,
        "macs": nets.count_macs(spec),
        "weights": nets.count_weights(spec),
    }
    qnet.save(name, layers, info)
    print(f"{name}: float {info['float_accuracy']:.4f}  INT8 {info['int8_accuracy']:.4f}  "
          f"agreement {info['int8_float_agreement']:.4f}  (full test set)")
    return info


def predict_folded(folded, spec: dict, images: np.ndarray, batch: int = 500) -> np.ndarray:
    if batch < 1:
        raise ValueError("batch must be positive")
    predictions = []
    for start in range(0, len(images), batch):
        inputs = datasets.normalise(spec["dataset"], images[start:start + batch])
        predictions.append(nets.float_forward(folded, spec, inputs).argmax(1).numpy())
    return np.concatenate(predictions) if predictions else np.empty(0, dtype=np.int64)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=sorted(nets.SPECS), required=True)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--batch", type=int)
    parser.add_argument("--seed", type=int, default=861)
    args = parser.parse_args()
    defaults = DEFAULTS[args.model]
    model, data = train(
        args.model,
        args.epochs or defaults["epochs"],
        args.lr or defaults["lr"],
        args.batch or defaults["batch"],
        args.seed,
    )
    quantise_and_report(args.model, model, data, args.seed)


if __name__ == "__main__":
    main()
