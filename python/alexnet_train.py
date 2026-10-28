#!/usr/bin/env python3
"""Train the width-scaled AlexNet on resized MNIST and quantize it."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))

from alexnet_model import (  # noqa: E402
    ARCH,
    count_macs,
    feature_geometry,
    flat_features,
    forward_int,
    quantize_alexnet,
    resize_mnist,
)
from mnist_data import load_mnist  # noqa: E402


def _float_batch(images: np.ndarray):
    rgb = resize_mnist(images)
    return torch.from_numpy(np.ascontiguousarray(rgb)).permute(0, 3, 1, 2).float() / 255.0


class ScaledAlexNet(nn.Module):
        def __init__(self):
            super().__init__()
            channels = ARCH["channels"]
            hidden = ARCH["fc"]
            self.conv1 = nn.Conv2d(3, channels[0], 11, stride=4, padding=2)
            self.conv2 = nn.Conv2d(channels[0], channels[1], 5, padding=2)
            self.conv3 = nn.Conv2d(channels[1], channels[2], 3, padding=1)
            self.conv4 = nn.Conv2d(channels[2], channels[3], 3, padding=1)
            self.conv5 = nn.Conv2d(channels[3], channels[4], 3, padding=1)
            self.fc1 = nn.Linear(flat_features(), hidden[0])
            self.fc2 = nn.Linear(hidden[0], hidden[1])
            self.fc3 = nn.Linear(hidden[1], ARCH["classes"])

        def forward(self, values, capture=None):
            def conv_relu(name, layer, current, pooled):
                pre = layer(current)
                if capture is not None:
                    capture[name].append(pre.detach())
                current = F.relu(pre)
                if pooled:
                    current = F.max_pool2d(current, ARCH["pool_k"], ARCH["pool_stride"])
                return current

            current = conv_relu("conv1", self.conv1, values, True)
            current = conv_relu("conv2", self.conv2, current, True)
            current = conv_relu("conv3", self.conv3, current, False)
            current = conv_relu("conv4", self.conv4, current, False)
            current = conv_relu("conv5", self.conv5, current, True)
            flat = torch.flatten(current, 1)
            pre = self.fc1(flat)
            if capture is not None:
                capture["fc1"].append(pre.detach())
            hidden = F.relu(pre)
            pre = self.fc2(hidden)
            if capture is not None:
                capture["fc2"].append(pre.detach())
            hidden = F.relu(pre)
            logits = self.fc3(hidden)
            if capture is not None:
                capture["logits"].append(logits.detach())
            return logits


def _weights(module) -> dict[str, np.ndarray]:
    names = ("conv1", "conv2", "conv3", "conv4", "conv5", "fc1", "fc2", "fc3")
    weights = {}
    for name in names:
        layer = getattr(module, name)
        weights[f"{name}_weight"] = layer.weight.detach().cpu().numpy().astype(np.float32)
        weights[f"{name}_bias"] = layer.bias.detach().cpu().numpy().astype(np.float32)
    return weights


def _accuracy(module, images, labels, limit: int) -> float:
    module.eval()
    correct = 0
    seen = 0
    with torch.no_grad():
        for start in range(0, limit, 256):
            batch = images[start : start + 256]
            target = labels[start : start + 256]
            logits = module(_float_batch(batch))
            correct += int((logits.argmax(dim=1).cpu().numpy() == target).sum())
            seen += len(target)
    return correct / seen


def _calibrate(module, images):
    module.eval()
    names = ("conv1", "conv2", "conv3", "conv4", "conv5", "fc1", "fc2", "logits")
    capture = {name: [] for name in names}
    with torch.no_grad():
        for start in range(0, len(images), 128):
            module(_float_batch(images[start : start + 128]), capture)
    return {name: torch.cat(parts).cpu().numpy() for name, parts in capture.items()}


def train(data_dir: Path, output: Path, epochs: int, batch_size: int, seed: int, limit: int):
    torch.manual_seed(seed)
    train_images, train_labels, test_images, test_labels = load_mnist(data_dir)
    if limit:
        train_images = train_images[:limit]
        train_labels = train_labels[:limit]
    module = ScaledAlexNet()
    optimizer = torch.optim.Adam(module.parameters(), lr=1e-3)
    loss_fn = torch.nn.CrossEntropyLoss()
    steps = int(np.ceil(len(train_images) / batch_size))
    print(
        f"geometry {feature_geometry()} flat {flat_features()} macs {count_macs()}",
        flush=True,
    )
    for epoch in range(epochs):
        module.train()
        order = np.random.default_rng(seed + epoch).permutation(len(train_images))
        total_loss = 0.0
        for step in range(steps):
            batch = order[step * batch_size : (step + 1) * batch_size]
            images = _float_batch(train_images[batch])
            labels = torch.as_tensor(train_labels[batch].astype(np.int64))
            optimizer.zero_grad()
            loss = loss_fn(module(images), labels)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach())
            if step % 50 == 0:
                print(
                    f"epoch {epoch + 1}/{epochs} step {step:4d}/{steps} loss {float(loss):.4f}",
                    flush=True,
                )
        accuracy = _accuracy(module, test_images, test_labels, limit=2000)
        print(
            f"epoch {epoch + 1} mean loss {total_loss / steps:.4f} "
            f"test accuracy {accuracy:.4f}",
            flush=True,
        )

    output.mkdir(parents=True, exist_ok=True)
    weights = _weights(module)
    np.savez_compressed(output / "float_weights.npz", **weights)
    calibration_ids = np.random.default_rng(seed).choice(len(train_images), size=1024, replace=False)
    quantized = quantize_alexnet(weights, _calibrate(module, train_images[calibration_ids]))
    flat = {}
    for layer, payload in quantized.items():
        if layer == "scales":
            continue
        for key, value in payload.items():
            flat[f"{layer}_{key}"] = value
    sample_ids = np.arange(8)
    sample_rgb = resize_mnist(test_images[sample_ids])
    integer = forward_int(quantized, sample_rgb)
    eval_rgb = resize_mnist(test_images[:1000])
    integer_eval = forward_int(quantized, eval_rgb)
    with torch.no_grad():
        float_logits = module(_float_batch(test_images[:1000])).cpu().numpy()
    float_pred = np.argmax(float_logits, axis=1)
    int_pred = np.argmax(integer_eval["logits"], axis=1)
    metrics = {
        "architecture": {
            "input": ARCH["input"],
            "channels": list(ARCH["channels"]),
            "fc": list(ARCH["fc"]) + [ARCH["classes"]],
            "geometry": feature_geometry(),
            "macs": count_macs(),
            "note": (
                "Torchvision AlexNet schedule on 64x64x3 MNIST. "
                "Classic widths are 64, 192, 384, 256, 256 and FC 4096."
            ),
        },
        "float_accuracy_1000": float((float_pred == test_labels[:1000]).mean()),
        "int8_accuracy_1000": float((int_pred == test_labels[:1000]).mean()),
        "int8_float_agreement_1000": float((int_pred == float_pred).mean()),
        "scales": quantized["scales"],
        "sample_labels": test_labels[sample_ids].astype(int).tolist(),
        "sample_predictions": np.argmax(integer["logits"], axis=1).astype(int).tolist(),
    }
    np.savez_compressed(
        output / "quantized.npz",
        sample_images=sample_rgb,
        sample_labels=test_labels[sample_ids],
        sample_fc2=integer["fc2"],
        sample_logits=integer["logits"],
        **flat,
    )
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/mnist"))
    parser.add_argument("--output", type=Path, default=Path("models/alexnet"))
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=8085)
    parser.add_argument("--limit", type=int, default=0, help="optional training-image cap")
    args = parser.parse_args()
    train(args.data, args.output, args.epochs, args.batch_size, args.seed, args.limit)


if __name__ == "__main__":
    main()
