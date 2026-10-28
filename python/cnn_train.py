#!/usr/bin/env python3
"""Train the float MNIST CNN and write the quantized hardware model."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from cnn_model import (  # noqa: E402
    ARCH,
    forward_float,
    forward_int,
    init_float,
    loss_and_gradients,
    predict,
    quantize_model,
    shapes,
)
from mnist_data import load_mnist  # noqa: E402


def _sgd(weights, gradients, velocity, learning_rate, momentum):
    for name in weights:
        velocity[name] = momentum * velocity[name] + gradients[name]
        weights[name] -= learning_rate * velocity[name]


def _accuracy(weights, images, labels, limit: int | None = None) -> float:
    if limit is not None:
        images = images[:limit]
        labels = labels[:limit]
    logits = forward_float(weights, images)
    return float((predict(logits) == labels[: len(images)]).mean())


def train(data_dir: Path, output: Path, epochs: int, batch_size: int, seed: int):
    rng = np.random.default_rng(seed)
    train_images, train_labels, test_images, test_labels = load_mnist(data_dir)
    weights = init_float(rng)
    velocity = {name: np.zeros_like(value) for name, value in weights.items()}
    learning_rate = 0.08
    steps = int(np.ceil(len(train_images) / batch_size))
    for epoch in range(epochs):
        order = rng.permutation(len(train_images))
        total_loss = 0.0
        for step in range(steps):
            batch = order[step * batch_size : (step + 1) * batch_size]
            loss, gradients = loss_and_gradients(
                weights, train_images[batch], train_labels[batch]
            )
            _sgd(weights, gradients, velocity, learning_rate, momentum=0.9)
            total_loss += loss
            if step % 100 == 0:
                print(f"epoch {epoch + 1}/{epochs} step {step:4d}/{steps} loss {loss:.4f}")
        accuracy = _accuracy(weights, test_images, test_labels, limit=2000)
        print(
            f"epoch {epoch + 1} mean loss {total_loss / steps:.4f} "
            f"test accuracy {accuracy:.4f}"
        )
        learning_rate *= 0.5

    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / "float_weights.npz", **weights)
    calibration = rng.choice(len(train_images), size=1024, replace=False)
    quantized = quantize_model(weights, train_images[calibration])
    flat = {}
    for layer, payload in quantized.items():
        if layer == "scales":
            continue
        for key, value in payload.items():
            flat[f"{layer}_{key}"] = value
    sample_ids = np.arange(8)
    integer = forward_int(quantized, test_images[sample_ids])
    float_logits = forward_float(weights, test_images[:1000])
    integer_eval = forward_int(quantized, test_images[:1000])
    metrics = {
        "architecture": ARCH,
        "shapes": shapes().__dict__,
        "float_accuracy_1000": float((predict(float_logits) == test_labels[:1000]).mean()),
        "int8_accuracy_1000": float(
            (predict(integer_eval["logits"]) == test_labels[:1000]).mean()
        ),
        "int8_float_agreement_1000": float(
            (predict(integer_eval["logits"]) == predict(float_logits)).mean()
        ),
        "scales": quantized["scales"],
        "sample_labels": test_labels[sample_ids].astype(int).tolist(),
    }
    np.savez_compressed(
        output / "quantized.npz",
        sample_images=test_images[sample_ids],
        sample_labels=test_labels[sample_ids],
        sample_fc1=integer["fc1"],
        sample_logits=integer["logits"],
        **flat,
    )
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/mnist"))
    parser.add_argument("--output", type=Path, default=Path("models/cnn"))
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=8085)
    args = parser.parse_args()
    train(args.data, args.output, args.epochs, args.batch_size, args.seed)


if __name__ == "__main__":
    main()
