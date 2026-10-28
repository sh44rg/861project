#!/usr/bin/env python3
"""Prepare one MNIST image for the CNN behavioral simulation."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from cnn_export import export_model, load_model  # noqa: E402
from mnist_data import load_mnist  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=Path("models/cnn/quantized.npz"))
    parser.add_argument("--mnist", type=Path, default=Path("data/mnist"))
    parser.add_argument("--output", type=Path, default=Path("build/cnn"))
    parser.add_argument("--index", type=int, help="MNIST test-image index")
    parser.add_argument("--sample", type=int, help="packaged sample index")
    args = parser.parse_args()
    if args.index is not None:
        _, _, images, labels = load_mnist(args.mnist)
        image = images[args.index]
        label = int(labels[args.index])
    else:
        packaged = load_model(args.model)
        sample = 0 if args.sample is None else args.sample
        image = packaged["sample_images"][sample]
        label = int(packaged["sample_labels"][sample])
    summary = export_model(args.model, args.output, image, label)
    print("penultimate INT8:")
    print(" ".join(f"{value:4d}" for value in summary["penultimate"]))
    print("final INT8 logits:")
    print(" ".join(f"{value:4d}" for value in summary["final_logits"]))
    print("Next: make sim-cnn")


if __name__ == "__main__":
    main()
