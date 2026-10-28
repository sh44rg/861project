"""MNIST IDX file loader."""

from __future__ import annotations

import gzip
import struct
from pathlib import Path

import numpy as np


def _images(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as stream:
        magic, count, rows, cols = struct.unpack(">IIII", stream.read(16))
    if magic != 2051:
        raise ValueError(f"{path} is not an IDX image file")
    data = np.frombuffer(gzip.open(path, "rb").read()[16:], dtype=np.uint8)
    return data.reshape(count, rows, cols).copy()


def _labels(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as stream:
        magic, count = struct.unpack(">II", stream.read(8))
    if magic != 2049:
        raise ValueError(f"{path} is not an IDX label file")
    return np.frombuffer(gzip.open(path, "rb").read()[8:], dtype=np.uint8).copy()


def load_mnist(directory: Path):
    return (
        _images(directory / "train-images-idx3-ubyte.gz"),
        _labels(directory / "train-labels-idx1-ubyte.gz"),
        _images(directory / "t10k-images-idx3-ubyte.gz"),
        _labels(directory / "t10k-labels-idx1-ubyte.gz"),
    )
