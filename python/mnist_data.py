"""MNIST IDX file loader."""

from __future__ import annotations

import gzip
import struct
from pathlib import Path

import numpy as np


def _images(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as stream:
        header = stream.read(16)
        if len(header) != 16:
            raise ValueError(f"{path}: incomplete IDX image header")
        magic, count, rows, cols = struct.unpack(">IIII", header)
        payload = stream.read()
    if magic != 2051:
        raise ValueError(f"{path} is not an IDX image file")
    if min(count, rows, cols) <= 0 or len(payload) != count * rows * cols:
        raise ValueError(f"{path}: IDX image dimensions do not match payload length")
    data = np.frombuffer(payload, dtype=np.uint8)
    return data.reshape(count, rows, cols).copy()


def _labels(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as stream:
        header = stream.read(8)
        if len(header) != 8:
            raise ValueError(f"{path}: incomplete IDX label header")
        magic, count = struct.unpack(">II", header)
        payload = stream.read()
    if magic != 2049:
        raise ValueError(f"{path} is not an IDX label file")
    if count <= 0 or len(payload) != count:
        raise ValueError(f"{path}: IDX label count does not match payload length")
    return np.frombuffer(payload, dtype=np.uint8).copy()


def load_mnist(directory: Path):
    data = (
        _images(directory / "train-images-idx3-ubyte.gz"),
        _labels(directory / "train-labels-idx1-ubyte.gz"),
        _images(directory / "t10k-images-idx3-ubyte.gz"),
        _labels(directory / "t10k-labels-idx1-ubyte.gz"),
    )
    if len(data[0]) != len(data[1]) or len(data[2]) != len(data[3]):
        raise ValueError("MNIST image and label counts do not match")
    return data

