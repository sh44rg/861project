"""Dataset loading, download, and the software pre-processing for every model.

Pre-processing (normalisation and INT8 input quantisation) runs in software,
as the project rules allow. The hardware receives the INT8 tensor directly.
"""

from __future__ import annotations

import pickle
import tempfile
import tarfile
import urllib.request
from pathlib import Path

import numpy as np

from mnist_data import load_mnist

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

MNIST_URL = "https://ossci-datasets.s3.amazonaws.com/mnist/"
MNIST_FILES = (
    "train-images-idx3-ubyte.gz",
    "train-labels-idx1-ubyte.gz",
    "t10k-images-idx3-ubyte.gz",
    "t10k-labels-idx1-ubyte.gz",
)
CIFAR_URL = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
CIFAR_CLASSES = (
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
)
# Per-channel statistics of the CIFAR-10 training set.
CIFAR_MEAN = np.array([0.4914, 0.4822, 0.4465], dtype=np.float32)
CIFAR_STD = np.array([0.2470, 0.2435, 0.2616], dtype=np.float32)


def _download(url: str, target: Path):
    # A failed download must never leave a file that a retry treats as complete.
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        temporary = Path(tmp) / target.name
        urllib.request.urlretrieve(url, temporary)
        temporary.replace(target)


def download_mnist(directory: Path = DATA / "mnist"):
    directory.mkdir(parents=True, exist_ok=True)
    for name in MNIST_FILES:
        target = directory / name
        if not target.exists():
            print(f"downloading {name}")
            _download(MNIST_URL + name, target)


def download_cifar10(directory: Path = DATA / "cifar10"):
    directory.mkdir(parents=True, exist_ok=True)
    expected = ["test_batch"] + [f"data_batch_{index}" for index in range(1, 6)]
    if all((directory / "cifar-10-batches-py" / name).is_file() for name in expected):
        return
    archive = directory / "cifar-10-python.tar.gz"
    if not archive.exists():
        print("downloading CIFAR-10 (163 MB)")
        _download(CIFAR_URL, archive)
    with tarfile.open(archive) as tar:
        tar.extractall(directory)
    archive.unlink()


def _cifar_batch(path: Path):
    with open(path, "rb") as stream:
        batch = pickle.load(stream, encoding="bytes")
    images = batch[b"data"].reshape(-1, 3, 32, 32).astype(np.uint8)
    return images, np.asarray(batch[b"labels"], dtype=np.int64)


def load_cifar10(directory: Path = DATA / "cifar10"):
    """Return uint8 NCHW train/test images and int64 labels."""

    root = directory / "cifar-10-batches-py"
    parts = [_cifar_batch(root / f"data_batch_{index}") for index in range(1, 6)]
    train_x = np.concatenate([part[0] for part in parts])
    train_y = np.concatenate([part[1] for part in parts])
    test_x, test_y = _cifar_batch(root / "test_batch")
    return train_x, train_y, test_x, test_y


def load(dataset: str):
    """uint8 NCHW images and labels: (train_x, train_y, test_x, test_y)."""

    if dataset == "mnist":
        train_x, train_y, test_x, test_y = load_mnist(DATA / "mnist")
        return (
            train_x[:, None], train_y.astype(np.int64),
            test_x[:, None], test_y.astype(np.int64),
        )
    if dataset == "cifar10":
        return load_cifar10()
    raise ValueError(f"unknown dataset {dataset}")


def class_names(dataset: str) -> tuple[str, ...]:
    if dataset == "cifar10":
        return CIFAR_CLASSES
    return tuple(str(digit) for digit in range(10))


def normalise(dataset: str, images: np.ndarray) -> np.ndarray:
    """uint8 NCHW to the float input the network was trained on."""

    values = np.asarray(images, dtype=np.float32) / 255.0
    if dataset == "cifar10":
        values = (values - CIFAR_MEAN.reshape(1, 3, 1, 1)) / CIFAR_STD.reshape(1, 3, 1, 1)
    return values


def input_scale(dataset: str) -> float:
    """Static INT8 scale of the network input; covers the full normalised range."""

    if dataset == "cifar10":
        peak = float(np.max(np.abs((np.array([0.0, 1.0])[:, None] - CIFAR_MEAN) / CIFAR_STD)))
        return peak / 127.0
    return 1.0 / 127.0


def quantise_input(dataset: str, images: np.ndarray) -> np.ndarray:
    """uint8 NCHW to the INT8 tensor written into the accelerator."""

    scaled = normalise(dataset, images).astype(np.float64) / input_scale(dataset)
    rounded = np.floor(np.abs(scaled) + 0.5) * np.sign(scaled)
    return np.clip(rounded, -128, 127).astype(np.int8)
