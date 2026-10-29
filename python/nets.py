"""Network definitions shared by training, quantisation, and the hardware compiler.

Each model is a list of layer specs. The same list builds the PyTorch training
network, drives integer quantisation, and is compiled into the accelerator's
layer-descriptor ROM, so the three can never disagree about the topology.
"""

from __future__ import annotations

import numpy as np


def conv(out, k, stride=1, pad=0, pool=None, relu=True):
    return {"type": "conv", "out": out, "k": k, "stride": stride, "pad": pad,
            "pool": pool, "relu": relu}


def fc(out, relu=True, dropout=0.0):
    return {"type": "fc", "out": out, "relu": relu, "dropout": dropout}


SPECS = {
    # Three-layer perceptron on MNIST (the course's suggested first workload).
    "mlp": {
        "dataset": "mnist",
        "input": (1, 28, 28),
        "layers": [fc(128), fc(64), fc(10, relu=False)],
    },
    # LeNet-5 (LeCun et al., 1998) with ReLU and max-pool. The 2-pixel pad on
    # conv1 reproduces the original 32x32 input from 28x28 MNIST.
    "lenet5": {
        "dataset": "mnist",
        "input": (1, 28, 28),
        "layers": [
            conv(6, 5, pad=2, pool=(2, 2)),
            conv(16, 5, pool=(2, 2)),
            fc(120), fc(84), fc(10, relu=False),
        ],
    },
    # AlexNet topology (Krizhevsky et al., 2012): five convolutions, overlapping
    # 3x3 stride-2 max-pools after conv1, conv2 and conv5, three FC layers.
    # Adapted to 32x32 CIFAR-10: 5x5 stride-1 first kernel, widths 64-128-192-192-128.
    "alexnet": {
        "dataset": "cifar10",
        "input": (3, 32, 32),
        "layers": [
            conv(64, 5, pad=2, pool=(3, 2)),
            conv(128, 5, pad=2, pool=(3, 2)),
            conv(192, 3, pad=1),
            conv(192, 3, pad=1),
            conv(128, 3, pad=1, pool=(3, 2)),
            fc(256, dropout=0.5), fc(128, dropout=0.5), fc(10, relu=False),
        ],
    },
}


def conv_out(size: int, k: int, stride: int, pad: int) -> int:
    return (size + 2 * pad - k) // stride + 1


def pool_out(size: int, k: int, stride: int) -> int:
    return (size - k) // stride + 1


def geometry(spec: dict) -> list[dict]:
    """Input/output shapes of every layer, after its optional pool."""

    channels, height, width = spec["input"]
    shapes = []
    for layer in spec["layers"]:
        info = {"in": (channels, height, width)}
        if layer["type"] == "conv":
            out_h = conv_out(height, layer["k"], layer["stride"], layer["pad"])
            out_w = conv_out(width, layer["k"], layer["stride"], layer["pad"])
            info["conv"] = (layer["out"], out_h, out_w)
            if layer["pool"]:
                pk, ps = layer["pool"]
                out_h, out_w = pool_out(out_h, pk, ps), pool_out(out_w, pk, ps)
            channels, height, width = layer["out"], out_h, out_w
            info["macs"] = layer["out"] * info["conv"][1] * info["conv"][2] * info["in"][0] * layer["k"] ** 2
        else:
            info["conv"] = (layer["out"], 1, 1)
            info["macs"] = layer["out"] * channels * height * width
            channels, height, width = layer["out"], 1, 1
        info["out"] = (channels, height, width)
        shapes.append(info)
    return shapes


def count_macs(spec: dict) -> int:
    return sum(info["macs"] for info in geometry(spec))


def count_weights(spec: dict) -> int:
    total = 0
    for layer, info in zip(spec["layers"], geometry(spec)):
        fan_in = info["in"][0] * (layer["k"] ** 2 if layer["type"] == "conv" else info["in"][1] * info["in"][2])
        total += layer["out"] * fan_in
    return total


def build_torch(spec: dict):
    """Float training network: conv/fc, BatchNorm, ReLU, max-pool, dropout."""

    import torch.nn as nn

    modules = []
    channels, height, width = spec["input"]
    flat = False
    last = len(spec["layers"]) - 1
    for index, layer in enumerate(spec["layers"]):
        if layer["type"] == "conv":
            modules.append(nn.Conv2d(channels, layer["out"], layer["k"], layer["stride"], layer["pad"]))
            modules.append(nn.BatchNorm2d(layer["out"]))
            if layer["relu"]:
                modules.append(nn.ReLU(inplace=True))
            if layer["pool"]:
                modules.append(nn.MaxPool2d(*layer["pool"]))
            channels = layer["out"]
        else:
            if not flat:
                modules.append(nn.Flatten())
                flat = True
            info = geometry(spec)[index]
            fan_in = int(np.prod(info["in"]))
            modules.append(nn.Linear(fan_in, layer["out"]))
            if index != last:
                modules.append(nn.BatchNorm1d(layer["out"]))
            if layer["relu"]:
                modules.append(nn.ReLU(inplace=True))
            if layer.get("dropout"):
                modules.append(nn.Dropout(layer["dropout"]))
    return nn.Sequential(*modules)


def fold_batchnorm(model, spec: dict) -> list[dict]:
    """Fold each BatchNorm into the preceding conv/linear: float weight and bias."""

    import torch.nn as nn

    folded = []
    modules = list(model)
    for index, module in enumerate(modules):
        if not isinstance(module, (nn.Conv2d, nn.Linear)):
            continue
        weight = module.weight.detach().double()
        bias = module.bias.detach().double()
        following = modules[index + 1] if index + 1 < len(modules) else None
        if isinstance(following, (nn.BatchNorm2d, nn.BatchNorm1d)):
            gain = following.weight.detach().double() / (following.running_var.double() + following.eps).sqrt()
            weight = weight * gain.view(-1, *([1] * (weight.dim() - 1)))
            bias = (bias - following.running_mean.double()) * gain + following.bias.detach().double()
        folded.append({"weight": weight.numpy(), "bias": bias.numpy()})
    if len(folded) != len(spec["layers"]):
        raise ValueError("folded layer count does not match the spec")
    return folded


def float_forward(folded: list[dict], spec: dict, inputs, collect: bool = False):
    """Float inference on BN-folded weights (torch tensors, float64)."""

    import torch
    import torch.nn.functional as F

    current = torch.as_tensor(inputs, dtype=torch.float64)
    outputs = []
    for layer, params in zip(spec["layers"], folded):
        weight = torch.from_numpy(params["weight"])
        bias = torch.from_numpy(params["bias"])
        if layer["type"] == "conv":
            current = F.conv2d(current, weight, bias, layer["stride"], layer["pad"])
        else:
            current = current.reshape(current.shape[0], -1) @ weight.T + bias
        if collect:
            outputs.append(current.clone())
        if layer["relu"]:
            current = F.relu(current)
        if layer["type"] == "conv" and layer["pool"]:
            current = F.max_pool2d(current, *layer["pool"])
    return (current, outputs) if collect else current
