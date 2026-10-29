#!/usr/bin/env python3
"""One-command demo: PyTorch output, then the hardware behavioural simulation.

    python3 python/demo.py --model alexnet --index 1234
    python3 python/demo.py --model lenet5 --random
    python3 python/demo.py --model mlp --index 7 --xsim     # Vivado simulator
    python3 python/demo.py --model mlp --index 7 --sim icarus

Steps: (1) the trained PyTorch float network, (2) the PyTorch INT8 network
(the bit-exact golden model), (3) compile the image into accelerator memory
files, (4) behavioural simulation of rtl/cnn_accel.sv, which checks every layer,
(5) a side-by-side compare of the last two layers.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import compile as accel_compile  # noqa: E402
import datasets  # noqa: E402
import nets  # noqa: E402
import qnet  # noqa: E402
import sim  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def _row(values) -> str:
    return " ".join(f"{int(v):4d}" for v in values)


def _display_path(path: Path) -> str:
    resolved = path.resolve()
    return str(resolved.relative_to(ROOT)) if resolved.is_relative_to(ROOT) else str(resolved)


def _float_logits(name: str, spec: dict, image_uint8: np.ndarray) -> np.ndarray:
    import torch

    model = nets.build_torch(spec)
    model.load_state_dict(torch.load(qnet.model_dir(name) / "model.pt", map_location="cpu"))
    model.eval()
    with torch.no_grad():
        return model(torch.from_numpy(datasets.normalise(spec["dataset"], image_uint8[None])))[0].numpy()


def _save_png(image_uint8: np.ndarray, path: Path):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    picture = image_uint8.transpose(1, 2, 0) if image_uint8.shape[0] == 3 else image_uint8[0]
    plt.figure(figsize=(2.5, 2.5))
    plt.imshow(picture, cmap=None if image_uint8.shape[0] == 3 else "gray", interpolation="nearest")
    plt.axis("off")
    plt.savefig(path, bbox_inches="tight", dpi=120)
    plt.close()
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=sorted(nets.SPECS), required=True)
    parser.add_argument("--index", type=int, help="test-set index")
    parser.add_argument("--random", action="store_true", help="pick a random test image")
    parser.add_argument("--sim", choices=("auto", "icarus", "verilator", "xsim"), default="auto",
                        help="auto = Verilator if installed, else Icarus Verilog")
    parser.add_argument("--xsim", action="store_true", help="same as --sim xsim (Vivado simulator)")
    parser.add_argument("--lanes", type=int, default=32)
    parser.add_argument("--par", type=int, default=32)
    parser.add_argument("--output", type=Path, default=ROOT / "build" / "run")
    args = parser.parse_args()

    spec, layers = qnet.load(args.model)
    _, _, test_x, test_y = datasets.load(spec["dataset"])
    if args.random or args.index is None:
        args.index = int(np.random.default_rng().integers(len(test_x)))
    if not 0 <= args.index < len(test_x):
        parser.error(f"--index must be in [0, {len(test_x) - 1}]")
    classes = datasets.class_names(spec["dataset"])
    image = test_x[args.index]
    label = int(test_y[args.index])
    print(f"=== {args.model} on {spec['dataset']} test image {args.index}: label {label} ({classes[label]}) ===\n")

    # 1. PyTorch float
    float_logits = _float_logits(args.model, spec, image)
    float_class = int(np.argmax(float_logits))
    print(f"[1] PyTorch float model   -> class {float_class} ({classes[float_class]})")
    print("    float logits: " + " ".join(f"{v:7.2f}" for v in float_logits))

    # 2. PyTorch INT8 (golden)
    x = datasets.quantise_input(spec["dataset"], image[None])
    logits, outputs = qnet.int_forward(layers, spec, x, collect=True)
    int_class = int(np.argmax(logits[0]))
    penultimate = outputs[-2][0].ravel()
    print(f"[2] PyTorch INT8 model    -> class {int_class} ({classes[int_class]})")
    print(f"    penultimate INT8 ({penultimate.size} values):")
    for start in range(0, penultimate.size, 16):
        print("      " + _row(penultimate[start:start + 16]))
    print("    final INT8 logits:\n      " + _row(logits[0]))

    # 3. compile the input
    summary = accel_compile.compile_image(args.model, args.index, args.output, args.lanes, args.par)
    png = _save_png(image, args.output / "input.png")
    print(f"\n[3] compiled {len(summary['layers'])} hardware layers into {_display_path(args.output)}/"
          + (f" (image preview: {_display_path(png)})" if png else ""))

    # 4. hardware behavioural simulation
    import shutil

    choice = "xsim" if args.xsim else args.sim
    if choice == "auto":
        choice = "verilator" if shutil.which("verilator") else "icarus"
    simulator = {"xsim": "Vivado xsim", "verilator": "Verilator", "icarus": "Icarus Verilog"}[choice]
    print(f"[4] behavioural simulation of rtl/cnn_accel.sv ({simulator}, L={args.lanes} lanes x P={args.par} channels)")
    result = sim.run(args.output, choice)
    if not result["passed"]:
        print(result["log"].rstrip())
        raise SystemExit("FAIL: hardware simulation did not pass")
    names = [entry["name"] for entry in summary["layers"]]
    for item in result["layers"]:
        status = "ok" if item["match"] == item["count"] else "MISMATCH"
        print(f"    layer {item['layer']} {names[item['layer']]:<12} {item['match']:6d}/{item['count']:<6d} match  "
              f"{item['cycles']:8d} cycles  {status}")

    # 5. compare the last two layers with PyTorch
    hw_pen = np.loadtxt(args.output / "hw_penultimate.txt", dtype=np.int64).ravel()
    hw_logits = np.loadtxt(args.output / "hw_logits.txt", dtype=np.int64).ravel()
    same_pen = np.array_equal(hw_pen, penultimate.astype(np.int64))
    same_logits = np.array_equal(hw_logits, logits[0].astype(np.int64))
    print("\n[5] last two layers, PyTorch INT8 vs hardware")
    print("    PyTorch logits : " + _row(logits[0]))
    print("    hardware logits: " + _row(hw_logits))
    print(f"    penultimate layer identical: {same_pen}   logits identical: {same_logits}")
    hw_class = result["class"]
    ok = result["passed"] and same_pen and same_logits and hw_class == int_class
    print(f"\n{'PASS' if ok else 'FAIL'}: hardware class {hw_class} "
          f"({classes[hw_class] if hw_class is not None else '?'}), PyTorch INT8 class {int_class}, "
          f"label {label}; {result['cycles']} cycles")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
