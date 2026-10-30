#!/usr/bin/env python3
"""Compile a quantised network and one input into cnn_accel memory files.

    python3 python/compile.py --model alexnet --index 1234
    python3 python/compile.py --random-layer 7 --output build/rand7

The output directory holds everything tb_cnn_accel needs: the layer-descriptor
ROM, tap table, weight rows, coefficients, the INT8 image, and the expected
INT8 output of every hardware layer. sim.args carries the matching iverilog
parameter overrides; xsim.args carries the same for xelab.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import nets  # noqa: E402
import qnet  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DESC_WORDS = 32
FIELDS = {
    "type": 0, "relu": 1, "fuse": 2, "in_c": 3, "in_h": 4, "in_w": 5, "out_c": 6,
    "out_h": 7, "out_w": 8, "k": 9, "stride": 10, "pad": 11, "groups": 12, "tap_base": 13,
    "w_base": 14, "coef_base": 15, "row_step": 16, "row_start": 17, "pool_k": 18,
    "pool_s": 19, "pool_h": 20, "pool_w": 21, "plane": 22, "ocg_step": 23,
    "out_size": 24, "last": 25,
}
PIPELINE = 5  # mac_engine stages A..E
FM_LIMIT = 1 << 17  # tb_cnn_accel AW
ROM_LIMIT = 1 << 32  # descriptor ROM base fields
EXPECTED_LIMIT = 1 << 18  # tb_cnn_accel EXP_MAX


def _check(condition: bool, message: str):
    if not condition:
        raise ValueError(message)


def _validate(spec: dict, layers: list[dict], lanes: int, par: int, pool_lanes: int):
    for name, value in (("lanes", lanes), ("par", par), ("pool_lanes", pool_lanes)):
        _check(isinstance(value, (int, np.integer)) and value > 0, f"{name} must be a positive integer")
    _check(pool_lanes <= 9, "pool_lanes must be 1..9")
    _check(par <= 65535, "par exceeds the 16-bit channel counter")
    _check(bool(spec["layers"]) and len(layers) == len(spec["layers"]), "parameter layer count must match the nonempty network")
    _check(spec["layers"][-1]["type"] == "fc", "the last layer must be fully connected")
    _check(len(spec["input"]) == 3 and all(isinstance(v, (int, np.integer)) and v > 0 for v in spec["input"]),
           "input must be a positive CHW shape")
    for layer in spec["layers"]:
        _check(layer["type"] in ("conv", "fc"), "unknown layer type")
        _check(isinstance(layer["out"], (int, np.integer)) and 1 <= layer["out"] <= 65535,
               "output channels must fit the 16-bit counter")
        if layer["type"] == "conv":
            for key, low, high in (("k", 1, 15), ("stride", 1, 255), ("pad", 0, 255)):
                _check(isinstance(layer[key], (int, np.integer)) and low <= layer[key] <= high,
                       f"conv {key} is outside the hardware range {low}..{high}")
            if layer.get("pool"):
                _check(len(layer["pool"]) == 2 and all(isinstance(v, (int, np.integer)) and 1 <= v <= 255 for v in layer["pool"]),
                       "pool kernel and stride must be in 1..255")
    geometry = nets.geometry(spec)
    for index, (layer, params, info) in enumerate(zip(spec["layers"], layers, geometry)):
        _check(all(v > 0 for v in info["conv"] + info["out"]), f"layer {index}: empty output geometry")
        _check(int(np.prod(info["in"])) <= FM_LIMIT, f"layer {index}: input exceeds the 17-bit feature address space")
        shape = ((layer["out"], info["in"][0], layer["k"], layer["k"])
                 if layer["type"] == "conv" else (layer["out"], int(np.prod(info["in"]))))
        for key, expected, low, high in (
            ("weight", shape, -128, 127), ("bias", (layer["out"],), -2**31, 2**31 - 1),
            ("multiplier", (layer["out"],), 0, 2**31 - 1), ("shift", (layer["out"],), 0, 63),
        ):
            values = np.asarray(params[key])
            _check(values.shape == expected and np.issubdtype(values.dtype, np.integer),
                   f"layer {index}: {key} must be an integer array of shape {expected}")
            _check(np.all((values >= low) & (values <= high)), f"layer {index}: {key} outside [{low}, {high}]")
    qnet.check_accumulator_bound(layers)
    return geometry


def _reduction(layer: dict, info: dict):
    """(ic, ky, kx, offset) of every reduction term, in PyTorch weight order."""

    if layer["type"] == "conv":
        channels, height, width = info["in"]
        k = layer["k"]
        ic, ky, kx = np.meshgrid(np.arange(channels), np.arange(k), np.arange(k), indexing="ij")
        ic, ky, kx = ic.ravel(), ky.ravel(), kx.ravel()
        return ic, ky, kx, ic * height * width + ky * width + kx, k * k
    size = int(np.prod(info["in"]))
    ic = np.arange(size)
    zero = np.zeros(size, dtype=np.int64)
    return ic, zero, zero, ic, 1


def build(spec: dict, layers: list[dict], lanes: int, par: int,
          fuse: bool = True, flatten: bool = True, pool_lanes: int = 9,
          fm_replicas: int = 0) -> dict:
    """Lay out every hardware layer. Returns descriptor words and ROM contents."""

    geometry = _validate(spec, layers, lanes, par, pool_lanes)
    if fm_replicas:
        _check(fm_replicas == lanes and par == 1 and not fuse and pool_lanes == 1,
               "replicated feature RAM mode requires FM_REPLICAS=lanes, par=1, --no-fuse, and --pool-lanes=1")
    hw = []
    taps, weights, bias, mult, shift = [], [], [], [], []
    tap_base = w_base = coef_base = 0
    for index, (layer, params, info) in enumerate(zip(spec["layers"], layers, geometry)):
        last = index == len(spec["layers"]) - 1
        ic, ky, kx, offset, taps_per_channel = _reduction(layer, info)
        terms = len(ic)
        out_c = layer["out"]
        n_ocg = math.ceil(out_c / par)
        if flatten or layer["type"] == "fc":
            groups = math.ceil(terms / lanes)
            group_of = np.arange(terms) // lanes
            lane_of = np.arange(terms) % lanes
        else:
            per_channel = math.ceil(taps_per_channel / lanes)
            groups = (terms // taps_per_channel) * per_channel
            tap = np.arange(terms) % taps_per_channel
            group_of = ic * per_channel + tap // lanes
            lane_of = tap % lanes

        _check(1 <= groups <= 65535, "reduction groups exceed the 16-bit counter")

        _check(int(offset.max()) < 2**20, "tap offset exceeds 20 bits")
        table = np.zeros((groups, lanes), dtype=np.uint32)
        table[group_of, lane_of] = (1 << 31) | (kx.astype(np.uint32) << 24) | (ky.astype(np.uint32) << 20) | offset.astype(np.uint32)
        taps.append(table)

        matrix = np.zeros((n_ocg * par, terms), dtype=np.int8)
        matrix[:out_c] = params["weight"].reshape(out_c, -1)
        rows = np.zeros((n_ocg, groups, par, lanes), dtype=np.int8)
        rows[:, group_of, :, lane_of] = matrix.reshape(n_ocg, par, terms).transpose(2, 0, 1)
        weights.append(rows.reshape(n_ocg * groups, par * lanes))

        def padded(values, fill):
            out = np.full(n_ocg * par, fill, dtype=np.int64)
            out[:out_c] = values
            return out.reshape(n_ocg, par)

        bias.append(padded(params["bias"], 0))
        mult.append(padded(params["multiplier"], 0))
        shift.append(padded(params["shift"], 1))

        if layer["type"] == "conv":
            channels, height, width = info["in"]
            k, stride, pad = layer["k"], layer["stride"], layer["pad"]
            _, full_h, full_w = info["conv"]
        else:
            channels, height, width = int(np.prod(info["in"])), 1, 1
            k, stride, pad, full_h, full_w = 1, 1, 0, 1, 1
        pool = layer.get("pool") if layer["type"] == "conv" else None
        fused = bool(pool) and fuse
        entry = {
            "name": f"{layer['type']}{index + 1}" + ("+pool" if fused else ""),
            "type": 0, "relu": int(layer["relu"]), "fuse": int(fused),
            "in_c": channels, "in_h": height, "in_w": width, "out_c": out_c,
            "k": k, "stride": stride, "pad": pad, "groups": groups,
            "tap_base": tap_base, "w_base": w_base, "coef_base": coef_base,
            "row_step": stride * width, "row_start": -pad * width,
            "pool_k": 1, "pool_s": 1, "pool_h": 1, "pool_w": 1,
            "spec_index": index, "stage": "pool" if fused else "conv",
        }
        if fused:
            pool_k, pool_s = pool
            _, pool_h, pool_w = info["out"]
            # Dead-output elimination: rows/columns no pool window reads are never computed.
            entry.update(out_h=(pool_h - 1) * pool_s + pool_k, out_w=(pool_w - 1) * pool_s + pool_k,
                         pool_k=pool_k, pool_s=pool_s, pool_h=pool_h, pool_w=pool_w,
                         plane=pool_h * pool_w, out_size=out_c * pool_h * pool_w)
            _check(math.ceil(pool_k / pool_s) <= 2, "fused pool needs ceil(k/s) <= SPAN=2")
        else:
            entry.update(out_h=full_h, out_w=full_w, plane=full_h * full_w,
                         out_size=out_c * full_h * full_w)
        entry["ocg_step"] = par * entry["plane"]
        _check(entry["out_size"] <= FM_LIMIT, "output exceeds the 17-bit feature address space")
        entry["cycles_model"] = n_ocg * entry["out_h"] * entry["out_w"] * groups
        _check(k <= 15 and max(height, width, entry["out_h"], entry["out_w"]) <= 255,
               "kernel or map size exceeds descriptor field width")
        hw.append(entry)
        tap_base += groups
        w_base += n_ocg * groups
        coef_base += n_ocg

        if pool and not fuse:
            pool_k, pool_s = pool
            _, pool_h, pool_w = info["out"]
            _check(out_c <= 255, "pool engine channel field is 8 bits")
            _check(out_c * full_h * full_w <= 2**16, "unfused pool exceeds its 16-bit feature address space")
            _check(pool_k * pool_k <= 255, "unfused pool window exceeds its 8-bit tap counter")
            hw.append({
                "name": f"pool{index + 1}", "type": 1, "relu": 0, "fuse": 0,
                "in_c": out_c, "in_h": full_h, "in_w": full_w, "out_c": out_c,
                "out_h": pool_h, "out_w": pool_w, "k": pool_k, "stride": pool_s, "pad": 0,
                "groups": 0, "tap_base": 0, "w_base": 0, "coef_base": 0, "row_step": 0,
                "row_start": 0, "pool_k": pool_k, "pool_s": pool_s, "pool_h": pool_h,
                "pool_w": pool_w, "plane": pool_h * pool_w, "ocg_step": 0,
                "out_size": out_c * pool_h * pool_w, "spec_index": index, "stage": "pool",
                "cycles_model": out_c * pool_h * pool_w * math.ceil(pool_k * pool_k / pool_lanes),
            })
        hw[-1]["last"] = int(last)
    for entry in hw:
        entry.setdefault("last", 0)
    _check(hw[-1]["plane"] == 1, "the last layer must be fully connected")
    _check(len(hw) <= 256, "network exceeds the 8-bit layer counter")
    _check(max(tap_base, w_base, coef_base) <= ROM_LIMIT, "network exceeds the 32-bit ROM base fields")
    _check(sum(entry["out_size"] for entry in hw) <= EXPECTED_LIMIT, "expected outputs exceed testbench memory")
    return {
        "layers": hw,
        "taps": np.concatenate(taps),
        "weights": np.concatenate(weights),
        "bias": np.concatenate(bias),
        "mult": np.concatenate(mult),
        "shift": np.concatenate(shift),
        "lanes": lanes, "par": par, "fuse": fuse, "flatten": flatten, "pool_lanes": pool_lanes,
        "fm_replicas": fm_replicas,
    }


def reference_outputs(spec: dict, layers: list[dict], x_int8: np.ndarray) -> list[dict]:
    """INT8 output of every spec layer before and after its pool (PyTorch)."""

    import torch
    import torch.nn.functional as F

    current = torch.from_numpy(np.asarray(x_int8, dtype=np.float64))[None]
    outputs = []
    for layer, params in zip(spec["layers"], layers):
        weight = torch.from_numpy(params["weight"].astype(np.float64))
        if layer["type"] == "conv":
            acc = F.conv2d(current, weight, None, layer["stride"], layer["pad"])
        else:
            acc = current.reshape(1, -1) @ weight.reshape(weight.shape[0], -1).T
        view = (1, -1) + (1,) * (acc.dim() - 2)
        acc = acc.round().to(torch.int64) + torch.as_tensor(params["bias"], dtype=torch.int64).view(view)
        value = qnet.requant(acc, params["multiplier"], params["shift"], layer["relu"]).to(torch.float64)
        record = {"conv": value[0].to(torch.int8).numpy()}
        if layer["type"] == "conv" and layer.get("pool"):
            value = F.max_pool2d(value, *layer["pool"])
        record["pool"] = value[0].to(torch.int8).numpy()
        outputs.append(record)
        current = value
    final = qnet.int_forward(layers, spec, x_int8[None])
    _check(np.array_equal(final[0], outputs[-1]["pool"]), "compiler reference disagrees with qnet")
    return outputs


def _hex_rows(rows: np.ndarray, digits: int) -> str:
    """One memory word per row; element 0 of each row is the least significant."""

    mask = (1 << (digits * 4)) - 1
    lines = []
    for row in rows:
        lines.append("".join(f"{int(value) & mask:0{digits}x}" for value in row[::-1]))
    return "\n".join(lines) + "\n"


def _hex_bytes(rows: np.ndarray) -> str:
    data = np.ascontiguousarray(rows[:, ::-1]).astype(np.uint8)
    return "\n".join(line.tobytes().hex() for line in data) + "\n"


def write(directory: Path, design: dict, x_int8: np.ndarray, outputs: list[dict], meta: dict):
    directory.mkdir(parents=True, exist_ok=True)
    hw = design["layers"]
    desc = np.zeros((len(hw), DESC_WORDS), dtype=np.int64)
    for row, entry in zip(desc, hw):
        for name, field in FIELDS.items():
            row[field] = entry[name]
    (directory / "desc.mem").write_text("\n".join(f"{int(v) & 0xFFFFFFFF:08x}" for v in desc.ravel()) + "\n")
    (directory / "tap.mem").write_text(_hex_rows(design["taps"], 8))
    (directory / "w.mem").write_text(_hex_bytes(design["weights"]))
    (directory / "bias.mem").write_text(_hex_rows(design["bias"], 8))
    (directory / "mult.mem").write_text(_hex_rows(design["mult"], 8))
    (directory / "shift.mem").write_text(_hex_rows(design["shift"], 2))
    image = np.asarray(x_int8, dtype=np.int8).ravel()
    (directory / "image.mem").write_text("\n".join(f"{int(v) & 0xFF:02x}" for v in image) + "\n")

    expected, index = [], []
    for entry in hw:
        values = outputs[entry["spec_index"]][entry["stage"]].ravel()
        _check(values.size == entry["out_size"], f"{entry['name']}: size mismatch")
        index.extend([sum(len(v) for v in expected), values.size])
        expected.append(values)
    flat = np.concatenate(expected)
    (directory / "exp.mem").write_text("\n".join(f"{int(v) & 0xFF:02x}" for v in flat) + "\n")
    (directory / "exp_index.mem").write_text("\n".join(f"{v:08x}" for v in index) + "\n")

    fm_depth = max([image.size] + [entry["out_size"] for entry in hw]
                   + [entry["in_c"] * entry["in_h"] * entry["in_w"] for entry in hw])
    prediction = int(np.argmax(outputs[-1]["pool"]))
    label = meta.get("label")
    sizes = [len(hw), len(design["weights"]), len(design["taps"]), len(design["bias"]),
             image.size, flat.size, design["lanes"], design["par"], prediction,
             -1 if label is None else int(label), fm_depth]
    sizes += [0] * (16 - len(sizes))
    (directory / "sizes.mem").write_text("\n".join(f"{v & 0xFFFFFFFF:08x}" for v in sizes) + "\n")

    params = {
        "L": design["lanes"], "P": design["par"], "POOL_LANES": design["pool_lanes"], "MAX_LAYERS": max(16, len(hw)),
        "FM_DEPTH": max(fm_depth, 1024), "W_ROWS": len(design["weights"]),
        "T_ROWS": len(design["taps"]), "C_ROWS": len(design["bias"]),
        "FM_REPLICAS": design["fm_replicas"], "ENABLE_FUSE": int(design["fuse"]),
        "TIMEOUT_CYCLES": 2 * (sum(entry["cycles_model"] + (5 if entry["type"] == 1 else 9)
                                     for entry in hw)) + 10000,
        "RW": max(20, (max(len(design["weights"]), len(design["taps"]), len(design["bias"])) - 1).bit_length()),
    }
    mem_dir = str(directory.resolve().relative_to(ROOT)) + "/" if directory.resolve().is_relative_to(ROOT) else str(directory.resolve()) + "/"
    (directory / "sim.args").write_text(
        " ".join(f"-Ptb_cnn_accel.{k}={v}" for k, v in params.items())
        + f" '-Ptb_cnn_accel.MEM_DIR=\"{mem_dir}\"'" + "\n")
    (directory / "xsim.args").write_text(
        " ".join(f"-generic_top {k}={v}" for k, v in params.items()) + "\n")
    # Tcl can source this directly; no JSON package is required on the lab machine.
    (directory / "params.tcl").write_text(
        "set accel_generics {" + " ".join(f"{k}={v}" for k, v in params.items()) + "}\n")

    penultimate = outputs[-2]["pool"].ravel() if len(outputs) > 1 else np.array([])
    summary = dict(meta)
    summary.update({
        "prediction": prediction,
        "logits": [int(v) for v in outputs[-1]["pool"].ravel()],
        "penultimate": [int(v) for v in penultimate],
        "lanes": design["lanes"], "par": design["par"],
        "fuse": design["fuse"], "flatten": design["flatten"],
        "params": params,
        "layers": [{k: v for k, v in entry.items()} for entry in hw],
    })
    (directory / "reference.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def compile_image(name: str, index: int, output: Path, lanes: int = 32, par: int = 32,
                  fuse: bool = True, flatten: bool = True, pool_lanes: int = 9,
                  fm_replicas: int = 0) -> dict:
    import datasets

    spec, layers = qnet.load(name)
    _, _, test_x, test_y = datasets.load(spec["dataset"])
    _check(0 <= index < len(test_x), f"test index must be in [0, {len(test_x) - 1}]")
    x = datasets.quantise_input(spec["dataset"], test_x[index:index + 1])[0]
    design = build(spec, layers, lanes, par, fuse, flatten, pool_lanes, fm_replicas)
    outputs = reference_outputs(spec, layers, x)
    meta = {"model": name, "dataset": spec["dataset"], "index": index,
            "label": int(test_y[index]), "classes": list(datasets.class_names(spec["dataset"]))}
    return write(output, design, x, outputs, meta)


def random_layer(seed: int):
    """A random conv(+pool) followed by FC: exercises kernel, stride, pad, and pool corners."""

    rng = np.random.default_rng(seed)
    channels = int(rng.integers(1, 9))
    size = int(rng.integers(5, 20))
    k = int(rng.choice([1, 2, 3, 5, 7, 11]))
    k = min(k, size)
    stride = int(rng.integers(1, 4))
    pad = int(rng.integers(0, min(k, 3)))
    out = int(rng.integers(1, 40))
    conv_size = nets.conv_out(size, k, stride, pad)
    pool = None
    if conv_size >= 3 and rng.random() < 0.6:
        pool = [(2, 2), (3, 2), (2, 1), (3, 3)][int(rng.integers(0, 4))]
        if pool[0] > conv_size:
            pool = None
    spec = {
        "dataset": "random",
        "input": (channels, size, size),
        "layers": [nets.conv(out, k, stride, pad, pool, relu=bool(rng.random() < 0.8)),
                   nets.fc(int(rng.integers(1, 20)), relu=False)],
    }
    layers = []
    for layer, info in zip(spec["layers"], nets.geometry(spec)):
        fan_in = info["in"][0] * (layer["k"] ** 2 if layer["type"] == "conv" else info["in"][1] * info["in"][2])
        shape = (layer["out"], info["in"][0], layer["k"], layer["k"]) if layer["type"] == "conv" else (layer["out"], fan_in)
        layers.append({
            "weight": rng.integers(-127, 128, size=shape).astype(np.int8),
            "bias": rng.integers(-5000, 5000, size=layer["out"]).astype(np.int32),
            "multiplier": rng.integers(1, 2**31 - 1, size=layer["out"]).astype(np.int32),
            "shift": rng.integers(30, 47, size=layer["out"]).astype(np.int32),
        })
    qnet.check_accumulator_bound(layers)
    x = rng.integers(-128, 128, size=spec["input"]).astype(np.int8)
    return spec, layers, x


def compile_random(seed: int, output: Path, lanes: int = 32, par: int = 32, fuse: bool = True,
                   flatten: bool = True, pool_lanes: int = 9, fm_replicas: int = 0) -> dict:
    spec, layers, x = random_layer(seed)
    design = build(spec, layers, lanes, par, fuse, flatten, pool_lanes, fm_replicas)
    outputs = reference_outputs(spec, layers, x)
    meta = {"model": f"random{seed}", "dataset": "random", "index": seed, "label": None,
            "spec": json.loads(json.dumps(spec))}
    return write(output, design, x, outputs, meta)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=sorted(nets.SPECS))
    parser.add_argument("--index", type=int, default=0, help="test-set image index")
    parser.add_argument("--random-layer", type=int, metavar="SEED")
    parser.add_argument("--output", type=Path, default=ROOT / "build" / "run")
    parser.add_argument("--lanes", type=int, default=32)
    parser.add_argument("--par", type=int, default=32)
    parser.add_argument("--pool-lanes", type=int, default=9)
    parser.add_argument("--fm-replicas", type=int, default=0,
                        help="enable one replicated synchronous feature RAM per MAC lane")
    parser.add_argument("--no-fuse", action="store_true")
    parser.add_argument("--no-flatten", action="store_true")
    args = parser.parse_args()
    if args.random_layer is not None:
        summary = compile_random(args.random_layer, args.output, args.lanes, args.par,
                                 not args.no_fuse, not args.no_flatten, args.pool_lanes,
                                 args.fm_replicas)
    elif args.model:
        summary = compile_image(args.model, args.index, args.output, args.lanes, args.par,
                                not args.no_fuse, not args.no_flatten, args.pool_lanes,
                                args.fm_replicas)
    else:
        parser.error("pass --model or --random-layer")
    print(f"compiled {summary['model']} input {summary['index']} -> {args.output} "
          f"(prediction {summary['prediction']}, label {summary['label']})")


if __name__ == "__main__":
    main()
