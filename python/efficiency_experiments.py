#!/usr/bin/env python3
"""First-pass AlexNet efficiency experiments; NumPy-only inference.

This script keeps experimental results under build/efficiency. It evaluates
structured output-channel pruning and post-training mixed weight precision
against the checked-in INT8 model. It also compares activation word-read counts
for CHW and channel-grouped HWC tap orderings. The HWC result is an analytical
memory-port estimate, not synthesized RTL or an energy measurement.

Example:
    python3 python/efficiency_experiments.py --count 256
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

import datasets  # noqa: E402
import fixed  # noqa: E402
import nets  # noqa: E402


def load_model():
    meta = json.loads((ROOT / "models/alexnet/metrics.json").read_text())
    blob = np.load(ROOT / "models/alexnet/quantized.npz")
    layers = []
    for index in range(len(nets.SPECS["alexnet"]["layers"])):
        layers.append({key: blob[f"l{index}_{key}"].copy()
                       for key in ("weight", "bias", "multiplier", "shift")})
    return meta, layers


def conv_acc(x: np.ndarray, weight: np.ndarray, stride: int, pad: int) -> np.ndarray:
    """Exact int32 convolution accumulation, in NCHW and OIHW order."""
    batch, channels, height, width = x.shape
    out_channels, _, kernel, _ = weight.shape
    padded = np.pad(x.astype(np.int32), ((0, 0), (0, 0), (pad, pad), (pad, pad)))
    windows = np.lib.stride_tricks.sliding_window_view(padded, (kernel, kernel), axis=(2, 3))
    out_h = (height + 2 * pad - kernel) // stride + 1
    out_w = (width + 2 * pad - kernel) // stride + 1
    result = np.empty((batch, out_channels, out_h, out_w), dtype=np.int32)
    matrix = weight.reshape(out_channels, -1).astype(np.int32).T
    # Process one output row at a time to cap the temporary patch matrix size.
    for oy in range(out_h):
        patches = windows[:, :, oy * stride, ::stride, :, :]
        patches = patches.transpose(0, 2, 1, 3, 4).reshape(batch * out_w, -1)
        acc = patches @ matrix
        result[:, :, oy, :] = acc.reshape(batch, out_w, out_channels).transpose(0, 2, 1)
    return result


def max_pool(x: np.ndarray, kernel: int, stride: int) -> np.ndarray:
    windows = np.lib.stride_tricks.sliding_window_view(x, (kernel, kernel), axis=(2, 3))
    return windows[:, :, ::stride, ::stride, :, :].max(axis=(-1, -2))


def requant(acc: np.ndarray, params: dict, relu: bool) -> np.ndarray:
    shape = (1, -1) + (1,) * (acc.ndim - 2)
    multiplier = params["multiplier"].astype(np.int64).reshape(shape)
    shift = params["shift"].astype(np.int64).reshape(shape)
    value = acc.astype(np.int64) + params["bias"].astype(np.int64).reshape(shape)
    product = value * multiplier
    magnitude = (np.abs(product) + (np.int64(1) << (shift - 1))) >> shift
    rounded = np.where(product < 0, -magnitude, magnitude)
    result = np.clip(rounded, -128, 127)
    if relu:
        result = np.maximum(result, 0)
    return result.astype(np.int8)


def predict(layers: list[dict], spec: dict, images: np.ndarray) -> tuple[np.ndarray, list[float], list[float]]:
    """Run the integer model without PyTorch and return predictions and zero rates."""
    x = datasets.quantise_input(spec["dataset"], images)
    if x.ndim == 3:
        x = x[None]
    input_zero_rates = []
    output_zero_rates = []
    for layer, params in zip(spec["layers"], layers):
        input_zero_rates.append(float(np.mean(x == 0)))
        if layer["type"] == "conv":
            acc = conv_acc(x, params["weight"], layer["stride"], layer["pad"])
        else:
            acc = x.reshape(x.shape[0], -1).astype(np.int32) @ params["weight"].reshape(
                params["weight"].shape[0], -1).astype(np.int32).T
        x = requant(acc, params, layer["relu"])
        if layer["type"] == "conv" and layer["pool"]:
            x = max_pool(x, *layer["pool"])
        output_zero_rates.append(float(np.mean(x == 0)))
    return x.argmax(axis=1), input_zero_rates, output_zero_rates


def validation_sample(count: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    train_x, train_y, _, _ = datasets.load("cifar10")
    # Recreate the held-out training split used by train.py (seed 861 by default).
    order = np.random.default_rng(seed).permutation(len(train_x))
    indices = order[:5000]
    take = np.random.default_rng(seed + 1).choice(indices, size=min(count, len(indices)), replace=False)
    return train_x[take], train_y[take]


def cycle_estimate(spec: dict, lanes: int = 32, par: int = 32) -> int:
    total = 0
    for layer, info in zip(spec["layers"], nets.geometry(spec)):
        if layer["type"] == "conv":
            if layer["pool"]:
                pk, ps = layer["pool"]
                _, oh, ow = info["out"]
                out_h, out_w = (oh - 1) * ps + pk, (ow - 1) * ps + pk
            else:
                _, out_h, out_w = info["conv"]
            terms = info["in"][0] * layer["k"] * layer["k"]
        else:
            out_h = out_w = 1
            terms = int(np.prod(info["in"]))
        total += ((layer["out"] + par - 1) // par) * out_h * out_w * ((terms + lanes - 1) // lanes) + 9
    return total


def prune_conv2(layers: list[dict], spec: dict, keep_count: int) -> tuple[list[dict], dict, list[int]]:
    result = [{key: value.copy() for key, value in layer.items()} for layer in layers]
    reduced_spec = copy.deepcopy(spec)
    weight = result[1]["weight"]
    importance = np.abs(weight.astype(np.int32)).sum(axis=(1, 2, 3))
    keep = np.sort(np.argsort(-importance, kind="stable")[:keep_count])
    drop = np.ones(weight.shape[0], dtype=bool)
    drop[keep] = False
    result[1]["weight"] = result[1]["weight"][keep]
    for key in ("bias", "multiplier", "shift"):
        result[1][key] = result[1][key][keep]
    result[2]["weight"] = result[2]["weight"][:, keep]
    reduced_spec["layers"][1]["out"] = keep_count
    return result, reduced_spec, keep.tolist()


def quantize_weight_bits(layers: list[dict], metrics: dict, bitwidths: list[int]) -> list[dict]:
    """Re-quantize dequantized INT8 weights to per-layer 4/6/8-bit weights.

    Activations stay INT8. Existing quantized weights approximate the original
    floating weights, so this is a post-training screening sweep.
    """
    scales = metrics["output_scales"]
    input_scale = float(metrics["input_scale"])
    result = []
    for index, (source, bits) in enumerate(zip(layers, bitwidths)):
        if bits == 8:
            result.append({key: value.copy() for key, value in source.items()})
            input_scale = float(scales[index])
            continue
        q8 = source["weight"].astype(np.int32)
        old_ratio = source["multiplier"].astype(np.float64) / np.exp2(source["shift"].astype(np.float64))
        old_scale = old_ratio * float(scales[index]) / input_scale
        weight_real = q8.reshape(q8.shape[0], -1) * old_scale[:, None]
        bias_real = source["bias"].astype(np.float64) * input_scale * old_scale
        qmax = (1 << (bits - 1)) - 1
        peaks = np.max(np.abs(weight_real), axis=1)
        weight_scale = np.where(peaks == 0, 1.0, peaks / qmax)
        qweight = np.clip(np.floor(np.abs(weight_real / weight_scale[:, None]) + 0.5)
                          * np.sign(weight_real), -qmax, qmax).astype(np.int8)
        qbias = np.floor(np.abs(bias_real / (input_scale * weight_scale)) + 0.5)
        qbias = (qbias * np.sign(bias_real)).astype(np.int32)
        multiplier, shift = fixed.choose_multiplier(input_scale * weight_scale / float(scales[index]))
        result.append({"weight": qweight.reshape(source["weight"].shape), "bias": qbias,
                       "multiplier": multiplier, "shift": shift})
        input_scale = float(scales[index])
    return result


def hwc_read_profile(spec: dict, lanes: int = 32) -> list[dict]:
    """Estimate distinct activation words per cycle under three tap orderings."""
    rows = []
    for index, (layer, info) in enumerate(zip(spec["layers"], nets.geometry(spec))):
        if layer["type"] != "conv":
            continue
        channels, _, _ = info["in"]
        k = layer["k"]
        # Current compiler order is input-channel major, then kernel row/column.
        current = [(ic // lanes, ky, kx)
                   for ic in range(channels) for ky in range(k) for kx in range(k)]
        # Group taps by spatial position and a contiguous channel tile. A single
        # HWC word supplies the L adjacent channels for one (tile, ky, kx).
        reordered = [(ic // lanes, ky, kx)
                     for ky in range(k) for kx in range(k) for ic in range(channels)]

        def profile(terms):
            counts = [len(set(terms[start:start + lanes])) for start in range(0, len(terms), lanes)]
            return {"mean": float(np.mean(counts)), "max": int(max(counts))}

        rows.append({"layer": f"conv{index + 1}", "input_channels": channels,
                     "kernel": k, "chw_read_words_per_cycle": lanes,
                     "hwc_current_order": profile(current),
                     "hwc_spatial_major": profile(reordered)})
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=256, help="held-out validation examples")
    parser.add_argument("--seed", type=int, default=861)
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be positive")

    metrics, baseline = load_model()
    spec = copy.deepcopy(nets.SPECS["alexnet"])
    images, labels = validation_sample(args.count, args.seed)
    start = time.perf_counter()
    baseline_pred, input_zero_rates, output_zero_rates = predict(baseline, spec, images)
    baseline_time = time.perf_counter() - start
    baseline_accuracy = float(np.mean(baseline_pred == labels))
    print(f"Baseline: {baseline_accuracy:.4f} on {len(labels)} validation examples; "
          f"{nets.count_macs(spec):,} MACs, {nets.count_weights(spec):,} weights, "
          f"{cycle_estimate(spec):,} estimated cycles; NumPy reference {baseline_time:.1f}s")

    pruning = []
    for keep_count in (96, 64, 32):
        candidate, small_spec, keep = prune_conv2(baseline, spec, keep_count)
        prediction, _, _ = predict(candidate, small_spec, images)
        pruning.append({"conv2_channels_kept": keep_count, "kept_indices": keep,
                        "accuracy": float(np.mean(prediction == labels)),
                        "macs": nets.count_macs(small_spec), "weights": nets.count_weights(small_spec),
                        "estimated_cycles_l32p32": cycle_estimate(small_spec)})
        print(f"Prune conv2 to {keep_count:3d}: acc {pruning[-1]['accuracy']:.4f}, "
              f"{pruning[-1]['macs']:,} MACs, {pruning[-1]['weights']:,} weights, "
              f"{pruning[-1]['estimated_cycles_l32p32']:,} cycles")

    mixed = []
    for bits in (6, 4):
        candidate = quantize_weight_bits(baseline, metrics, [bits] * len(baseline))
        prediction, _, _ = predict(candidate, spec, images)
        mixed.append({"policy": f"uniform_w{bits}", "bits": [bits] * len(baseline),
                      "accuracy": float(np.mean(prediction == labels)),
                      "weight_bytes_packed": int(sum(layer["weight"].size * bits for layer in candidate) // 8)})
        print(f"Uniform W{bits}: acc {mixed[-1]['accuracy']:.4f}, "
              f"{mixed[-1]['weight_bytes_packed']:,} packed weight bytes (vs "
              f"{nets.count_weights(spec):,} INT8 bytes)")

    layer_sensitivity = []
    for index in range(len(baseline)):
        policy = [8] * len(baseline)
        policy[index] = 4
        candidate = quantize_weight_bits(baseline, metrics, policy)
        prediction, _, _ = predict(candidate, spec, images)
        layer_sensitivity.append({"layer": index, "bits": policy,
                                  "accuracy": float(np.mean(prediction == labels)),
                                  "delta_from_baseline": float(np.mean(prediction == labels) - baseline_accuracy)})
        print(f"Only layer {index} at W4: acc {layer_sensitivity[-1]['accuracy']:.4f}, "
              f"delta {layer_sensitivity[-1]['delta_from_baseline']:+.4f}")

    weight_zero_rates = [float(np.mean(layer["weight"] == 0)) for layer in baseline]
    sparse_layers = []
    for index, (weight_zero, activation_zero) in enumerate(zip(weight_zero_rates, input_zero_rates)):
        # Independence gives an upper-level opportunity estimate, not an exact
        # count of pairs: SCNN's compressed execution would need the actual
        # activation/weight coordinates and their matching logic.
        dense_pair_fraction = (1.0 - weight_zero) * (1.0 - activation_zero)
        fan_in = int(baseline[index]["weight"].reshape(baseline[index]["weight"].shape[0], -1).shape[1])
        index_bits = max(1, int(np.ceil(np.log2(fan_in))))
        packed_ratio = (1.0 - weight_zero) * (8 + index_bits) / 8
        sparse_layers.append({
            "layer": index,
            "dense_macs": nets.geometry(spec)[index]["macs"],
            "weight_zero_fraction": weight_zero,
            "activation_zero_fraction": activation_zero,
            "estimated_skippable_mac_fraction_independence": 1.0 - dense_pair_fraction,
            "csr_value_plus_index_to_dense_storage_ratio": float(packed_ratio),
            "csr_index_bits_per_nonzero": index_bits,
        })
    sparse_total_macs = sum(row["dense_macs"] for row in sparse_layers)
    sparse_estimated_skips = sum(row["dense_macs"] * row["estimated_skippable_mac_fraction_independence"]
                                 for row in sparse_layers)
    sparse_summary = {"dense_macs": sparse_total_macs,
                      "estimated_skippable_macs": int(round(sparse_estimated_skips)),
                      "estimated_skippable_fraction": float(sparse_estimated_skips / sparse_total_macs)}
    print("SCNN sparsity screen (estimated skipped MACs; weight CSR storage ratio):")
    for row in sparse_layers:
        print(f"  layer {row['layer']}: W0 {row['weight_zero_fraction']:.1%}, "
              f"A0 {row['activation_zero_fraction']:.1%}, "
              f"skip~{row['estimated_skippable_mac_fraction_independence']:.1%}, "
              f"CSR/dense~{row['csr_value_plus_index_to_dense_storage_ratio']:.2f}x")
    print(f"  MAC-weighted estimate: {sparse_summary['estimated_skippable_fraction']:.1%} of "
          f"{sparse_total_macs:,} MACs (not a cycle/energy prediction)")

    report = {
        "workload": "alexnet-cifar10",
        "validation_count": len(labels),
        "validation_seed": args.seed,
        "baseline": {"accuracy": baseline_accuracy, "macs": nets.count_macs(spec),
                     "weights": nets.count_weights(spec), "estimated_cycles_l32p32": cycle_estimate(spec),
                     "activation_input_zero_fraction": input_zero_rates,
                     "activation_output_zero_fraction": output_zero_rates,
                     "numpy_seconds": baseline_time},
        "network_slimming_screen": {
            "method": "post-training L1 filter ranking and channel excision; no sparsity-regularized retraining",
            "candidates": pruning},
        "mixed_precision_screen": {
            "method": "post-training W4/W6 quantization from checked-in INT8 weights; activations remain INT8",
            "uniform": mixed, "single_layer_w4_sensitivity": layer_sensitivity},
        "scnn_sparse_execution_screen": {
            "method": "measured INT8 zero fractions plus independence-based paired-MAC and CSR storage estimates",
            "layers": sparse_layers, "total": sparse_summary},
        "eyeriss_v2_hwc_screen": {
            "method": "analytical unique wide activation-word reads; no RTL synthesis or energy estimate",
            "profiles": hwc_read_profile(spec)},
        "notes": [
            "Validation accuracies use a subset of the held-out training split, not the CIFAR-10 test set.",
            "Mixed precision results require packed-weight RTL before the storage estimates are realized.",
            "SCNN MAC savings assume zero-skipping over both operands; current dense RTL has no compressed sparse path.",
            "HWC profiles assume L adjacent channels fit in one wide word; actual BRAM banking and pool writes need RTL mapping.",
            "Cycle counts use the project's analytical model and are not synthesized timing results.",
        ],
    }
    output = ROOT / "build/efficiency"
    output.mkdir(parents=True, exist_ok=True)
    (output / "alexnet_first_pass.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Saved {output / 'alexnet_first_pass.json'}")


if __name__ == "__main__":
    main()
