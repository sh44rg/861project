#!/usr/bin/env python3
"""Ablation study and MAC-array sweep, measured in behavioural simulation.

    python3 python/sweep.py --model alexnet

Ablation: each row adds one optimisation to the previous one, on the same RTL
(only parameters and compiler options change). Sweep: the final design at
several array sizes. Each configuration is simulated on the same test image
and must stay bit-exact. Configurations whose run would exceed --max-sim
cycles are not simulated; their cycles come from the exact cycle model, which
is checked against every simulated configuration first.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import compile as accel_compile  # noqa: E402
import nets  # noqa: E402
import sim  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MAC_OVERHEAD = 9   # pipeline fill (5) + load/go/run/next sequencing (4)
POOL_OVERHEAD = 5

ABLATION = (
    ("A0", "Scalar baseline: 1 multiplier, separate pool pass", dict(lanes=1, par=1, pool_lanes=1, fuse=False, flatten=False)),
    ("A1", "+ 32 lanes over one channel's kernel taps", dict(lanes=32, par=1, pool_lanes=9, fuse=False, flatten=False)),
    ("A2", "+ 32 output channels share each activation read", dict(lanes=32, par=32, pool_lanes=9, fuse=False, flatten=False)),
    ("A3", "+ flattened channel x kernel reduction", dict(lanes=32, par=32, pool_lanes=9, fuse=False, flatten=True)),
    ("A4", "+ fused max-pool with dead-output elimination", dict(lanes=32, par=32, pool_lanes=9, fuse=True, flatten=True)),
)
SWEEP = ((8, 4), (16, 8), (32, 8), (32, 16), (32, 32), (64, 16), (64, 32), (128, 16), (128, 32))


def model_cycles(summary: dict) -> int:
    total = 0
    for entry in summary["layers"]:
        total += entry["cycles_model"] + (POOL_OVERHEAD if entry["type"] == 1 else MAC_OVERHEAD)
    return total


def measure(name: str, index: int, tag: str, config: dict, max_sim: int) -> dict:
    directory = ROOT / "build" / "sweep" / f"{name}_{tag}"
    summary = accel_compile.compile_image(name, index, directory, **config)
    predicted = model_cycles(summary)
    row = {
        "tag": tag, **config, "multipliers": config["lanes"] * config["par"],
        "predicted_cycles": predicted,
        "feature_buffer_bytes": summary["params"]["FM_DEPTH"],
        "weight_rows": summary["params"]["W_ROWS"],
        "weight_row_bits": config["lanes"] * config["par"] * 8,
    }
    if predicted <= max_sim:
        result = sim.run(directory)
        if not result["passed"]:
            raise RuntimeError(f"{tag}: RTL output did not match the reference\n{result['log'][-2000:]}")
        row.update(simulated=True, cycles=result["cycles"], bit_exact=result["passed"])
        if result["cycles"] != predicted:
            raise SystemExit(f"{tag}: cycle model {predicted} != simulated {result['cycles']}")
    else:
        row.update(simulated=False, cycles=predicted, bit_exact=None)
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=sorted(nets.SPECS), required=True)
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--max-sim", type=int, default=3_000_000)
    args = parser.parse_args()
    spec = nets.SPECS[args.model]
    macs = nets.count_macs(spec)

    ablation = []
    for tag, label, config in ABLATION:
        row = measure(args.model, args.index, tag, config, args.max_sim)
        row["label"] = label
        ablation.append(row)
    sweep = []
    for lanes, par in SWEEP:
        config = dict(lanes=lanes, par=par, pool_lanes=9, fuse=True, flatten=True)
        sweep.append(measure(args.model, args.index, f"L{lanes}P{par}", config, args.max_sim))
    for row in ablation + sweep:
        row["utilisation"] = macs / (row["cycles"] * row["multipliers"])
        row["speedup_vs_scalar"] = ablation[0]["cycles"] / row["cycles"]

    out = ROOT / "results"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"sweep_{args.model}.json").write_text(
        json.dumps({"model": args.model, "macs": macs, "ablation": ablation, "sweep": sweep}, indent=2) + "\n")

    print(f"{args.model}: {macs:,} MACs per image\n")
    print(f"{'':4}{'configuration':52}{'mults':>6}{'cycles':>11}{'speedup':>9}{'util':>7}{'fmap B':>8}  check")
    for row in ablation:
        check = "bit-exact" if row["bit_exact"] else ("model" if not row["simulated"] else "FAIL")
        print(f"{row['tag']:4}{row['label']:52}{row['multipliers']:6d}{row['cycles']:11,d}"
              f"{row['speedup_vs_scalar']:8.1f}x{100 * row['utilisation']:6.1f}%{row['feature_buffer_bytes']:8d}  {check}")
    print()
    for row in sweep:
        check = "bit-exact" if row["bit_exact"] else ("model" if not row["simulated"] else "FAIL")
        print(f"    L={row['lanes']:<4d}P={row['par']:<3d}{'':40}{row['multipliers']:6d}{row['cycles']:11,d}"
              f"{row['speedup_vs_scalar']:8.1f}x{100 * row['utilisation']:6.1f}%{row['feature_buffer_bytes']:8d}  {check}")


if __name__ == "__main__":
    main()
