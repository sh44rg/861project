#!/usr/bin/env python3
"""Estimate Transformer lane/cache trade-offs anchored to an RTL cycle run."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True, help="export model.json")
    parser.add_argument("--measured-cycles", type=int, required=True,
                        help="one-token RTL cycle count for --reference-lanes")
    parser.add_argument("--reference-lanes", type=int, default=4)
    parser.add_argument("--lanes", default="1,2,4")
    parser.add_argument("--cache-bits", default="4,8")
    parser.add_argument("--measured-lane-cycles", default="",
                        help="optional comma-separated lane:cycles pairs from RTL, e.g. 1:266178,2:136514,4:71682")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    meta = json.loads(args.model.read_text())
    cfg = meta["config"]
    weights = np.load(args.model.parent / meta["weights"])
    macs = sum(int(np.asarray(value).size) for key, value in weights.items()
               if key.endswith(".weight"))
    reference_macs = macs // args.reference_lanes
    fixed_cycles = args.measured_cycles - reference_macs
    if fixed_cycles < 0:
        parser.error("measured cycles are below the matvec MAC-cycle lower bound")

    lane_values = [int(value) for value in args.lanes.split(",") if value]
    cache_values = [int(value) for value in args.cache_bits.split(",") if value]
    measured_cycles = {}
    for item in args.measured_lane_cycles.split(","):
        if item:
            lane, cycles = item.split(":", maxsplit=1)
            measured_cycles[int(lane)] = int(cycles)
    if any(lane not in (1, 2, 4) for lane in lane_values):
        parser.error("supported lane values are 1, 2, and 4")
    if any(bits not in (4, 8) for bits in cache_values):
        parser.error("supported cache widths are 4 and 8")

    head_dim = int(cfg["dim"]) // int(cfg["n_heads"])
    rows = []
    for lanes in lane_values:
        if macs % lanes:
            parser.error(f"{lanes} lanes do not divide the total matvec work")
        cycles = fixed_cycles + macs // lanes
        for bits in cache_values:
            cache_bytes = (int(cfg["n_layers"]) * int(cfg["n_heads"])
                           * int(cfg["seq_len"]) * head_dim * 2 * bits // 8)
            rows.append({
                "lanes": lanes,
                "cache_bits": bits,
                "cycles_per_token": measured_cycles.get(lanes, cycles),
                "cycle_basis": "RTL measurement" if lanes in measured_cycles else "estimate anchored to reference RTL run",
                "estimated_cache_bytes": cache_bytes,
            })

    report = {
        "model": str(args.model),
        "matvec_macs_per_token": macs,
        "reference_lanes": args.reference_lanes,
        "measured_reference_cycles": args.measured_cycles,
        "fixed_non_matvec_cycles": fixed_cycles,
        "cycle_method": "direct RTL cycle count where supplied; otherwise measured lane-independent overhead plus exact matrix MAC work divided by lane count",
        "rows": rows,
        "limits": "cycle measurements exercise one token at position zero only; cache bytes are declared full-context bit capacity and assume per-query-head cache copies",
    }
    encoded = json.dumps(report, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded)
    print(encoded, end="")


if __name__ == "__main__":
    main()

