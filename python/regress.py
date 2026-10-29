#!/usr/bin/env python3
"""Batch verification: many random test images, or many random layer shapes.

    python3 python/regress.py --model alexnet --count 200
    python3 python/regress.py --random-layers 200

Every run checks every hardware layer against the PyTorch integer model.
Results are written to results/.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import compile as accel_compile  # noqa: E402
import datasets  # noqa: E402
import nets  # noqa: E402
import sim  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RANDOM_CONFIGS = (
    {"lanes": 32, "par": 32, "fuse": True, "flatten": True, "pool_lanes": 9},
    {"lanes": 64, "par": 16, "fuse": True, "flatten": True, "pool_lanes": 9},
    {"lanes": 7, "par": 3, "fuse": True, "flatten": True, "pool_lanes": 9},
    {"lanes": 1, "par": 1, "fuse": False, "flatten": True, "pool_lanes": 1},
    {"lanes": 16, "par": 5, "fuse": False, "flatten": False, "pool_lanes": 4},
    {"lanes": 32, "par": 8, "fuse": True, "flatten": False, "pool_lanes": 9},
)


def _image_job(job):
    model, index, worker, lanes, par, simulator = job
    # one directory per worker process: jobs are not pinned to workers
    directory = ROOT / "build" / "regress" / f"{model}_{os.getpid()}"
    summary = accel_compile.compile_image(model, index, directory, lanes, par)
    result = sim.run(directory, simulator)
    layers_ok = all(item["match"] == item["count"] for item in result["layers"])
    return {"index": index, "label": summary["label"], "reference": summary["prediction"],
            "hardware": result["class"], "cycles": result["cycles"],
            "bit_exact": bool(result["passed"] and layers_ok and len(result["layers"]) == len(summary["layers"]))}


def _random_job(job):
    seed, worker, simulator = job
    config = RANDOM_CONFIGS[seed % len(RANDOM_CONFIGS)]
    directory = ROOT / "build" / "regress" / f"random_{os.getpid()}_{seed % len(RANDOM_CONFIGS)}"
    summary = accel_compile.compile_random(seed, directory, **config)
    result = sim.run(directory, simulator)
    layer = summary["spec"]["layers"][0]
    return {"seed": seed, "config": config, "input": summary["spec"]["input"],
            "k": layer["k"], "stride": layer["stride"], "pad": layer["pad"], "out": layer["out"],
            "pool": layer["pool"], "bit_exact": bool(result["passed"])}


def _run(function, jobs, workers):
    results = []
    start = time.time()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for count, item in enumerate(pool.map(function, jobs), 1):
            results.append(item)
            if not item["bit_exact"]:
                print(f"  MISMATCH: {item}")
            if count % 10 == 0 or count == len(jobs):
                exact = sum(r["bit_exact"] for r in results)
                print(f"  {count}/{len(jobs)} done, {exact} bit-exact, {time.time() - start:.0f}s", flush=True)
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=sorted(nets.SPECS))
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--random-layers", type=int, metavar="N")
    parser.add_argument("--lanes", type=int, default=32)
    parser.add_argument("--par", type=int, default=32)
    parser.add_argument("--sim", choices=("auto", "icarus", "verilator"), default="auto")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    args = parser.parse_args()
    if args.workers < 1 or args.count < 1:
        parser.error("--workers and --count must be positive")
    if args.random_layers is not None and args.random_layers < 1:
        parser.error("--random-layers must be positive")
    out = ROOT / "results"
    out.mkdir(parents=True, exist_ok=True)

    if args.random_layers is not None:
        jobs = [(seed, seed % args.workers, args.sim) for seed in range(1, args.random_layers + 1)]
        # Elaborate each (worker, config) simulator once before going parallel.
        results = _run(_random_job, jobs, args.workers)
        exact = sum(r["bit_exact"] for r in results)
        print(f"random layers: {exact}/{len(results)} bit-exact across {len(RANDOM_CONFIGS)} hardware configurations")
        (out / "regress_random_layers.json").write_text(json.dumps(results, indent=2) + "\n")
        sys.exit(0 if exact == len(results) else 1)

    if not args.model:
        parser.error("pass --model or --random-layers")
    spec = nets.SPECS[args.model]
    _, _, test_x, _ = datasets.load(spec["dataset"])
    if args.count > len(test_x):
        parser.error(f"--count cannot exceed the {len(test_x)} test images")
    indices = np.random.default_rng(args.seed).choice(len(test_x), size=args.count, replace=False)
    jobs = [(args.model, int(index), n % args.workers, args.lanes, args.par, args.sim)
            for n, index in enumerate(indices)]
    print(f"{args.model}: {args.count} random test images, {args.workers} parallel simulations")
    results = _run(_image_job, jobs, args.workers)
    exact = sum(r["bit_exact"] for r in results)
    agree = sum(r["hardware"] == r["reference"] for r in results)
    correct = sum(r["hardware"] == r["label"] for r in results)
    summary = {
        "model": args.model, "images": len(results), "bit_exact": exact,
        "class_agreement": agree, "hardware_correct": correct,
        "hardware_accuracy": correct / len(results),
        "cycles": sorted({r["cycles"] for r in results}), "lanes": args.lanes, "par": args.par,
        "simulator": args.sim,
        "results": results,
    }
    suffix = "" if args.sim == "auto" else f"_{args.sim}"
    (out / f"regress_{args.model}{suffix}.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"{args.model}: {exact}/{len(results)} images bit-exact on every layer; hardware class equals "
          f"PyTorch INT8 on {agree}/{len(results)}; hardware accuracy {correct}/{len(results)} "
          f"= {100 * correct / len(results):.1f}%")
    sys.exit(0 if exact == len(results) else 1)


if __name__ == "__main__":
    main()
