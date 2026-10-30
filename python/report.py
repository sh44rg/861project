#!/usr/bin/env python3
"""Collect measured results into docs/RESULTS.md and docs/figures/*.png.

Inputs (all produced by `make results`): models/*/metrics.json,
results/regress_*.json, sweep_*.json, synth_yosys.json.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import compile as accel_compile  # noqa: E402
import nets  # noqa: E402
import qnet  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = ROOT / "docs" / "figures"
MODELS = ("mlp", "lenet5", "alexnet")
TITLES = {"mlp": "MLP 784-128-64-10", "lenet5": "LeNet-5", "alexnet": "AlexNet (CIFAR-10 adaptation)"}
CLOCK_MHZ = 200  # assumed until the Vivado timing report exists
# One SLR of the Alveo U250 dynamic region (user-supplied board table).
SLR = {"LUT": 332_000, "FF": 680_000, "BRAM36": 500, "URAM": 320, "DSP": 2877}
DEVICE = {"LUT": 1_341_000, "FF": 2_749_000, "BRAM36": 2000, "URAM": 1280, "DSP": 11508}
MAC_OVERHEAD, POOL_OVERHEAD = 9, 5


def _load(name: str):
    path = RESULTS / name
    return json.loads(path.read_text()) if path.exists() else None


def _pct(value, total):
    return f"{100 * value / total:.1f}%"


def memory_plan(lanes: int, par: int, model: str = "alexnet") -> dict:
    """Map the compiled ROMs of one model onto U250 URAM/BRAM primitives."""

    spec, layers = qnet.load(model)
    design = accel_compile.build(spec, layers, lanes, par)
    weight_bits = par * lanes * 8
    weight_rows = len(design["weights"])
    tap_bits = lanes * 32
    tap_rows = len(design["taps"])
    coef_rows = len(design["bias"])
    fm = max([entry["out_size"] for entry in design["layers"]]
             + [entry["in_c"] * entry["in_h"] * entry["in_w"] for entry in design["layers"]])
    return {
        "weight_uram": math.ceil(weight_bits / 72) * math.ceil(weight_rows / 4096),
        "weight_bytes": int(sum(layer["weight"].size for layer in layers)),
        "weight_rows": weight_rows, "weight_bits": weight_bits,
        "tap_bram36": math.ceil(tap_bits / 72) * math.ceil(tap_rows / 512),
        "coef_bram36": math.ceil(par * 72 / 72) * math.ceil(coef_rows / 512),
        "feature_bytes": fm,
        "feature_bram36_per_copy": math.ceil(fm * 9 / 36864),
    }


def figures(sweeps: dict):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return []
    FIGURES.mkdir(parents=True, exist_ok=True)
    made = []
    colours = {"mlp": "#6a994e", "lenet5": "#2a6f97", "alexnet": "#c8553d"}

    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    for offset, (model, data) in enumerate(sweeps.items()):
        rows = data["ablation"]
        xs = [i + (offset - 0.5) * 0.38 for i in range(len(rows))]
        ax.bar(xs, [r["cycles"] for r in rows], width=0.36, color=colours.get(model, "#555"), label=TITLES[model])
        for x, r in zip(xs, rows):
            ax.text(x, r["cycles"] * 1.15, f"{r['speedup_vs_scalar']:.0f}x", ha="center", fontsize=7)
    ax.set_yscale("log")
    ax.set_xticks(range(len(rows)))
    ax.set_xticklabels([r["tag"] for r in rows])
    ax.set_ylabel("cycles per image (log)")
    ax.set_title("Ablation: each step adds one optimisation (same RTL)")
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    path = FIGURES / "ablation.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    made.append(path)

    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    for model, data in sweeps.items():
        colour = colours.get(model, "#555")
        by_size = {}
        for r in data["sweep"]:
            by_size.setdefault(r["multipliers"], []).append(r)
        sizes = sorted(by_size)
        best = [min(by_size[s], key=lambda r: r["cycles"]) for s in sizes]
        ax.plot(sizes, [r["cycles"] for r in best], "o-", color=colour, label=TITLES[model])
        for size in sizes:
            ranked = sorted(by_size[size], key=lambda r: r["cycles"])
            for rank, r in enumerate(ranked):
                if rank:
                    ax.plot([size], [r["cycles"]], "o", mfc="none", color=colour)
                ax.annotate(f"{r['lanes']}x{r['par']}", (size, r["cycles"]), fontsize=6, color=colour,
                            textcoords="offset points", xytext=(4, -9 if rank == 0 else 4))
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("multipliers (L lanes x P channels)")
    ax.set_ylabel("cycles per image")
    ax.set_title("MAC-array sweep of the final design")
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    path = FIGURES / "sweep.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    made.append(path)
    return made


def layer_profile(model: str, lanes: int = 32, par: int = 32) -> list[dict]:
    spec, layers = qnet.load(model)
    design = accel_compile.build(spec, layers, lanes, par)
    geometry = nets.geometry(spec)
    rows = []
    for entry in design["layers"]:
        cycles = entry["cycles_model"] + (POOL_OVERHEAD if entry["type"] == 1 else MAC_OVERHEAD)
        macs = geometry[entry["spec_index"]]["macs"] if entry["type"] == 0 else 0
        rows.append({"name": entry["name"], "cycles": cycles, "macs": macs,
                     "utilisation": macs / (cycles * lanes * par) if macs else 0.0})
    return rows


def main():
    lines = ["# Measured results", "",
             "Generated by `python3 python/report.py` from `make results`. Cycle counts come from behavioural "
             "simulation of `rtl/cnn_accel.sv` (Verilator for batch runs, cross-checked in Icarus Verilog, "
             "see below); resource numbers are Yosys estimates for UltraScale+ (`synth_xilinx -family xcup`) "
             "until `scripts/vivado_synth.tcl` is run in Vivado.", ""]

    lines += ["## Models and accuracy (full test sets)", "",
              "| Model | Dataset | MACs/image | INT8 weights | Float acc. | INT8 acc. | INT8 = float argmax |",
              "|---|---|---:|---:|---:|---:|---:|"]
    for model in MODELS:
        path = qnet.model_dir(model) / "metrics.json"
        if not path.exists():
            continue
        m = json.loads(path.read_text())
        lines.append(f"| {TITLES[model]} | {m['dataset'].upper()} ({m['test_images']:,}) | {m['macs']:,} | "
                     f"{m['weights']:,} | {100 * m['float_accuracy']:.2f}% | {100 * m['int8_accuracy']:.2f}% | "
                     f"{100 * m['int8_float_agreement']:.2f}% |")
    lines += ["", "Activation-scale percentile chosen on a 5,000-image validation split held out of training:", ""]
    for model in MODELS:
        path = qnet.model_dir(model) / "metrics.json"
        if path.exists():
            m = json.loads(path.read_text())
            study = ", ".join(f"{p}: {100 * a:.2f}%" for p, a in m["percentile_study_validation"].items())
            lines.append(f"- {TITLES[model]}: {study} (chosen {m['percentile']})")

    lines += ["", "## Bit-exact verification", "",
              "Every run compares **every layer's** INT8 output buffer with the PyTorch integer model.", "",
              "| Workload | Runs | Bit-exact (all layers) | HW class = PyTorch INT8 | HW accuracy on sample |",
              "|---|---:|---:|---:|---:|"]
    for model in MODELS:
        r = _load(f"regress_{model}.json")
        if r:
            lines.append(f"| {TITLES[model]}, random test images | {r['images']} | {r['bit_exact']}/{r['images']} | "
                         f"{r['class_agreement']}/{r['images']} | {100 * r['hardware_accuracy']:.1f}% |")
    for model in MODELS:
        r = _load(f"regress_{model}_icarus.json")
        if r:
            lines.append(f"| {TITLES[model]}, Icarus Verilog cross-check | {r['images']} | "
                         f"{r['bit_exact']}/{r['images']} | {r['class_agreement']}/{r['images']} | "
                         f"{100 * r['hardware_accuracy']:.1f}% |")
    rand = _load("regress_random_layers.json")
    if rand:
        exact = sum(r["bit_exact"] for r in rand)
        configs = len({json.dumps(r["config"], sort_keys=True) for r in rand})
        lines.append(f"| Random layer shapes (k 1-11, stride 1-3, pad 0-2, 4 pool types, {configs} array configs) | "
                     f"{len(rand)} | {exact}/{len(rand)} | - | - |")

    sweeps = {m: _load(f"sweep_{m}.json") for m in ("mlp", "lenet5", "alexnet")}
    sweeps = {k: v for k, v in sweeps.items() if v}
    for model, data in sweeps.items():
        lines += ["", f"## Ablation: {TITLES[model]} ({data['macs']:,} MACs)", "",
                  "Same RTL; each row adds one optimisation. Bit-exact rows were simulated; "
                  "'model' rows use the exact cycle model, which matched every simulated row.", "",
                  "| | Configuration | Multipliers | Cycles | Speed-up | MAC utilisation | Feature buffer | Check |",
                  "|---|---|---:|---:|---:|---:|---:|---|"]
        for r in data["ablation"]:
            check = "bit-exact" if r["bit_exact"] else ("cycle model" if not r["simulated"] else "FAIL")
            lines.append(f"| {r['tag']} | {r['label']} | {r['multipliers']} | {r['cycles']:,} | "
                         f"{r['speedup_vs_scalar']:.1f}x | {100 * r['utilisation']:.1f}% | "
                         f"{r['feature_buffer_bytes']:,} B | {check} |")
        lines += ["", f"Array sweep of the final design ({TITLES[model]}):", "",
                  "| L x P | Multipliers | Cycles | Speed-up vs scalar | Utilisation | "
                  f"Latency @ {CLOCK_MHZ} MHz | Images/s @ {CLOCK_MHZ} MHz |",
                  "|---|---:|---:|---:|---:|---:|---:|"]
        for r in data["sweep"]:
            latency = r["cycles"] / CLOCK_MHZ
            lines.append(f"| {r['lanes']} x {r['par']} | {r['multipliers']} | {r['cycles']:,} | "
                         f"{r['speedup_vs_scalar']:.0f}x | {100 * r['utilisation']:.1f}% | {latency:.1f} us | "
                         f"{1e6 / latency:,.0f} |")

    if (qnet.model_dir("alexnet") / "quantized.npz").exists():
        lines += ["", "## Per-layer profile: AlexNet at the default L=32, P=32", "",
                  "| Layer | Cycles | Share | MACs | Utilisation |", "|---|---:|---:|---:|---:|"]
        profile = layer_profile("alexnet")
        total = sum(r["cycles"] for r in profile)
        for r in profile:
            lines.append(f"| {r['name']} | {r['cycles']:,} | {100 * r['cycles'] / total:.1f}% | "
                         f"{r['macs']:,} | {100 * r['utilisation']:.1f}% |")

    synth = _load("synth_yosys.json")
    if synth:
        version = synth[0].get("tool_version")
        synth_title = f"## Per-module synthesis (Yosys {version}, UltraScale+ cells)" if version else \
            "## Per-module synthesis (Yosys, UltraScale+ cells)"
        lines += ["", synth_title, "",
                  "| Module | Parameters | LUT | FF | DSP48E2 | CARRY |", "|---|---|---:|---:|---:|---:|"]
        for s in synth:
            params = ", ".join(f"{k}={v}" for k, v in s["params"].items()) or "-"
            lines.append(f"| {s['top']} | {params} | {s['LUT']:,} | {s['FF']:,} | {s['DSP48E2']:,} | {s['CARRY']:,} |")
        macs = {(s["params"]["L"], s["params"]["P"]): s for s in synth if s["top"] == "mac_engine"}
        fuse = {s["params"]["P"]: s for s in synth if s["top"] == "pool_fuse"}
        if (qnet.model_dir("alexnet") / "quantized.npz").exists() and macs:
            lines += ["", "## Full-design estimate on the Alveo U250 (AlexNet memory images)", "",
                      "Logic = mac_engine + pool_fuse (Yosys). ROMs are mapped by width and depth: weights to "
                      "URAM (72 b x 4096), tap table and coefficients to BRAM36 (72 b x 512). Percentages are "
                      "of one SLR (332K LUT, 500 BRAM36, 320 URAM, 2,877 DSP).", "",
                      "| L x P | LUT | FF | DSP | URAM (weights) | BRAM36 (taps + coef) | Feature buffers | BRAM36 if replicated per read lane |",
                      "|---|---:|---:|---:|---:|---:|---:|---:|"]
            for (lanes, par), s in sorted(macs.items(), key=lambda kv: kv[0][0] * kv[0][1]):
                if par not in fuse:
                    continue
                plan = memory_plan(lanes, par)
                f = fuse[par]
                lut, ff, dsp = s["LUT"] + f["LUT"], s["FF"] + f["FF"], s["DSP48E2"] + f["DSP48E2"]
                bram = plan["tap_bram36"] + plan["coef_bram36"]
                lines.append(f"| {lanes} x {par} | {lut:,} ({_pct(lut, SLR['LUT'])}) | {ff:,} | "
                             f"{dsp:,} ({_pct(dsp, SLR['DSP'])}) | {plan['weight_uram']} ({_pct(plan['weight_uram'], SLR['URAM'])}) | "
                             f"{bram} ({_pct(bram, SLR['BRAM36'])}) | 2 x {plan['feature_bytes']:,} B | "
                             f"{2 * lanes * plan['feature_bram36_per_copy']} "
                             f"({_pct(2 * lanes * plan['feature_bram36_per_copy'], SLR['BRAM36'])}) |")
            lines += ["", "The feature buffers are modelled behaviourally as multi-ported RAM (L reads plus the "
                      "fused-pool read-modify-writes per cycle). The last column is the cost of the simplest "
                      "physical mapping, one BRAM copy per read lane per buffer: it grows with L, which is why "
                      "the default array is 32 x 32 rather than 64 x 16 (same multipliers, half the copies). "
                      "A channel-last wide-word buffer would remove the replication; see docs/DESIGN.md, "
                      "'Limitations'."]

    made = figures(sweeps) if sweeps else []
    if made:
        lines += ["", "## Figures", ""] + [f"![{p.stem}](figures/{p.name})" for p in made]
    (ROOT / "docs" / "RESULTS.md").write_text("\n".join(lines) + "\n")
    print(f"wrote docs/RESULTS.md and {len(made)} figures")


if __name__ == "__main__":
    main()
