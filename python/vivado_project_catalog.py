#!/usr/bin/env python3
"""Prepare one optimized Vivado project for each complete model."""
from __future__ import annotations

import json
from pathlib import Path

import vivado_demo as demo

ROOT = demo.ROOT
BASE = ROOT / "build/vivado_projects"


def generics(params):
    return demo.tcl_list(f"{key}={value}" for key, value in params.items())


def model_test(variant, case=0):
    folder = ROOT / "build/demo_gui" / f"{variant}_{case}"
    cfg = json.loads((folder / "demo_config.json").read_text())
    return dict(name=cfg["project_name"], top=cfg["top"], bench=cfg["bench"],
                params=cfg["params"], defines=cfg["defines"], memory=str(folder),
                wave_source=str(folder / "waves.tcl"), variant=variant, case=case)


def main():
    BASE.mkdir(parents=True, exist_ok=True)
    for variant in ("rms_wide", "pool_fused", "prompt", "flatten_on", "argmax", "mlp_full", "alexnet_full"):
        for case in range(3):
            demo.prepare(variant, case)

    def design(variant):
        return json.loads((ROOT / f"build/demo_gui/{variant}_0/demo_config.json").read_text())["design_params"]

    projects = []

    def add(name, top, params, tests, coverage):
        projects.append(dict(name=name, top=top, params=params, tests=tests, coverage=coverage))

    add("transformer_full", "transformer_generate_top", design("prompt"),
        [model_test(v, c) for v in ("prompt", "rms_wide") for c in range(3)], "Full core and automatic generation")
    for name, variant in (("mlp_full", "mlp_full"), ("lenet_full", "pool_fused"), ("alexnet_full", "alexnet_full")):
        add(name, "cnn_accel", design(variant), [model_test(variant, c) for c in range(3)],
            "Full INT8 model; flattened reductions and fused pooling where applicable")

    commands = [f"set catalog_root {demo.tcl_word(ROOT)}",
                f"source {demo.tcl_word(ROOT / 'scripts/vivado_catalog_project.tcl')}"]
    for project in projects:
        folder = BASE / project["name"]
        folder.mkdir(exist_ok=True)
        tests_tcl = []
        for test in project["tests"]:
            wavefile = folder / f'{test["name"]}_waves.tcl'
            wave_output = demo.WAVE_OUTPUT / project["name"]
            wave_output.mkdir(parents=True, exist_ok=True)
            wcfg = wave_output / f'{test["name"]}.wcfg'
            lines = Path(test["wave_source"]).read_text().splitlines()
            lines = [f"save_wave_config {demo.tcl_word(wcfg)}" if line.startswith("save_wave_config ") else line for line in lines]
            wavefile.write_text("\n".join(lines) + "\n")
            test["wavefile"] = str(wavefile)
            tests_tcl.append("[list " + " ".join((demo.tcl_word(test["name"]),
                demo.tcl_word(ROOT / test["bench"]), demo.tcl_word(test["top"]), generics(test["params"]),
                demo.tcl_list(test["defines"]), demo.tcl_word(test["memory"]), demo.tcl_word(wavefile))) + "]")
        commands.append("catalog_project " + " ".join((demo.tcl_word(project["name"]),
            demo.tcl_word(project["top"]), generics(project["params"]), "[list " + " ".join(tests_tcl) + "]")))
    (BASE / "create_projects.tcl").write_text("\n".join(commands) + "\n")
    (BASE / "catalog.json").write_text(json.dumps(projects, indent=2) + "\n")
    print(f"Prepared {len(projects)} projects in {BASE}")


if __name__ == "__main__":
    main()
