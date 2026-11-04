#!/usr/bin/env python3
"""Prepare native Vivado projects for the five selected optimization demos."""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np

import compile as accel_compile
import sim
import transformer_sim
from pack_transformer import pack
from ref_int import IntegerTransformer

ROOT = Path(__file__).resolve().parents[1]
WAVE_OUTPUT = ROOT / "test waveform outputs"
DEMOS = ("rms_scalar", "rms_wide", "pool_unfused", "pool_fused", "prompt",
         "flatten_off", "flatten_on", "argmax", "mlp_full", "alexnet_full")
PROJECT_NAMES = {
    "mlp_full": "mlp_optimized",
    "alexnet_full": "alexnet_optimized",
    "rms_scalar": "transformer_rmsnorm_scalar",
    "rms_wide": "transformer_rmsnorm_8wide",
    "pool_unfused": "lenet_pooling_unfused",
    "pool_fused": "lenet_pooling_fused",
    "prompt": "transformer_prompt_generation",
    "flatten_off": "alexnet_reduction_unflattened",
    "flatten_on": "alexnet_reduction_flattened",
    "argmax": "streaming_vector_argmax",
}


def project_name(name: str, case: int) -> str:
    return f"{PROJECT_NAMES[name]}_case{case}"


PROMPTS = (
    ("Once upon a time", [1, 403, 407, 261, 378], 8),
    ("A little dog", [1, 410, 447, 376, 400, 428], 9),
    ("The sun was shining", [1, 291, 262, 379, 286, 262, 415, 271, 299], 12),
)


def tcl_word(value) -> str:
    text = str(value)
    for old, new in (("\\", "\\\\"), ('"', '\\"'), ("$", "\\$"),
                     ("[", "\\["), ("]", "\\]"), ("\n", "\\n"), ("\r", "\\r")):
        text = text.replace(old, new)
    return '"' + text + '"'


def tcl_list(values) -> str:
    return "[list " + " ".join(tcl_word(value) for value in values) + "]"


def observed(top: str, demo_name: str = "") -> list[tuple[str, str]]:
    # Exact names relative to the testbench scope: /*/clk also matches child clocks.
    groups = [("unsigned", "clk rst_n start")]
    if top == "tb_cnn_accel":
        groups += [("unsigned", "busy done cycle_count layer_index layer_done class_valid class_index")]
        if demo_name.startswith("flatten_"):
            groups += [("unsigned", "dut.mac.cfg_groups dut.mac.g dut.mac.issuing dut.mac.out_valid"),
                       ("hex", "dut.mac.c_mask dut.mac.out_data")]
        elif demo_name == "mlp_full":
            groups += [("unsigned", "dut.mac.out_valid"), ("hex", "dut.mac.out_data")]
        else:
            groups += [("unsigned", "dut.fuse dut.pool_start dut.pool_busy dut.pool_we dut.mac.out_valid"),
                       ("hex", "dut.fuse_we dut.fuse_addr dut.fuse_wdata dut.mac.out_data")]
            if demo_name == "alexnet_full":
                groups += [("unsigned", "dut.mac.cfg_groups dut.mac.g dut.mac.issuing"),
                           ("hex", "dut.mac.c_mask")]
    elif top == "tb_transformer_top":
        groups += [("unsigned", "done cycle_count logit_valid logit_index next_token "
                    "dut.rms_start dut.rms_busy dut.rms_out_valid dut.rms_out_index "
                    "dut.mv_out_valid dut.arg_feed dut.arg_result_valid dut.arg_result_index"),
                   ("hex", "logit_vec dut.rms_out_vec dut.mv_out_vec"), ("dec", "logit_data")]
    elif top == "tb_transformer_generate":
        groups += [("unsigned", "busy done error total_cycles prompt_we prompt_addr prompt_data "
                    "prompt_len max_new_tokens skip_prompt_logits logit_valid gen_valid gen_index "
                    "gen_token gen_count out_rd_addr out_rd_data dut.core_start dut.core_done "
                    "dut.core_token_id dut.core_skip_head"), ("dec", "logit_data")]
    else:
        groups += [("unsigned", "run in_valid in_index in_last result_valid result_index best_i"),
                   ("dec", "result_value best_v"), ("hex", "in_data")]
    return [(name.replace(".", "/"), radix) for radix, names in groups for name in names.split()]


def waveform_script(top: str, name: str, case: int, output: Path) -> str:
    project_id = project_name(name, case)
    packed_lanes = {"logit_vec": 4, "dut/rms_out_vec": 8, "dut/mv_out_vec": 4,
                    "dut/mac/out_data": 32, "dut/fuse_wdata": 128, "in_data": 4}
    lines = ["# Exact testbench scope; packed arithmetic outputs use signed INT8 lanes.",
             f"source {tcl_word(ROOT / 'scripts/vivado_wave_helpers.tcl')}",
             f"file mkdir {tcl_word(WAVE_OUTPUT)}", f"create_wave_config {project_id}"]
    for path, radix in observed(top, name):
        lines += [f"set objects [get_objects -quiet {tcl_word(path)}]",
                  f'if {{[llength $objects] != 1}} {{error "Expected one demo signal: {path}"}}',
                  "log_wave $objects"]
        if path in packed_lanes:
            lines += [f"add_int8_wave [lindex $objects 0] {tcl_word(path)} {packed_lanes[path]}"]
        else:
            lines += [f"add_wave -radix {radix} $objects"]
    lines += ["run all", f"save_wave_config {tcl_word(WAVE_OUTPUT / f'{project_id}.wcfg')}"]
    return "\n".join(lines) + "\n"


def prepare(name: str, case: int) -> Path:
    output = ROOT / "build/demo_gui" / f"{name}_{case}"
    output.mkdir(parents=True, exist_ok=True)
    defines = []
    expected_cycles = None
    if name.startswith(("pool_", "flatten_")) or name in ("mlp_full", "alexnet_full"):
        model = "mlp" if name == "mlp_full" else "lenet5" if name.startswith("pool_") else "alexnet"
        summary = accel_compile.compile_image(model, case, output, lanes=32, par=32,
                    pool_lanes=9, fuse=name in ("pool_fused", "mlp_full", "alexnet_full"), flatten=name != "flatten_off")
        top, design_top = "tb_cnn_accel", "cnn_accel"
        rtl, bench = sim.RTL, sim.BENCH
        params = summary["params"]
        design_params = {k: v for k, v in params.items() if k != "TIMEOUT_CYCLES"}
        design_params["MEM_DIR"] = f'"{output}/"'
        defines = ["FLAT_MEM"]
        expected_cycles = sum(x["cycles_model"] + (5 if x["type"] == 1 else 9)
                              for x in summary["layers"])
        marker = "PASS cnn_accel"
    elif name == "argmax":
        top, design_top = "tb_argmax_vec", "argmax_unit"
        rtl, bench = ["rtl/argmax_unit.sv"], "tb/tb_argmax_vec.sv"
        params = {"WIDTH": 4, "RUNS": 400, "SEED": (0x2468ACE1, 0x13579BDF, 0x10203040)[case]}
        design_params = {"WIDTH": 4, "INDEX_WIDTH": 16}
        marker = "PASS argmax_vec: WIDTH=4 runs=400"
    else:
        model = ROOT / "build/gpt/stories260k/model.json"
        if not model.is_file():
            raise SystemExit("Missing calibrated TinyStories export; see DEMO_GUIDE.md")
        meta = json.loads(model.read_text())
        text, ids, forwards = PROMPTS[case]
        pack(model, output, ids, forwards, cache_bits=8, context_len=16, rows=4)
        onchip = name == "prompt"
        params = transformer_sim.build_params(meta, output, ids, forwards, 16, 8,
                    True, not onchip, not onchip, 1 if name == "rms_scalar" else 8, 4, 1)
        if onchip:
            params = {k: v for k, v in params.items() if k in transformer_sim.ONCHIP_PARAMS}
        top, sources, marker, _ = transformer_sim._target(onchip)
        rtl, bench = sources[:-1], sources[-1]
        design_top = "transformer_generate_top" if onchip else "transformer_top"
        design_params = {k: params[k] for k in (
            "DIM", "HIDDEN", "N_LAYERS", "N_HEADS", "N_KV_HEADS", "VOCAB", "SEQ",
            "LANES", "CACHE_BITS", "NORM_SCALE", "SCORE_DIV", "SILU_SHIFT", "RMS_OPC", "ROWS", "BATCH")}
        design_params.update({
            "W_PREFIX": f'"{output}/w.lane"', "MULT_FILE": f'"{output}/multiplier.mem"',
            "SHIFT_FILE": f'"{output}/shift.mem"', "EMBED_FILE": f'"{output}/embedding.mem"',
            "ROPE_COS_FILE": f'"{output}/rope_cos.mem"', "ROPE_SIN_FILE": f'"{output}/rope_sin.mem"',
            "SILU_FILE": f'"{output}/silu.mem"', "EXP_FILE": f'"{output}/exp.mem"',
        })
        if onchip:
            design_params["PROMPT_DEPTH"] = 16
    project_id = project_name(name, case)
    config = {"project_name": project_id, "demo": name, "case": case, "top": top, "design_top": design_top,
              "params": params, "design_params": design_params, "rtl": rtl, "bench": bench, "defines": defines, "expected_cycles": expected_cycles, "marker": marker}
    (output / "demo_config.json").write_text(json.dumps(config, indent=2) + "\n")
    (output / "waves.tcl").write_text(waveform_script(top, name, case, output))
    settings = {
        "demo_name": tcl_word(project_id), "demo_root": tcl_word(ROOT), "demo_out": tcl_word(output),
        "demo_top": tcl_word(top), "demo_design_top": tcl_word(design_top),
        "demo_rtl": tcl_list(ROOT / p for p in rtl), "demo_bench": tcl_word(ROOT / bench),
        "demo_generics": tcl_list(f"{k}={v}" for k, v in params.items()),
        "demo_design_generics": tcl_list(f"{k}={v}" for k, v in design_params.items()),
        "demo_defines": tcl_list(defines), "demo_marker": tcl_word(marker),
    }
    configuration = output / "config.tcl"
    configuration.write_text("\n".join(f"set {k} {v}" for k, v in settings.items()) + "\n")
    project = output / "create_project.tcl"
    project.write_text(f"source {tcl_word(configuration)}\n"
                       + f"source {tcl_word(ROOT / 'scripts/create_vivado_demo_project.tcl')}\n")
    print(f"Prepared {name} case {case}: {project}", flush=True)
    return project


def verify(output: Path, show_values: bool = False, unified: bool = False) -> dict:
    config = json.loads((output / "demo_config.json").read_text())
    project_id = config["project_name"]
    simulation_dir = output / "project" / f"{project_id}.sim/sim_1/behav/xsim"
    project_file = output / f"project/{project_id}.xpr"
    if unified:
        project_folder = ROOT / "build/vivado_demos"
        project_file = project_folder / "optimization_demos.xpr"
        simulation_dir = project_folder / "optimization_demos.sim" / project_id / "behav/xsim"
    # Read the latest GUI run as well as runs launched by the batch helper.
    shutil.copyfile(simulation_dir / "simulate.log", output / "simulation.log")
    if config["top"] == "tb_cnn_accel":
        for name in ("hw_logits.txt", "hw_penultimate.txt"):
            shutil.copyfile(simulation_dir / name, output / name)
    log = (output / "simulation.log").read_text()
    if not re.search(r"^" + re.escape(config["marker"]), log, re.MULTILINE):
        raise RuntimeError(f"Missing PASS marker: {output}")
    if re.search(r"\b(?:FAIL|FATAL|ERROR)\b", log):
        raise RuntimeError(f"Simulation error: {output}")
    result = {"demo": config["demo"], "case": config["case"], "passed": True}
    if config["top"] == "tb_cnn_accel":
        parsed = sim.parse(log)
        reference = json.loads((output / "reference.json").read_text())
        assert parsed["passed"] and parsed["class"] == reference["prediction"]
        assert len(parsed["layers"]) == len(reference["layers"])
        for actual, expected in zip(parsed["layers"], reference["layers"]):
            assert actual["count"] == expected["out_size"]
        assert parsed["cycles"] == config["expected_cycles"]
        for filename, key in (("hw_logits.txt", "logits"), ("hw_penultimate.txt", "penultimate")):
            np.testing.assert_array_equal(np.loadtxt(output / filename, dtype=np.int64), reference[key])
        import datasets
        import qnet
        spec, weights = qnet.load(reference["model"])
        _, _, images, _ = datasets.load(spec["dataset"])
        pixels = datasets.quantise_input(spec["dataset"], images[config["case"]:config["case"] + 1])
        logits, layers = qnet.int_forward(weights, spec, pixels, collect=True)
        expected_logits = np.asarray(logits[0], dtype=np.int64).reshape(-1)
        expected_penultimate = np.asarray(layers[-2][0], dtype=np.int64).reshape(-1)
        np.testing.assert_array_equal(np.loadtxt(output / "hw_logits.txt", dtype=np.int64), expected_logits)
        np.testing.assert_array_equal(np.loadtxt(output / "hw_penultimate.txt", dtype=np.int64), expected_penultimate)
        if show_values:
            print("Fresh PyTorch INT8 logits:", expected_logits.tolist())
            print("Vivado RTL logits:      ", np.loadtxt(output / "hw_logits.txt", dtype=np.int64).tolist())
            print("PASS fresh PyTorch: logits and penultimate output exactly match Vivado")
        result.update(cycles=parsed["cycles"], prediction=parsed["class"],
                      buffer_bytes_per_bank=reference["params"]["FM_DEPTH"])
    elif config["top"] == "tb_transformer_top":
        match = re.search(r"PASS transformer_top forwards=(\d+) total_cycles=(\d+)", log)
        _, ids, forwards = PROMPTS[config["case"]]
        assert int(match[1]) == forwards
        actual = {}
        for line in (output / "hw_layers.txt").read_text().splitlines():
            key, values = line.split(":")
            actual[key] = np.fromstring(values, dtype=np.int64, sep=" ")
        golden = IntegerTransformer(ROOT / "build/gpt/stories260k/model.json")
        expected_keys = set()
        tokens = []
        for step in range(forwards):
            token = ids[step] if step < len(ids) else tokens[-1]
            logits = golden.forward_token(token)
            tokens.append(int(np.argmax(logits)))
            values = {f"step {step} logits": logits}
            values.update({f"step {step} layer {layer}": golden.layer_outputs[layer] for layer in (3, 4)})
            for key, expected in values.items():
                np.testing.assert_array_equal(actual[key], expected, err_msg=key)
            expected_keys.update(values)
        assert set(actual) == expected_keys
        np.testing.assert_array_equal(np.loadtxt(output / "hw_tokens.txt", dtype=np.int64)[:, 1], tokens)
        if show_values:
            print("Fresh integer-reference predicted tokens:", tokens)
            final = actual[f"step {forwards - 1} logits"]
            for start in range(0, len(final), 16):
                print(f"logits {start:03d}: reference {logits[start:start+16].tolist()}")
                print(f"            Vivado    {final[start:start+16].tolist()}")
            print("PASS fresh NumPy INT8 reference: all logits and final two residual layers exactly match Vivado")
        result.update(cycles=int(match[2]), logits_checked=forwards * 512,
                      residual_values_checked=forwards * 128)
    elif config["top"] == "tb_transformer_generate":
        _, ids, forwards = PROMPTS[config["case"]]
        golden = IntegerTransformer(ROOT / "build/gpt/stories260k/model.json")
        tokens = []
        for step in range(forwards):
            token = ids[step] if step < len(ids) else tokens[-1]
            tokens.append(int(np.argmax(golden.forward_token(token))))
        image_tokens = [int(line, 16) for line in (output / "outputs.mem").read_text().splitlines() if line.strip()]
        np.testing.assert_array_equal(image_tokens, tokens)
        generated = tokens[len(ids) - 1:]
        assert f"PASS transformer_generate runs=15 forwards={forwards} tokens={len(generated)}" in log
        if show_values:
            print("Fresh NumPy INT8 reference generated IDs:", generated)
            print("Compare these with gen_token at gen_valid in the first request; the bench checks this sequence and skip-on/off equivalence.")
        result.update(generated_ids=generated, checked_requests=15)
    assert project_file.stat().st_size > 0, project_file
    for filename in (f"{project_id}.wdb", f"{project_id}.wcfg"):
        assert (WAVE_OUTPUT / filename).stat().st_size > 0, filename
    (output / "verified.json").write_text(json.dumps(result, indent=2) + "\n")
    print("VERIFIED " + json.dumps(result), flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", choices=DEMOS, nargs="+", required=True)
    parser.add_argument("--cases", type=int, choices=(0, 1, 2), nargs="+", default=[0])
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--run", action="store_true", help="create projects and run native Vivado behavioral simulation")
    actions.add_argument("--check-only", action="store_true", help="read the latest GUI outputs and check fresh Python references; do not rerun HDL")
    parser.add_argument("--unified", action="store_true", help="with --check-only, read the single-project simulation sets")
    args = parser.parse_args()
    if args.unified and not args.check_only:
        parser.error("--unified requires --check-only; create the project using scripts/create_vivado_demo_suite.tcl")
    if args.check_only:
        for name in args.demo:
            for case in args.cases:
                verify(ROOT / "build/demo_gui" / f"{name}_{case}", show_values=True, unified=args.unified)
        return
    projects = [prepare(name, case) for name in args.demo for case in args.cases]
    if args.run:
        if shutil.which("vivado") is None:
            raise SystemExit("Source /home/meesa/Vivado/2026.1/Vivado/settings64.sh first")
        log = projects[0].parent / "vivado_batch.log"
        command = ["vivado", "-mode", "batch", "-nojournal", "-nolog", "-source",
                   str(ROOT / "scripts/run_vivado_demo_batch.tcl"), "-tclargs", *map(str, projects)]
        print(f"Running native Vivado projects; progress log: {log}", flush=True)
        with log.open("w") as stream:
            process = subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
        if process.returncode:
            print(log.read_text()[-8000:])
            raise SystemExit(f"Vivado failed ({process.returncode}); see {log}")
        for project in projects:
            verify(project.parent)
    else:
        print("In a fresh Vivado GUI Tcl Console: source <create_project.tcl>, then Run Behavioral Simulation.")


if __name__ == "__main__":
    main()
