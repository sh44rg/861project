#!/usr/bin/env python3
"""Choose demo 1-5 and compare fresh PyTorch results with saved Vivado outputs.

Examples: .venv/bin/python demo_pytorch.py 1
          .venv/bin/python demo_pytorch.py 3 --case 0 --full
          .venv/bin/python demo_pytorch.py 5 --refresh-hdl
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "python"))
try:
    import torch
except ImportError:
    raise SystemExit(f"PyTorch is missing in this Python environment. Run:\n"
                     f"  {ROOT / '.venv/bin/python'} {Path(__file__).resolve()} [1-5]")
from demo_torch_reference import TorchIntegerTransformer, read_mem

DEMOS = {
    1: ("rms_wide", "Transformer: eight-output RMSNorm"),
    2: ("pool_fused", "LeNet: fused pooling"),
    3: ("prompt", "Transformer: prompt buffer and automatic generation"),
    4: ("flatten_on", "AlexNet: flattened reduction"),
    5: ("argmax", "Transformer: streaming vector argmax"),
}
PROMPTS = ("Once upon a time", "A little dog", "The sun was shining")
WORK = ROOT / "build/pytorch_demo"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def config(demo, case):
    memory = ROOT / f"build/demo_gui/{DEMOS[demo][0]}_{case}"
    return memory, json.loads((memory / "demo_config.json").read_text())


def capture(memory, cfg):
    """Freeze real simulator dumps alongside fingerprints of the saved waveform."""
    name = cfg["project_name"]
    simdir = ROOT / "build/vivado_demos/optimization_demos.sim" / name / "behav/xsim"
    logfile = simdir / "simulate.log"
    log = logfile.read_text()
    require(re.search(r"^" + re.escape(cfg["marker"]), log, re.M), f"No HDL PASS in {logfile}")
    require(not re.search(r"\b(?:FAIL|FATAL|ERROR)\b", log), f"HDL failure in {logfile}")
    if cfg["demo"] in ("pool_fused", "flatten_on"):
        paths = [simdir / "hw_logits.txt", simdir / "hw_penultimate.txt"]
    elif cfg["demo"] == "rms_wide":
        paths = [memory / "hw_layers.txt", memory / "hw_tokens.txt"]
    elif cfg["demo"] == "prompt":
        paths = [memory / "hw_generate_trace.txt"]
    else:
        paths = [simdir / "hw_argmax.txt"]
    waveform = ROOT / "test waveform outputs" / f"{name}.wdb"
    require(waveform.is_file() and waveform.stat().st_size > 0, f"Missing waveform: {waveform}")
    inputs = [waveform, memory / "demo_config.json", *sorted(memory.glob("*.mem")),
              *(ROOT / path for path in cfg["rtl"]), ROOT / cfg["bench"]]
    if cfg["demo"] in ("pool_fused", "flatten_on"):
        inputs += [memory / "reference.json"]
        model = "lenet5" if cfg["demo"] == "pool_fused" else "alexnet"
        inputs += [ROOT / "models" / model / "quantized.npz"]
    dumps = {}
    for path in paths:
        require(path.is_file(), f"Missing actual HDL dump: {path}. Use --refresh-hdl.")
        dumps[path.name] = {"source": str(path.relative_to(ROOT)), "text": path.read_text(),
                            "sha256": sha(path)}
    evidence = {"schema": 1, "project": name, "config": cfg, "log": log, "dumps": dumps,
                "files": {str(path.relative_to(ROOT)): sha(path) for path in inputs}}
    target = WORK / "evidence" / f"{name}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(evidence, indent=2) + "\n")


def load_evidence(memory, cfg):
    path = WORK / "evidence" / f'{cfg["project_name"]}.json'
    require(path.is_file(), f"No captured HDL evidence: {path}. Use --refresh-hdl, or "
            "--capture-hdl after completing this simulation in the Vivado GUI.")
    data = json.loads(path.read_text())
    require(data["schema"] == 1 and data["config"] == cfg, "HDL capture/configuration mismatch")
    for filename, digest in data["files"].items():
        current = ROOT / filename
        require(current.is_file() and sha(current) == digest,
                f"Saved HDL evidence is stale: {filename}. Use --refresh-hdl, or "
                "--capture-hdl after a successful GUI rerun.")
    for dump in data["dumps"].values():
        require(hashlib.sha256(dump["text"].encode()).hexdigest() == dump["sha256"],
                "Captured HDL dump is damaged; recapture it from the simulator")
    return data


class Report:
    def __init__(self, name, full=False, trial=None):
        self.folder = WORK / "results" / name
        self.folder.mkdir(parents=True, exist_ok=True)
        self.log = (self.folder / "comparison.log").open("w")
        self.file = (self.folder / "comparison.csv").open("w", newline="")
        self.writer = csv.writer(self.file)
        self.writer.writerow(["item", "index", "pytorch", "hdl", "match"])
        self.checks = self.values = 0
        self.full = full
        self.trial = trial
        self.summary = {"simulation_set": name, "passed": False}
        (self.folder / "summary.json").write_text(json.dumps(self.summary) + "\n")

    def say(self, message):
        print(message, flush=True)
        self.log.write(str(message) + "\n")

    def check(self, label, expected, actual, show=False):
        expected = torch.as_tensor(expected, dtype=torch.int64).reshape(-1)
        actual = torch.as_tensor(actual, dtype=torch.int64).reshape(-1)
        require(expected.numel() == actual.numel(),
                f"{label}: PyTorch has {expected.numel()} values; HDL has {actual.numel()}")
        equal = expected == actual
        self.writer.writerows((label, i, int(a), int(b), bool(ok))
                              for i, (a, b, ok) in enumerate(zip(expected, actual, equal)))
        bad = torch.nonzero(~equal).flatten().tolist()
        require(not bad, f"{label}: {len(bad)} mismatches; first indices {bad[:8]}. "
                f"See {self.folder / 'comparison.csv'}")
        self.checks += 1
        self.values += expected.numel()
        if show:
            n = expected.numel() if self.full else min(16, expected.numel())
            self.say(f"  {label}: {expected.numel()}/{expected.numel()} values match exactly")
            for start in range(0, n, 16):
                stop = min(start + 16, n)
                self.say(f"    PyTorch [{start}:{stop}]: {expected[start:stop].tolist()}")
                self.say(f"    HDL     [{start}:{stop}]: {actual[start:stop].tolist()}")
            if n < expected.numel():
                self.say("    Showing the first 16; all values are in comparison.csv. Use --full to print them here.")

    def close(self, passed):
        self.summary.update(passed=passed, comparisons=self.checks, values_checked=self.values)
        (self.folder / "summary.json").write_text(json.dumps(self.summary, indent=2) + "\n")
        self.file.close()
        self.log.close()


def ints(text):
    return [int(word) for word in text.split()]


def read_vectors(text):
    result = {}
    for line in text.splitlines():
        key, values = line.split(":", 1)
        require(key not in result, f"Duplicate HDL vector {key}")
        result[key] = ints(values)
    return result


def cnn(memory, cfg, data, report):
    import compile as compiler
    import qnet
    ref = json.loads((memory / "reference.json").read_text())
    spec, weights = qnet.load(ref["model"])
    p = cfg["params"]
    # Confirm the independently loaded model uses exactly the weights packed for HDL.
    design = compiler.build(spec, weights, p["L"], p["P"], ref["fuse"], ref["flatten"],
                            p["POOL_LANES"], p.get("FM_REPLICAS", 0))
    for filename, key, digits in (("w.mem", "weights", 2), ("tap.mem", "taps", 8),
                                  ("bias.mem", "bias", 8), ("mult.mem", "mult", 8),
                                  ("shift.mem", "shift", 2)):
        packed = compiler._hex_bytes(design[key]) if key == "weights" else compiler._hex_rows(design[key], digits)
        require(packed.split() == (memory / filename).read_text().split(),
                f"PyTorch model parameters differ from HDL {filename}")
    image = read_mem(memory / "image.mem").reshape(1, *spec["input"])
    logits, layers = qnet.int_forward(weights, spec, image.numpy(), collect=True)
    report.say(f"  Input: {ref['dataset']} test image {ref['index']}; label {ref['label']}")
    report.check("penultimate layer", layers[-2].reshape(-1),
                 ints(data["dumps"]["hw_penultimate.txt"]["text"]), True)
    report.check("final logits", logits.reshape(-1), ints(data["dumps"]["hw_logits.txt"]["text"]), True)
    match = re.search(r"PASS cnn_accel class=(\d+) label=(-?\d+) cycles=(\d+)", data["log"])
    require(match is not None, "Missing CNN classification from HDL log")
    pred = int(torch.as_tensor(logits.astype('int64')).reshape(-1).argmax())
    report.check("predicted class", [pred], [int(match[1])], True)
    report.say(f"  HDL cycles: {match[3]}; class name: {ref['classes'][pred]}")


def rms(memory, cfg, data, report):
    p = cfg["params"]
    model = TorchIntegerTransformer(memory, p)
    prompt = read_mem(memory / "prompt.mem", 16, False).tolist()
    trace = read_vectors(data["dumps"]["hw_layers.txt"]["text"])
    tokens = [ints(line) for line in data["dumps"]["hw_tokens.txt"]["text"].splitlines()]
    require(len(tokens) == p["N_FORWARD"] and all(len(row) == 3 for row in tokens), "Incomplete HDL token trace")
    report.say(f"  Prompt: {PROMPTS[cfg['case']]} | token IDs {prompt}")
    predicted, expected_keys = [], set()
    for step in range(p["N_FORWARD"]):
        token = prompt[step] if step < len(prompt) else predicted[-1]
        logits = model.forward_token(token)
        predicted.append(int(logits.argmax()))
        report.check(f"step {step} input/token", [token, predicted[-1]], tokens[step][:2])
        values = {f"step {step} layer {i}": model.layer_outputs[i] for i in range(p["N_LAYERS"] - 2, p["N_LAYERS"])}
        values[f"step {step} logits"] = logits
        for key, value in values.items():
            report.check(key, value, trace[key], step == p["N_FORWARD"] - 1)
        expected_keys.update(values)
    require(set(trace) == expected_keys, "Unexpected/missing vectors in HDL transformer dump")
    report.say(f"  All {p['N_FORWARD']} forwards checked, including 512 logits and the final two residual layers per forward.")
    report.check("generated token IDs", predicted[len(prompt)-1:],
                 [row[1] for row in tokens[len(prompt)-1:]], True)


def pairs(words):
    require(len(words) % 2 == 0, "Malformed HDL metadata")
    return {key: int(value) for key, value in zip(words[::2], words[1::2])}


def parse_generation(text):
    requests = {}
    for line in text.splitlines():
        header, colon, values = line.partition(":")
        w = header.split()
        if w[0] == "request":
            rid = int(w[1])
            require(rid not in requests, "Duplicate generation request")
            requests[rid] = {"meta": pairs(w[2:]), "steps": {}, "generated": [], "readback": []}
        else:
            request = requests[int(w[1])]
            if w[0] == "prompt":
                request["prompt"] = ints(values)
            elif w[0] == "finished":
                request["finished"] = pairs(w[2:])
            elif w[0] == "run" and w[2] in ("generated", "readback"):
                request[w[2]].append([int(w[3]), int(w[5])])
            elif w[0] == "run" and w[2] == "step":
                step = request["steps"].setdefault(int(w[3]), {})
                if colon:
                    key = " ".join(w[4:])
                    require(key not in step, "Duplicate generation vector")
                    step[key] = ints(values)
                else:
                    require("info" not in step, "Duplicate generation step")
                    step["info"] = pairs(w[4:])
            else:
                raise ValueError(f"Unrecognized HDL generation record: {line}")
    return requests


def generation(memory, cfg, data, report):
    p = cfg["params"]
    require(p["BATCH"] == 1, "This demo comparison expects BATCH=1")
    model = TorchIntegerTransformer(memory, p)
    requests = parse_generation(data["dumps"]["hw_generate_trace.txt"]["text"])
    require(set(requests) == set(range(15)), "Expected all 15 generation requests in the HDL trace")
    report.say(f"  Prompt: {PROMPTS[cfg['case']]}; checking all 15 requests, including skip on/off and EOS.")
    for rid, request in requests.items():
        meta, prompt = request["meta"], request["prompt"]
        plen, nnew = meta["prompt_len"], meta["max_new"]
        invalid = plen == 0 or nnew == 0 or plen > p["SEQ"] or plen + nnew - 1 > p["SEQ"]
        model.reset()
        generated, expected_steps = [], set()
        if not invalid:
            require(len(prompt) == plen, "Incomplete prompt captured from HDL controller")
            for step in range(plen + nnew - 1):
                token = prompt[step] if step < plen else generated[-1]
                if not 0 <= token < p["VOCAB"]:
                    invalid = True
                    break
                skip = bool(meta["skip"] and step < plen - 1)
                logits = model.forward_token(token, skip_head=skip)
                actual = request["steps"][step]
                info = actual["info"]
                prefix = f"request {rid} step {step}"
                report.check(prefix + " control", [token, int(skip), int(not skip)],
                             [info["input"], info["skip"], info["token_valid"]])
                for layer in range(p["N_LAYERS"] - 2, p["N_LAYERS"]):
                    report.check(prefix + f" layer {layer}", model.layer_outputs[layer], actual[f"layer {layer}"],
                                 rid == 0 and step == plen + nnew - 2)
                if skip:
                    require("logits" not in actual, "Skipped head unexpectedly emitted logits")
                else:
                    report.check(prefix + " logits", logits, actual["logits"], rid == 0 and step == plen + nnew - 2)
                    prediction = int(logits.argmax())
                    report.check(prefix + " next token", [prediction], [info["next_token"]])
                    if step >= plen - 1:
                        generated.append(prediction)
                expected_steps.add(step)
                if generated and (len(generated) == nnew or (meta["eos_enable"] and generated[-1] == meta["eos_token"])):
                    break
        require(set(request["steps"]) == expected_steps, f"Request {rid}: missing/extra core passes")
        expected_stream = list(enumerate(generated))
        report.check(f"request {rid} output stream (index/token)", expected_stream, request["generated"], rid < 2)
        if rid < 2:
            report.check(f"request {rid} generated token IDs", generated,
                         [pair[1] for pair in request["generated"]], True)
        report.check(f"request {rid} output buffer (index/token)", expected_stream, request["readback"])
        final = request["finished"]
        report.check(f"request {rid} completion", [int(invalid), len(generated), len(expected_steps)],
                     [final["error"], final["tokens"], final["core_starts"]])
        report.say(f"  Request {rid}: PASS; {len(expected_steps)} core passes, tokens {generated}, error={int(invalid)}")


def argmax_inputs(seed, width, runs, max_groups):
    rnd = seed
    def rand(limit):
        nonlocal rnd
        rnd = (rnd * 1103515245 + 12345) & 0xffffffff
        return ((rnd >> 8) & 0x7fffff) % limit
    for run in range(runs):
        groups, narrow = 1 + rand(max_groups), rand(3)
        values = [(rand(256) - 128 if narrow == 0 else rand(4) - 2 if narrow == 1
                   else -128 if run % 2 else 127) for _ in range(groups * width)]
        if run % 7 == 3:
            values[rand(groups * width)] = 127
        for _ in range(groups):
            if rand(3) == 0:
                rand(3)  # Match the testbench's random idle-gap decisions.
        yield values


def argmax(memory, cfg, data, report):
    p = cfg["params"]
    require(report.trial is None or 0 <= report.trial < p["RUNS"],
            f"Choose --trial from 0 to {p['RUNS'] - 1}")
    lines = data["dumps"]["hw_argmax.txt"]["text"].splitlines()
    require(len(lines) == p["RUNS"], "Incomplete argmax HDL trace")
    report.say(f"  Seed: 0x{p['SEED']:08x}; {p['RUNS']} trials; {p['WIDTH']} input lanes")
    report.say("  result_index/result_value: recorded HDL outputs.")
    report.say("  best_i/best_v: fresh PyTorch reference, corresponding to the waveform's expected index/value.")
    report.say(f"  {'run':>4}  {'result_index':>12}  {'best_i':>6}  {'result_value':>12}  {'best_v':>6}  {'match':>5}")
    stimuli = argmax_inputs(p["SEED"], p["WIDTH"], p["RUNS"], p.get("MAX_GROUPS", 16))
    selected = None
    table_path = report.folder / "argmax_results.csv"
    with table_path.open("w", newline="") as stream:
        table = csv.writer(stream)
        table.writerow(["run", "result_index", "best_i", "result_value", "best_v", "match"])
        for run, (line, inputs) in enumerate(zip(lines, stimuli)):
            header, values = line.split(":", 1)
            m = re.fullmatch(r"run (\d+) result (\d+) (-?\d+) inputs", header)
            require(m is not None and int(m[1]) == run, "Malformed/reordered argmax HDL result")
            report.check(f"trial {run} input", inputs, ints(values))
            value, index = torch.tensor(inputs, dtype=torch.int64).max(dim=0)
            best_i, best_v = int(index), int(value)
            result_index, result_value = int(m[2]), int(m[3])
            matched = result_index == best_i and result_value == best_v
            status = "PASS" if matched else "FAIL"
            report.say(f"  {run:4d}  {result_index:12d}  {best_i:6d}  {result_value:12d}  {best_v:6d}  {status:>5}")
            table.writerow([run, result_index, best_i, result_value, best_v, matched])
            report.check(f"trial {run} [index, value]", [best_i, best_v], [result_index, result_value])
            if report.trial == run:
                selected = (inputs, best_i, best_v)
    if selected is not None:
        inputs, index, value = selected
        report.say(f"\n  Selected trial {report.trial}: matches waveform run={report.trial}")
        report.say("  Inputs below were regenerated from the seed and checked against the HDL stimulus dump.")
        report.say("  in_index  " + "  ".join(f"lane {lane:>2}" for lane in range(p["WIDTH"])))
        for start in range(0, len(inputs), p["WIDTH"]):
            group = inputs[start:start + p["WIDTH"]]
            winner = f"  <-- maximum in lane {index - start}" if start <= index < start + p["WIDTH"] else ""
            report.say(f"  {start:8d}  " + "  ".join(f"{v:7d}" for v in group) + winner)
        report.say(f"  Winning index = {index // p['WIDTH'] * p['WIDTH']} + lane {index % p['WIDTH']} = {index}; value = {value}")
    report.say(f"  All {p['RUNS']} maxima and indices match, including ties and signed values.")
    report.say(f"  All run results saved to: {table_path}")


def refresh(selections):
    settings = Path("/home/meesa/Vivado/2026.1/Vivado/settings64.sh")
    names = [config(demo, case)[1]["project_name"] for demo, case in selections]
    command = ["vivado", "-mode", "batch", "-nojournal", "-nolog", "-source",
               str(ROOT / "scripts/run_vivado_demo_suite.tcl"), "-tclargs", *names]
    WORK.mkdir(parents=True, exist_ok=True)
    log = WORK / "refresh_hdl.log"
    print(f"Refreshing {len(names)} Vivado simulations and saved waveforms. Progress: {log}", flush=True)
    with log.open("w") as stream:
        result = subprocess.run(["bash", "-c", f"source {shlex.quote(str(settings))} && {shlex.join(command)}"],
                                cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
    require(result.returncode == 0, f"Vivado failed; see {log}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("demo", nargs="?", type=int, choices=range(1, 6))
    parser.add_argument("--case", choices=("0", "1", "2", "all"), default="all")
    parser.add_argument("--all", action="store_true", help="check all five demos")
    parser.add_argument("--full", action="store_true", help="print full displayed vectors instead of their first 16 values")
    parser.add_argument("--trial", type=int, help="demo 5: additionally display this run's input groups; all run results are always printed")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--refresh-hdl", action="store_true", help="rerun selected Vivado simulations, update waveforms, capture actual outputs")
    group.add_argument("--capture-hdl", action="store_true", help="capture outputs after completing the selected simulations in the combined Vivado GUI project")
    args = parser.parse_args()
    if args.all and args.demo is not None:
        parser.error("Use a demo number or --all")
    if args.demo is None and not args.all:
        for number, (_, title) in DEMOS.items():
            print(f"{number}. {title}")
        try:
            args.demo = int(input("Choose demo [1-5]: ").strip())
        except (ValueError, EOFError):
            parser.error("Enter a number from 1 to 5")
        if args.demo not in DEMOS:
            parser.error("Enter a number from 1 to 5")
    if args.trial is not None and (args.all or args.demo != 5):
        parser.error("--trial is available for demo 5 only")
    torch.set_num_threads(1)
    cases = range(3) if args.case == "all" else [int(args.case)]
    selections = [(demo, case) for demo in (DEMOS if args.all else [args.demo]) for case in cases]
    if args.refresh_hdl:
        refresh(selections)
    functions = {1: rms, 2: cnn, 3: generation, 4: cnn, 5: argmax}
    for demo, case in selections:
        memory, cfg = config(demo, case)
        report = Report(cfg["project_name"], args.full, args.trial)
        passed = False
        try:
            report.say(f"\nDemo {demo}: {DEMOS[demo][1]} | case {case}")
            report.say(f"  Waveform: test waveform outputs/{cfg['project_name']}.wdb")
            report.say(f"  PyTorch {torch.__version__}; exact quantized arithmetic comparison")
            if args.refresh_hdl or args.capture_hdl:
                capture(memory, cfg)
            evidence = load_evidence(memory, cfg)
            functions[demo](memory, cfg, evidence, report)
            passed = True
            report.say(f"PASS: {report.values} values checked. Complete paired outputs: {report.folder / 'comparison.csv'}")
        except Exception as exc:
            report.say(f"FAIL: {exc}")
            raise
        finally:
            report.close(passed)
    print(f"\nPASS: all {len(selections)} selected waveform cases match fresh PyTorch results.")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, OSError) as exc:
        print(f"Comparison stopped: {exc}", file=sys.stderr)
        sys.exit(1)
