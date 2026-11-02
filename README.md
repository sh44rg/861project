# INT8 CNN accelerator for the Alveo U250

One generic, parameterised INT8 accelerator (`rtl/cnn_accel.sv`) runs three
trained networks, each bit-exact against PyTorch in behavioural simulation:

| Model | Dataset | Notes |
|---|---|---|
| MLP 784-128-64-10 | MNIST | matrix-vector workload |
| LeNet-5 | MNIST | classic CNN, 5x5 kernels |
| AlexNet (5 conv + 3 FC, overlapping pools) | CIFAR-10 | 89 M MACs, 1.3 M weights |

INT8 accuracy on the full test sets: 98.28%, 99.23% and 89.85%. On AlexNet the
default 32x32 array takes 88,206 cycles per image, 1,014x fewer than a scalar
baseline, at 98.8% MAC utilisation.

A Llama-style integer transformer (`rtl/transformer_top.sv`) runs the real
TinyStories-260K model (5 layers, dim 64, 512-token vocabulary), bit-exact against
an integer PyTorch/NumPy reference over multi-token generation, with calibrated
INT8 scales (90% top-1 agreement with FP32, perplexity 3.66 vs 3.45 on held-out
stories) and 5,099 cycles/token at 64 lanes (1,985 with 4 output rows per matvec cycle, `ROWS` = 4,
G11). `rtl/transformer_generate_top.sv` adds an on-chip
token loop (prompt buffer, `max_new_tokens`, optional EOS stop): the host starts a
request once instead of once per token, at a cost of 5 cycles per token + 2, and can skip the
classifier on prompt passes (`skip_prompt_logits`, 540 cycles per skipped pass at 64 lanes) and carry the
prompt through the core in batches (`BATCH`, G12: a 40-token prompt request takes 33% fewer cycles, for far more
multipliers). See
[docs/EFFICIENCY_GAINS.md](docs/EFFICIENCY_GAINS.md) (G9).

* Measured results (accuracy, bit-exact counts, ablation, sweep, resources): [docs/RESULTS.md](docs/RESULTS.md)
* Decisions vs optimisations, and limitations: [docs/DESIGN.md](docs/DESIGN.md)
* First-pass pruning, mixed-precision, HWC and sparse-execution screens: [docs/EFFICIENCY_EXPERIMENTS.md](docs/EFFICIENCY_EXPERIMENTS.md)
* Consolidated efficiency, validation, optimization, paper, and work-log reports: [reports/README.md](reports/README.md)
* Demo runbook (Icarus, Verilator and Vivado): [docs/VIVADO_DEMO.md](docs/VIVADO_DEMO.md)
* Report draft and presentation plan with Q&A: [docs/REPORT_DRAFT.md](docs/REPORT_DRAFT.md),
  [docs/PRESENTATION.md](docs/PRESENTATION.md)

## Tiny GPT quick start

```sh
make gpt-data      # TinyStories-260K checkpoint, tokenizer, validation text (internet once)
make gpt-export    # calibrate scales on TinyStories, export INT8 banks, quality vs FP32
make gpt-demo PROMPT="Once upon a time" NEW_TOKENS=24   # PyTorch FP32 vs INT8 golden vs RTL
make gpt-test      # 24 forward passes, every INT8 logit of every step checked
make gpt-test-onchip # same request with the token loop on chip: one start, tokens read back
make gpt-test-rows   # 4 output rows per matvec cycle (weight banks packed for it), both loops
make gpt-test-batch  # 4 rows + the 5-token prompt as one batch (prompt batching), every logit checked
make gpt-synth     # per-module Yosys resource estimates
```

## Architecture

```
            descriptor ROM (per layer: shape, kernel, stride, pad, pool, ROM bases)
                               |
 image --> fm0 <-> fm1 ---> mac_engine (L lanes x P output channels, 5-stage pipeline)
           ping-pong   L reads  |  tap table: lane address offsets (no dividers)
           buffers              |  weight ROM: P x L INT8 per row
                                v
                        requant (32x32) + ReLU --> pool_fuse (max-pool on write) --> fm
                                                   pool_engine (unfused pools, ablation)
```

FC layers run as 1x1 convolutions on the same engine. `python/compile.py`
turns a quantised network into the descriptor ROM, tap table, weight rows,
coefficients and per-layer expected outputs.

## Quick start

Requirements: Python 3.10+, `pip install -r requirements.txt` (numpy, torch,
matplotlib), Icarus Verilog 12+, GNU Make. Optional: Verilator 5 (used
automatically when installed; an AlexNet image simulates in under a second
instead of about 3.5 minutes in Icarus), Vivado (xsim demo and synthesis),
Yosys (per-module synthesis estimates).

```sh
make setup
make data          # MNIST and CIFAR-10 into data/
make test          # unit tests, every model, 40 random layer shapes, transformer
make demo MODEL=alexnet INDEX=1234
```

`make test` writes small runs (8 images, 40 layers) over `results/regress_*.json`; `make regress regress-random`
regenerates the 200-image evidence.

The trained models are checked in under `models/`; `make train` retrains them.

The compiler validates layer shapes, integer coefficient ranges, accumulator
bounds, and hardware address limits before exporting a design. It chooses the
ROM address width from the compiled memory sizes. Simulation succeeds only
when the process exits successfully and every expected layer and class matches.
`make test-py` includes tests for these checks, interrupted downloads, custom
output paths, and a weight ROM that crosses the 20-bit address boundary.

## Demo

```sh
python3 python/demo.py --model alexnet --index 1234   # or lenet5 / mlp, --random
python3 python/demo.py --model alexnet --index 1234 --xsim   # Vivado simulator
```

The script prints the PyTorch float output, the PyTorch INT8 penultimate
layer and logits, simulates the RTL (which checks every layer against
PyTorch), and compares the last two layers side by side.

## Print and compare PyTorch, RTL, and transformer memory values

`python/compare_outputs.py` runs the three CNN demos and the transformer
reference/testbench flow, prints their outputs, and checks every generated
transformer ROM word against the exported INT8 tensors and integer reference:

```sh
source .venv/bin/activate
python python/compare_outputs.py
```

To run both model families in Vivado xsim, source Vivado first:

```sh
source /home/meesa/Vivado/2026.1/Vivado/settings64.sh
python python/compare_outputs.py --cnn-simulator xsim --transformer-simulator xsim
```

The transformer comparison uses the calibrated export at
`build/gpt/stories260k/model.json`; prepare it with `make gpt-data gpt-export`
if it is missing. To run only the transformer, use `--only transformer`;
`--prompt`, `--new-tokens`, and `--rows` select its test case. Outputs and
readback-checked `.mem` files are kept under `build/output_check/`. The
transformer hardware is INT8, so its exact-match target is the INT8 reference;
the run also prints FP32 PyTorch results for context.

When using `xsim`, the runner also saves focused waveform databases beside
each run, for example `build/output_check/cnn_alexnet/tb_cnn_accel_sim.wdb`
and `build/output_check/transformer/tb_transformer_top_sim.wdb`. Open a `.wdb`
in Vivado with **File → Open Waveform Database** to inspect layer boundaries,
logit streams, state, and cycle signals.

## Reproducing the results

```sh
make regress          # 200 random test images per model, every layer checked
make regress-random   # 200 random layer shapes across 6 array configurations
make sweep            # ablation and L x P sweep (LeNet-5, AlexNet)
make synth            # per-module Yosys synthesis for UltraScale+
make results          # all of the above, then docs/RESULTS.md and docs/figures/
make vivado-synth     # Vivado out-of-context synthesis (lab machine)
make vivado-post-synth # Full-core synthesis, behavioral/post-synth simulation, SAIF power
make vivado-power      # Refresh SAIF and power estimate after synthesis
```

The full-core flow expects compiled memories in `build/run/`. It targets the
U250 part with virtual I/O timing budgets; see [docs/U250_IMPLEMENTATION.md](docs/U250_IMPLEMENTATION.md)
for the host-stream boundary, board-shell limits, and report interpretation.

## Layout

* `rtl/` accelerator (`cnn_accel`, `mac_engine`, `pool_fuse`, `pool_engine`,
  `requant_relu`) and the transformer extension (`transformer_top`; `generate_ctrl`
  and `transformer_generate_top` add the on-chip token loop)
* `tb/` self-checking benches (`tb_cnn_accel` checks every layer)
* `python/` training (`train.py`, `nets.py`), quantisation and the PyTorch
  golden model (`qnet.py`), compiler (`compile.py`), simulation and demo
  (`sim.py`, `demo.py`), verification and measurement (`regress.py`,
  `sweep.py`, `synth.py`, `report.py`), transformer flow
* `models/` trained float (`model.pt`) and INT8 (`quantized.npz`) models with metrics
* `results/` raw measurement data behind docs/RESULTS.md (regressions, sweeps, synthesis)
* `mem_examples/` (in the submission zip only) compiled memory-initialisation files for
  test image 0 of each model; copy one into `build/run/` to simulate `tb_cnn_accel`
  without Python, e.g. `mkdir -p build/run && cp mem_examples/alexnet/* build/run/`
* `scripts/` Vivado project and synthesis scripts, `package.sh` for the submission zip
* `tests/` Python unit tests
