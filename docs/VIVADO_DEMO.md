# Demo runbook

The course demo (slide 14): the instructor picks random inputs from our datasets,
we show the PyTorch final-layer output, then a behavioural simulation of the
hardware must produce the same values. We keep the last two layers on screen,
and Vivado's elaboration shows the HDL is clean.

## Before the demo (once, on the lab machine)

```sh
python3 -m pip install -r requirements.txt   # numpy, torch, matplotlib
make data                                     # MNIST + CIFAR-10 into data/ (needs internet once)
make test                                     # Python tests, unit benches, 3 models, 40 random layers
```

`make test` overwrites `results/regress_*.json` with these small runs; restore them with
`git checkout -- results/regress_*.json` or `make regress regress-random`.

Copy `data/` onto a USB stick as well, in case the lab has no internet.

Rehearse with 20+ random indices per model, including a misclassified one
(the hardware must still match PyTorch exactly):

```sh
python3 python/demo.py --model alexnet --random
python3 python/regress.py --model alexnet --count 50
```

## Live demo, one command per input

```sh
python3 python/demo.py --model alexnet --index <N>   # CIFAR-10, 10,000 test images
python3 python/demo.py --model lenet5  --index <N>   # MNIST
python3 python/demo.py --model mlp     --index <N>   # MNIST
```

Each command prints, in order:

1. the trained **PyTorch float** network's logits and class;
2. the **PyTorch INT8** network (the bit-exact golden model): the penultimate
   layer and the final logits;
3. the compiled hardware layers (`build/run/`, plus `build/run/input.png`);
4. the **behavioural simulation** of `rtl/cnn_accel.sv`, which compares every
   layer's INT8 output buffer with PyTorch and prints the cycle count per layer;
5. the last two layers side by side, then `PASS` or `FAIL`.

The hardware writes the last two layers to `build/run/hw_penultimate.txt` and
`build/run/hw_logits.txt` if the instructor wants to look at them.

## Same run in the Vivado simulator

Command line (from the repository root, after `source <Vivado>/settings64.sh`):

```sh
python3 python/demo.py --model alexnet --index <N> --xsim
```

Vivado GUI:

```sh
python3 python/compile.py --model alexnet --index <N>        # writes build/run/*.mem
vivado -mode batch -source scripts/create_vivado_project.tcl -tclargs build/vivado
vivado build/vivado/cnn_accel_u250.xpr
```

1. **Syntax check:** Flow Navigator → RTL Analysis → *Open Elaborated Design*
   (top `cnn_accel`). Show the Messages tab: no errors.
2. **Simulation:** *Run Simulation → Run Behavioral Simulation* (top
   `tb_cnn_accel`). The Tcl console prints one line per layer
   (`layer i: n/n INT8 values match the PyTorch reference, c cycles`) and
   `PASS cnn_accel class=...`.
3. For another image: run `python3 python/compile.py --model ... --index ...`
   again and relaunch the simulation; Vivado copies the new `.mem` files.

The compiler writes `params.tcl` with the array sizes, memory depths, and ROM
address width. Project creation applies these values to both the design and
simulation filesets. Recreate the project after changing the model or hardware
configuration; another input for the same model can use the existing project.
Scalar AlexNet needs 21 ROM address bits, which the compiler selects automatically.

Waveforms worth adding: `dut/state`, `dut/li`, `dut/mac/issuing`,
`dut/mac/g`, `dut/mac/out_valid`, `dut/mac/out_data`, `dut/fuse_we`,
`dut/layer_done`, `dut/cycle_count`, `dut/class_index`. Use signed decimal for
data.

## Questions to expect, and where the answers are

| Question | Answer in |
|---|---|
| Why this L x P? What does a bigger array buy? | `docs/RESULTS.md` sweep table and `docs/figures/sweep.png` |
| What did each optimisation give? | `docs/RESULTS.md` ablation table |
| How do you know every layer is right, not just the logits? | `tb/tb_cnn_accel.sv` checks every layer; `python/regress.py` |
| Requantisation formula and rounding? | `python/qnet.py` docstring, `rtl/requant_relu.sv` |
| Can an accumulator overflow? | `qnet.check_accumulator_bound`, run for every model |
| Where are the weights on the U250? | `docs/RESULTS.md`, full-design estimate |
| What is not finished? | `docs/DESIGN.md`, Limitations |

## Tiny GPT demo

```sh
make gpt-data gpt-export          # once (internet once); or use the zip's mem_examples/gpt
python3 python/gpt_demo.py --prompt "<instructor's prompt>" --new-tokens 24
```

Prints the tokenised prompt, the PyTorch FP32 continuation, the INT8 golden
model's continuation, then runs `rtl/transformer_top.sv` (the testbench fails
unless every generated token and every INT8 logit of every step matches the
golden model) and shows the last two layers' outputs and the final logits
side by side with decoded text. INT8 text may differ from FP32 after ~16 tokens;
the hardware must equal the INT8 golden model exactly. For Vivado, add
`rtl/*.sv` (not the CNN files) and `tb/tb_transformer_top.sv` with the
parameters printed in `build/gpt/demo_run/top_params.json` and `python/transformer_sim.py`.

For the row-parallel engine (G11) pass `--rows 2` or `--rows 4` to `python/gpt_demo.py` or
`python/transformer_sim.py` (or run `make gpt-test-rows`); the packer then writes `lanes x rows`
weight bank files and `top_params.json` carries the matching `ROWS` generic, which the testbench
and `scripts/vivado_transformer_synth.tcl` pick up.

Prompt batching (G12): add `--batch N` (with `--rows` 2 or 4 and `--on-chip-loop`) to `python/transformer_sim.py`,
or run `make gpt-test-batch`; `scripts/vivado_transformer_synth.tcl` takes the batch size as its seventh argument.

To show the token loop running on chip (one `start` per request; the testbench writes
the prompt buffer, checks every generated token and every INT8 logit, and covers
restart, EOS and rejected requests), run `make gpt-test-onchip`, or in Vivado use
`tb/tb_transformer_generate.sv` as the top (it needs `rtl/generate_ctrl.sv` and
`rtl/transformer_generate_top.sv` as well; the `PASS transformer_generate` line prints
the loop cost, 5 cycles per pass + 2).
