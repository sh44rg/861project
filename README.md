# Tiny GPT on Alveo U250

This repository implements a bit-exact integer reference path and reusable
SystemVerilog building blocks for the design in `tiny_gpt_u250_plan.md`.

The checked-in default is a deliberately small deterministic transformer
(`demo`: 16-wide, 2 layers, 32 tokens) so that the complete software flow and
RTL unit tests finish in seconds. The same Python arithmetic is parameterized
for llama2.c checkpoints; generated memory files are consumed directly by the
RTL.

## Quick start

Requirements: Python 3.10+, NumPy, GNU Make, and Icarus Verilog 12+ (or
Vivado/XSim).

```sh
make setup
make all
```

`make all`:

1. generates and exports a deterministic quantized demo model;
2. runs the integer transformer and writes golden tokens/debug tensors;
3. generates RTL unit-test vectors and lane-banked memory files;
4. runs Python tests and the matvec, RMSNorm, RoPE, attention, argmax, and
   operation-sequencer RTL tests;
5. checks the simulated outputs against the golden files.

Useful targets:

```sh
make demo       # regenerate model, golden outputs, and vectors
make test-py    # fixed-point/reference tests
make test-rtl   # behavioral RTL tests with iverilog
make clean
```

## Exporting a llama2.c checkpoint

```sh
python3 python/export.py \
  --checkpoint path/to/stories260K.bin \
  --output build/stories260k \
  --lanes 8
```

The exporter reads dimensions from the checkpoint header instead of relying on
hard-coded model sizes. It folds RMSNorm gains into the following matrix
columns, quantizes matrix rows to INT8, and emits JSON metadata plus lane-banked
hex files. Run `python3 python/ref_int.py --model build/stories260k/model.json`
to produce golden outputs.

## Repository layout

- `python/`: checkpoint export, fixed-point operators, integer reference, and
  output checker
- `rtl/`: synthesizable parameterized arithmetic units
- `tb/`: self-checking behavioral testbenches
- `configs/`: model/run configuration
- `build/`: generated models, memories, logs, and debug dumps
- `docs/`: Vivado and demo instructions

## Current boundary

The repository provides the verified baseline arithmetic and module-level
hardware required before full integration. U250 SLR floorplanning, DSP SIMD
packing, full-model RTL sequencing, and stories15M synthesis numbers cannot be
truthfully precomputed without Vivado and the checkpoint. Those are explicit
follow-on synthesis tasks; no estimated throughput is presented as measured.
