# Changes in the final session

Details and measurements: `docs/EFFICIENCY_GAINS.md` (entries G1-G8, C1-C2).

## Fixes
- `scripts/package.sh` now works on macOS (no GNU `realpath -m`, bash 3.2 empty-array bug); portable `/tmp` test.
- Corrected the "full CIFAR-10 test split" wording and the stale resource table in the report draft.
- Tools/data set up: Verilator, Yosys, CIFAR-10, stories260K tokenizer, TinyStories text.

## Tiny GPT (TinyStories-260K)
- **G1 Calibration** (`python/calibrate.py`, `llama_float.py`, `llama_torch.py`): per-tensor activation scales. INT8 vs FP32 top-1 agreement 1.4% -> 90.0%, perplexity 112 -> 3.66 (FP32 3.45).
- **Multi-token verification**: testbench checks every INT8 logit of every step (24 forward passes) at 1-64 lanes, Verilator and Icarus.
- **G2** wider lanes with zero-padded rows (4 -> 64). **G3** zero-copy operands. **G4** parallel attention across KV heads. **G5** RoPE folded into the QKV stream. **G8** 8-wide RMSNorm.
  Total: 72,602 -> 5,099 cycles/token (14.2x), bit-exact.
- **G6** per-module Yosys resource estimates (`make gpt-synth`) and extrapolation.
- **G7** stories15M ran through the calibrate/export/integer-reference flow only (Python reference, no RTL).
- New flow: `make gpt-data gpt-export gpt-demo gpt-test`, `python/gpt_demo.py` (FP32 vs INT8 golden vs RTL, last two layers, decoded text).

## CNN
- **C1** INT8 DSP packing in `mac_engine` (`PACK` parameter): DSP 1,152 -> 640 at 32x32 (+7% LUT), exhaustively proven and bit-exact in regressions.
- **C2** per-model array-size analysis from existing sweeps (analysis only).
- Re-ran all regressions on the final RTL: MLP, LeNet-5, AlexNet 200/200; random layers; AlexNet INT8 accuracy 89.85% reproduced.

## Tests and docs
- New `tests/test_gpt_flow.py`; 44 Python tests, all RTL benches pass.
- Updated README, DESIGN, VIVADO_DEMO, PRESENTATION, REPORT_DRAFT, `reports/validation_status.md`.
- Submission zip bundles the GPT model (`mem_examples/gpt`); rebuild with `bash scripts/package.sh`.

## Not done / limits
- No Vivado: all resource numbers are Yosys estimates, clock is assumed.
- GPT attention keeps K/V in registers (does not scale to 512 context); stories15M not run in RTL.
- Not attempted: Winograd, image-load overlap, GPT output-channel parallelism, timing closure.
