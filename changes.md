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
  Total: 72,602 -> 5,099 cycles/token (14.2x), bit-exact; with G11 (`ROWS` = 4) 1,985 cycles/token (36.6x).
- **G6** per-module Yosys resource estimates (`make gpt-synth`) and extrapolation.
- **G9** on-chip generation loop (`rtl/generate_ctrl.sv`, `rtl/transformer_generate_top.sv`): prompt buffer, `prompt_len` / `max_new_tokens` / optional EOS, output token stream and buffer; one `start` per request instead of one per token. Loop cost 5 cycles/pass + 2 (122,498 vs 122,376 cycles for 24 passes at 64 lanes), identical tokens and logits. `make gpt-test-onchip`, `transformer_sim.py --on-chip-loop`, `tb_generate_ctrl` (mock core, mutation-checked), `tb_transformer_generate`, `tests/test_generate_flow.py`.
- **G12** prompt batching (`BATCH` / `TOKENS` parameters, `--batch`, `make gpt-test-batch`): `transformer_top` carries up to `BATCH` consecutive prompt tokens per start (`token_id` widened, new `batch_n`), `matvec_stream` applies each weight to all of them (linear area: 66K LUT / 1,137 DSP at 4 tokens), `generate_ctrl` chunks the prompt when `skip_prompt_logits` is set. Bit-exact; `BATCH` = 1 cycle-exact with before. 64 lanes x 4 rows: 5-token request 47,016 -> 42,200 core cycles, 40-token request 134,616 -> 90,068. `tb_matvec_rows` (TOKENS), `tb_generate_ctrl` (batched mock core), `tests/test_batch_flow.py`; 30 injected faults caught.
- **G11** row-parallel matvec (`ROWS` = 2 or 4 output rows per cycle, `pack_transformer.py --rows`, `transformer_sim.py --rows`, `make gpt-test-rows`): weight banks re-laid out (not duplicated), `ROWS` requantisers, whole-group RoPE and a wide argmax. 64 lanes: 5,099 -> 3,023 -> **1,985 cycles/token** (122,376 -> 72,552 -> 47,640 for 24 passes), bit-exact at every lanes x rows point; matvec 4.3K -> 16.8K LUT, 72 -> 285 DSP at 4 rows. Default `ROWS` = 1 is unchanged. `tb_matvec_rows` (differential), `tb_argmax_vec`, `tests/test_rows_flow.py`.
- **G10** `skip_prompt_logits`: prompt passes except the last skip the final norm, classifier and argmax (`skip_head` on `transformer_top` / `op_sequencer`). 540 cycles per skipped pass at 64 lanes (122,376 -> 120,216 for a 5-token prompt, 327,540 -> 306,480 for a 40-token prompt); tokens and the remaining logits identical; off by default, so earlier results are unchanged.
- **G7** stories15M ran through the calibrate/export/integer-reference flow only (Python reference, no RTL).
- New flow: `make gpt-data gpt-export gpt-demo gpt-test`, `python/gpt_demo.py` (FP32 vs INT8 golden vs RTL, last two layers, decoded text).

## CNN
- **C1** INT8 DSP packing in `mac_engine` (`PACK` parameter): DSP 1,152 -> 640 at 32x32 (+7% LUT), exhaustively proven and bit-exact in regressions.
- **C2** per-model array-size analysis from existing sweeps (analysis only).
- Re-ran all regressions on the final RTL: MLP, LeNet-5, AlexNet 200/200; random layers; AlexNet INT8 accuracy 89.85% reproduced.

## Tests and docs
- New `tests/test_gpt_flow.py` and `tests/test_generate_flow.py`; 70 Python tests (44 + 8 for the on-chip loop and skip + 9 for row-parallel matvec + 9 for prompt batching), all RTL benches pass.
- Updated README, DESIGN, VIVADO_DEMO, PRESENTATION, REPORT_DRAFT, `reports/validation_status.md`.
- Submission zip bundles the GPT model (`mem_examples/gpt`); rebuild with `bash scripts/package.sh`.

## Re-export
- stories260K re-exported at 64 lanes (`make gpt-export`), so the zip's `mem_examples/gpt` reproduces 5,099 cycles/token; quality file now 89.97% / 3.6635 (was 89.78% / 3.6657).

## Not done / limits
- Vivado reports exist only for reduced CNN profiles with virtual I/O (`reports/vivado_2026-11-02/`); the default 32x32 array and the GPT have no completed Vivado run, so their resource numbers are Yosys estimates and their clock is assumed.
- GPT attention keeps K/V in registers (does not scale to 512 context); stories15M not run in RTL.
- Not attempted: Winograd, image-load overlap, GPT output-channel parallelism, timing closure.
