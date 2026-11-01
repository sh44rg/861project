# Remaining validation and checks

Updated: 2026-11-02 (items 3 and 4 partly closed, see below)

This document records what is still needed before treating the current results
as final hardware performance. “Complete” means the check ran and produced the
stated evidence; it does not imply board-level validation.

## Open checks

| Priority | Check | Current status | Evidence needed to close it |
|---:|---|---|---|
| 1 | Feature-map BRAM inference | **Open.** The RAM-friendly wrapper synthesizes, but its measured MLP/LeNet runs mapped replicated feature memories to LUTRAM. A `ram_style="block"` hint is now present. The follow-up synthesis-only check was not run. | Recompile the profile with `python3 python/compile.py --model lenet5 --index 0 --lanes 8 --par 1 --pool-lanes 1 --fm-replicas 8 --no-fuse --output build/bram_lenet5`, then run `make vivado-post-synth FLOW=synth-only RUN_DIR=build/bram_lenet5 OUT_DIR=build/vivado_block_hint_lenet5`. Compare LUTRAM, BRAM, timing, and behavior with the prior LeNet report. |
| 2 | Transformer Vivado resource/timing report | **Open.** RTL synthesis was attempted with TinyStories-260K, 4 lanes, INT8 cache, and a 16-token synthesis cache cap. Vivado used roughly 14–17 GB resident memory and terminated before producing a complete report/checkpoint. | Retry on a host with more RAM or reduce the synthesis design. Save utilization and timing reports for at least one lane/cache profile before sweeping others. |
| 3 | Transformer multi-token functional quality | **Closed for TinyStories-260K (RTL).** 24 forward passes (5-token prompt + 19 generated), every INT8 logit of every step bit-exact against the integer reference at 1-64 lanes, in Verilator and Icarus (`make gpt-test`). Original status: **Open.** The six lane/cache RTL combinations pass one generated token at position zero. The test has no prior KV entries. | Simulate prompts and generated continuations over multiple positions; verify every logit/token against the matching integer reference at each step. |
| 4 | Transformer accuracy/perplexity | **Largely closed for 260K.** Per-tensor calibration gives 90.0% top-1 agreement and perplexity 3.66 vs 3.45 FP32 on 6,400 held-out tokens; stories15M reference-only: 63.3% / 6.53 vs 2.61. Not done: RTL on stories15M, longer contexts than 128 tokens. Original status: **Open.** For token ID 1 at position zero, FP32 predicts 403 while INT8 predicts 1. No tokenizer or evaluation text corpus was available. | Fix/calibrate quantization, then evaluate a held-out TinyStories text set and report token accuracy/perplexity for FP32, integer reference, and RTL. |
| 5 | AlexNet post-synthesis simulation and power | **Open.** Synthesis and area/timing reports completed. Behavioral stream simulation passed. Post-synthesis XSim was stopped after 2m43 without finishing a 3,072-byte inference; there is no post-synthesis PASS marker or SAIF power report. | Find a practical XSim strategy or smaller verification configuration, finish the gate-level inference, and collect SAIF-based Vivado power. Preserve a full-model behavioral result as the correctness baseline. |
| 6 | CNN feature-memory mapping for all models | **Partially open.** MLP and LeNet-5 post-synthesis stream simulations pass; AlexNet behavioral wrapper passes. Feature copies still map to LUTRAM in the completed runs. | Re-run the RAM-hint check, then repeat for the largest model if the mapping changes or if resource scaling is nonlinear. |
| 7 | CNN timing closure | **Open.** The MLP and LeNet-5 synthesis timing summaries have negative WNS at the virtual 4 ns clock; AlexNet also has negative WNS. No implementation/place-and-route was run. | Choose a feasible period, optimize the critical paths, then run place-and-route with appropriate shell/board constraints. |
| 8 | Board-level timing, energy, and power | **Not measured.** There is no U250 card in the test setup. The XDC uses a virtual clock and IO budgets. | Validate using an actual U250 and its shell clocks, host interface, and instrumentation. A board is required for measured card power and sustained clock. |
| 9 | Hardware benefit from sparsity / W4 / W6 | **Open.** The screens and Network Slimming fine-tune are software-only; current CNN arithmetic and weight ROMs remain INT8 dense. | Implement matching low-bit or sparse storage/arithmetic/skip logic, then verify accuracy and synthesize it. Compare area, cycles, and activity-based energy. |
| 10 | Laptop CPU/iGPU/dGPU comparison | **Not measured.** No consistent end-to-end latency or energy benchmark against the laptop devices is recorded. | Run the same model/checkpoint, input set, precision, and batch size on each available device; record warm-up, throughput, latency, memory, power source, and tool/runtime version. |

## Completed checks to retain

- CNN model-level regressions: the report set records 200/200 bit-exact sample
  predictions for MLP, LeNet-5, and AlexNet; the earlier Icarus cross-checks
  also pass on their recorded samples.
- Stream wrapper behavioral checks pass for MLP (784 input bytes, class 7),
  LeNet-5 (784 bytes, class 7), and AlexNet (3,072 bytes, class 3).
- MLP and LeNet-5 post-synthesis stream simulations pass and have SAIF-based
  power reports. They use virtual IO and are not placed-and-routed.
- AlexNet full-core synthesis completed and has utilization/timing evidence,
  but its post-synthesis simulation did not finish.
- TinyStories Transformer one-token RTL/reference checks pass for lane widths
  1, 2, and 4 with both INT4 and INT8 KV-cache formats. They check position 0
  only, not multi-token cache behavior.
- A small AlexNet Network Slimming run completed in software and was evaluated
  on the full test set; it lost 2.84 percentage points while reducing MACs by
  15.95%. It is not an RTL result.

## Boardless interpretation

The selected FPGA part is `XCU250-FIGD2104-2L-E`. The virtual constraint file
does not assign package pins or describe a U250 PCIe shell. The current core
does not include a deployable PCIe/host runtime. All current Vivado values are
synthesis-level estimates, not U250 card measurements.
