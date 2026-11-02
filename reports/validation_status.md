# Remaining validation and checks

Updated: 2026-11-02 (validation rerun; details below)

This document records what is still needed before treating the current results
as final hardware performance. “Complete” means the check ran and produced the
stated evidence; it does not imply board-level validation.

## Open checks

| Priority | Check | Current status | Evidence needed to close it |
|---:|---|---|---|
| 1 | Feature-map BRAM inference | **Checked; still open.** Synthesis-only checks ran for MLP, LeNet-5, and AlexNet. The `ram_style="block"` hint was not honored for replicated feature memories; those copies map to LUTRAM. Behavioral stream checks passed. | Change the memory architecture (for example, wide channel-packed buffers or a different read/replication structure), then rerun synthesis and compare LUTRAM/BRAM and timing. |
| 2 | Transformer Vivado resource/timing report | **Attempted; no report.** Synthesis used TinyStories-260K, one lane, and INT4 cache. The original 16-token run and a reduced two-token-context retry both stopped before producing utilization/timing reports or a checkpoint; the run logs end during early synthesis/mapping. | Retry on a host with more memory or simplify the synthesized design, then save utilization and timing reports. |
| 3 | Transformer multi-token functional quality | **Closed through position 128 for TinyStories-260K (RTL).** The 24-forward `make gpt-test` passed with every INT8 logit exact. A separate 129-forward run also passed with every logit exact, reaching position 128 (793,221 cycles). | For longer contexts or other models, continue checking every logit against the integer reference. |
| 4 | Transformer accuracy/perplexity | **Closed for the tested 260K set.** Fresh calibration/evaluation covered 6,400 held-out tokens: 89.97% top-1 agreement; perplexity 3.6635 INT8 vs 3.4533 FP32 (`results/gpt_quality_stories260k.json`, 64-lane re-export of 2026-11-02; an earlier run gave 89.78% / 3.6657). The existing stories15M result remains reference-only: 63.3% / 6.53 vs 2.61. Stories15M RTL was not run. | For stories15M RTL, first make the large classifier/embedding practical for simulation or hardware. |
| 5 | AlexNet post-synthesis simulation and power | **Synthesis complete; gate simulation incomplete.** A legal `L=16, P=1` replicated-memory profile passed the behavioral stream check and synthesized. Post-synthesis XSim ran for 16:27 on the 3,072-byte inference, then was stopped without a PASS marker; the 66 MB SAIF was partial and no power report was produced. An `L=8, P=8` legacy-memory synthesis attempt also stopped after 15 minutes without reports. | Use a faster gate-simulation strategy or a smaller hardware profile, then complete inference and collect a valid SAIF-based power report. |
| 6 | CNN feature-memory mapping for all models | **Checked; mapping issue remains.** Synthesis completed for all three models, and the behavioral wrapper passed. Replicated feature memories mapped to LUTRAM in all three synthesis reports despite the block-RAM hint. | Change the feature-buffer architecture and repeat synthesis to demonstrate BRAM mapping. |
| 7 | CNN timing closure | **MLP routed; target-sensitive.** Under the virtual 4 ns clock, routed WNS was −1.439 ns with 47 failing setup endpoints. A 6 ns retry still failed (WNS −0.171 ns, 2 endpoints); an 8 ns retry routed with WNS +0.480 ns and zero failing setup endpoints. The slower result closes only against the virtual 8 ns constraint. | Improve the 4 ns result and rerun with shell/board constraints. The 8 ns virtual-IO result does not establish U250 card timing. |
| 8 | Board-level timing, energy, and power | **Not measured.** There is no U250 card in the test setup. The XDC uses a virtual clock and IO budgets. | Validate using an actual U250 and its shell clocks, host interface, and instrumentation. A board is required for measured card power and sustained clock. |
| 9 | Hardware benefit from sparsity / W4 / W6 | **Open.** The screens and Network Slimming fine-tune are software-only; current CNN arithmetic and weight ROMs remain INT8 dense. | Implement matching low-bit or sparse storage/arithmetic/skip logic, then verify accuracy and synthesize it. Compare area, cycles, and activity-based energy. |
| 10 | Laptop CPU/iGPU/dGPU comparison | **Latency measured for AlexNet FP32.** On a fixed 16-image CIFAR-10 batch, PyTorch CUDA and OpenVINO CPU/iGPU/dGPU all ran; all OpenVINO targets agreed with PyTorch CPU on all 16 classes. Power and energy were not measured. | Repeat with sustained representative batches and capture device power/energy if the intended comparison requires it. |
| 11 | Host interface and host-time saving for the on-chip generation loop | **Open.** The loop is verified in simulation only; the prompt buffer, request registers and output buffer are plain ports with no XDMA/AXI-Lite wrapper, host runtime, or driver. The time saved per token on a real host was not measured, and the wrapper was not run through Vivado (`scripts/vivado_transformer_synth.tcl` accepts it as a top module). The controller has no watchdog. | Add a register window and host script, run a request on hardware, and compare host-driven and on-chip request times; synthesise the wrapper and report utilization and timing. |

## Completed checks to retain

- On-chip generation loop (`generate_ctrl` + `transformer_generate_top`): the
  controller testbench passes in four buffer geometries (mock core, directed and 300
  random runs each), and all 24 faults injected into the controller were caught. The
  integrated testbench passes on the demo model and on stories260K at 4 and 64 lanes: one
  `start` per request, every generated token, output-buffer entry and INT8 logit exact,
  including the 24-pass and the 129-pass (position 128) requests, with logits
  bit-identical to the host-driven run. Loop cost 5 cycles per pass + 2 (122,498 vs
  122,376 cycles for 24 passes at 64 lanes). Python suite: 70 tests pass; CNN unit and
  regression targets rerun and pass. Yosys: 246-409 LUT, 0 DSP for the controller.
  This is a simulation result: no host interface, Vivado run, or clock exists for it.
- Skipping the classifier on prompt passes (`skip_prompt_logits`, G10): tokens and the
  logits of the last prompt pass and of every generated pass are exact; skipped passes
  stream no logits and keep `token_valid` low; 540 cycles saved per skipped pass at 64 lanes
  (122,376 -> 120,216 for a 5-token prompt over 24 passes; 327,540 -> 306,480 for a
  40-token prompt over 60). Twelve injected faults in the controller, sequencer and core were
  all caught. Off by default; the core without it is unchanged (122,376 cycles, same logits).
- Row-parallel matvec (`ROWS` = 2 / 4, G11): `tb_matvec_rows` (random INT8 data, banked layout vs the
  single-row engine, two matrices at different bases, busy time exactly 1/ROWS) and `tb_argmax_vec`
  (widths 1-8, 400 random streams each) pass; stories260K is bit-exact (every INT8 logit of 24
  passes) at 4 / 16 / 32 / 64 lanes x 1 / 2 / 4 rows, and at 64 lanes x 4 rows for 129 passes
  (position 128) with the on-chip loop and the classifier skip; the demo model at rows 1 / 2 / 4; and
  `gpt_demo.py --rows 4` matches the INT8 golden model bit for bit. 64 lanes: 122,376 / 72,552 /
  47,640 core cycles for 24 passes (5,099 -> 1,985 cycles/token). Of 19 injected faults 18 were
  caught; the survivor (swapping the even/odd outputs of every RoPE pair) is an equivalent mutant.
  Yosys: matvec 4,318 -> 16,787 LUT, 72 -> 285 DSP at 4 rows. Simulation and per-module synthesis
  only: no Vivado run of the whole design, no clock, and the re-banked weights' BRAM mapping is unmeasured.
- Prompt batching (`BATCH` > 1, G12): the batched engine matches the single-row engine token by token on random
  data; the controller's chunking is checked against a reference in nine buffer geometries; the real model is
  bit-exact (every remaining logit) with a 5-token prompt at 4 and 64 lanes for 24 passes, 64 lanes for 129
  passes (position 128), and with a 40-token prompt at `BATCH` 8 and 16; the demo model for prompts of 1 to 15
  tokens including partial last chunks. 30 injected faults all caught. 64 lanes x 4 rows: 47,016 -> 42,200 core
  cycles (5-token request), 134,616 -> 90,068 (40-token). Matvec area is linear in the batch (Yosys: 66K LUT /
  1,137 DSP at 4 tokens). `BATCH` = 1 reproduces the earlier cycle counts exactly. Simulation and per-module
  synthesis only; no timing for the wide datapath.

- CNN model-level regressions: fresh 200-image runs were 200/200 bit-exact for
  MLP, LeNet-5, and AlexNet. The 200 randomized-layer checks were also 200/200
  bit-exact across six configurations (Icarus).
- Stream wrapper behavioral checks pass for MLP (784 input bytes, class 7),
  LeNet-5 (784 bytes, class 7), and AlexNet (3,072 bytes, class 3).
- MLP and LeNet-5 post-synthesis stream simulations pass and have SAIF-based
  power reports. They use virtual IO and are not placed-and-routed.
- AlexNet `L=16, P=1` full-core synthesis completed: 442,589 LUTs including
  327,680 LUTRAM, 1,379 FFs, 386 RAMB36, 2 RAMB18, and 8 DSPs; synthesis WNS
  was −11.071 ns under the virtual 4 ns clock. Behavioral stream inference
  passed, but post-synthesis XSim did not complete in 16:27 and produced no
  valid SAIF/power result. The `L=8, P=8` legacy-memory synthesis retry was
  stopped after 15 minutes without reports.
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
