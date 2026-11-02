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
| 4 | Transformer accuracy/perplexity | **Closed for the tested 260K set.** Fresh calibration/evaluation covered 6,400 held-out tokens: 89.78% top-1 agreement; perplexity 3.6657 INT8 vs 3.4533 FP32. The existing stories15M result remains reference-only: 63.3% / 6.53 vs 2.61. Stories15M RTL was not run. | For stories15M RTL, first make the large classifier/embedding practical for simulation or hardware. |
| 5 | AlexNet post-synthesis simulation and power | **Synthesis complete; gate simulation incomplete.** A legal `L=16, P=1` replicated-memory profile passed the behavioral stream check and synthesized. Post-synthesis XSim ran for 16:27 on the 3,072-byte inference, then was stopped without a PASS marker; the 66 MB SAIF was partial and no power report was produced. An `L=8, P=8` legacy-memory synthesis attempt also stopped after 15 minutes without reports. | Use a faster gate-simulation strategy or a smaller hardware profile, then complete inference and collect a valid SAIF-based power report. |
| 6 | CNN feature-memory mapping for all models | **Checked; mapping issue remains.** Synthesis completed for all three models, and the behavioral wrapper passed. Replicated feature memories mapped to LUTRAM in all three synthesis reports despite the block-RAM hint. | Change the feature-buffer architecture and repeat synthesis to demonstrate BRAM mapping. |
| 7 | CNN timing closure | **MLP routed; target-sensitive.** Under the virtual 4 ns clock, routed WNS was −1.439 ns with 47 failing setup endpoints. A 6 ns retry still failed (WNS −0.171 ns, 2 endpoints); an 8 ns retry routed with WNS +0.480 ns and zero failing setup endpoints. The slower result closes only against the virtual 8 ns constraint. | Improve the 4 ns result and rerun with shell/board constraints. The 8 ns virtual-IO result does not establish U250 card timing. |
| 8 | Board-level timing, energy, and power | **Not measured.** There is no U250 card in the test setup. The XDC uses a virtual clock and IO budgets. | Validate using an actual U250 and its shell clocks, host interface, and instrumentation. A board is required for measured card power and sustained clock. |
| 9 | Hardware benefit from sparsity / W4 / W6 | **Open.** The screens and Network Slimming fine-tune are software-only; current CNN arithmetic and weight ROMs remain INT8 dense. | Implement matching low-bit or sparse storage/arithmetic/skip logic, then verify accuracy and synthesize it. Compare area, cycles, and activity-based energy. |
| 10 | Laptop CPU/iGPU/dGPU comparison | **Latency measured for AlexNet FP32.** On a fixed 16-image CIFAR-10 batch, PyTorch CUDA and OpenVINO CPU/iGPU/dGPU all ran; all OpenVINO targets agreed with PyTorch CPU on all 16 classes. Power and energy were not measured. | Repeat with sustained representative batches and capture device power/energy if the intended comparison requires it. |

## Completed checks to retain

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
