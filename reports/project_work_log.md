# Project work log: efficiency and FPGA verification

Updated: 2026-10-31

This report is a consolidated account of the model, compiler, RTL, experiment,
and verification work done for the efficiency-focused project. Measurements are
called out as measurements; estimates, partial simulations, and unimplemented
ideas are labeled separately.

## 1. Starting project and scope

The repository contains three CNN inference paths (MLP, LeNet-5, and a CIFAR-10
AlexNet adaptation) plus a small streaming Transformer RTL prototype. The CNN
models use project-trained checkpoints and an INT8 export/compiler. The FPGA
target part is `XCU250-FIGD2104-2L-E`. The available environment has Vivado
2026.1, but no physical U250 board. The aim of this work was to measure model
size, cycle/latency trade-offs, FPGA synthesis resource use, and activity-based
power where the available tools made that possible.

The “standard model” comparisons use the project's own floating-point
checkpoints or a scalar version of the same integer workload. They are not
comparisons against canonical pretrained reference checkpoints for MLP,
LeNet-5, or AlexNet.

## 2. CNN baseline inventory and model-level gains

| Model | Dataset/input | Parameters or INT8 weights | FP32 accuracy | INT8 accuracy | INT8/FP32 argmax match |
|---|---|---:|---:|---:|---:|
| MLP 784-128-64-10 | MNIST, 10,000 test items | 109,184 | 98.28% | 98.28% | 99.98% |
| LeNet-5 | MNIST, 10,000 test items | 61,470 | 99.22% | 99.23% | 99.95% |
| AlexNet CIFAR-10 adaptation | CIFAR-10, 10,000 test items | 1,312,704 | 89.79% | 89.85% | 99.48% |

INT8 exports are smaller than the recorded FP32 checkpoints:

| Model | FP32 checkpoint bytes | INT8 export bytes | File reduction |
|---|---:|---:|---:|
| MLP | 445,319 | 102,185 | 77.1% |
| LeNet-5 | 258,881 | 62,936 | 75.7% |
| AlexNet | 5,285,464 | 1,180,570 | 77.7% |

These file reductions come from integer export and serialization differences.
The metric is checkpoint/export file size, not an FPGA bitstream or resident
memory measurement.

## 3. CNN compute and cycle experiments

The CNN datapath sweeps spatial lanes (`L`) and output parallelism (`P`). The
reported core optimizations in the compiler/RTL are parallel MAC lanes,
output-channel parallelism, flattening channel/kernel reductions, and an
optional fused pooling path that avoids storing values discarded by max-pool.
Cycle counts are simulator/cycle-model results; latency tables assume a
200 MHz clock and are not measured U250 clock performance.

At the compact L8/P4 point, the recorded scalar-to-parallel cycle comparisons
are:

| Model | Scalar cycles | L8/P4 cycles | Speed-up | L8/P4 latency at assumed 200 MHz |
|---|---:|---:|---:|---:|
| MLP | 109,211 | 3,443 | 31.7x | 17.2 us |
| LeNet-5 | 422,879 | 15,765 | 26.8x | 78.8 us |
| AlexNet | 89,453,719 | 2,789,528 | 32.1x | 13.95 ms |

The model sweep includes L8/P4, L16/P8, L32/P8, L32/P16, and L32/P32. The
largest point gives the most parallelism, but the MAC-engine Yosys synthesis
estimates rise from 5,534 LUT / 1,240 FF / 48 DSP at L8/P4 to 97,444 LUT /
13,929 FF / 1,152 DSP at L32/P32. L16/P8 is a middle point in the reported
area/cycle trade-off. These figures are MAC-engine only and do not include the
full model ROMs or feature-map implementation.

Full model sizes, detailed profile cycles, and previous model sweeps are in
[`efficiency_performance.md`](efficiency_performance.md),
[`docs/RESULTS.md`](../docs/RESULTS.md), and `results/sweep_*.json`.

## 4. CNN streaming wrapper and memory redesign

The previous feature-map pattern exposed many simultaneous reads and writes
from two ping-pong memories, which Vivado could not map into ordinary BRAM
ports. The project added `rtl/feature_ram_replica.sv` and an opt-in replicated
feature-map profile. Each lane gets a synchronous read copy; the scheduler
serializes image, MAC, and pooling writes onto a shared write path. The RAM
oriented profile requires P=1, fusion off, one pool read lane, and one replica
per MAC lane. The existing fast behavioral profile remains available.

`rtl/cnn_accel_stream_top.sv` wraps the core in an input image stream and
single-class output stream. `tb/tb_cnn_accel_stream_power.sv` checks this
interface and can collect SAIF activity. The reported wrapper behavior is:

- MLP: accepts 784 bytes and returns class 7.
- LeNet-5: accepts 784 bytes and returns class 7.
- AlexNet: accepts 3,072 bytes and returns class 3.

All three pass the behavioral wrapper check. Full-core U250-part synthesis
completed for all three. The RAM replicas were mapped as LUTRAM in the
recorded runs. A `ram_style="block"` hint was added afterward; the follow-up
mapping check remains open.

### Completed MLP and LeNet-5 post-synthesis checks

Both models completed Vivado synthesis, post-synthesis functional stream
simulation, SAIF collection, and activity-based power estimation. At the
assumed 250 MHz virtual clock:

| Model | Total LUT / LUTRAM | FF | RAMB36 / RAMB18 | DSP | Dynamic / static estimate | Simulated inference / dynamic energy | WNS |
|---|---:|---:|---:|---:|---:|---:|---:|
| MLP | 4,846 (2,242 / 2,560) | 541 | 32 / 2 | 5 | 0.196 W / 2.948 W | 57.943 us / ~11.36 uJ | -2.210 ns |
| LeNet-5 | 17,971 (6,084 / 11,840) | 718 | 16 / 2 | 8 | 0.733 W / 2.958 W | 280.239 us / ~205.42 uJ | -10.975 ns |

The energy is dynamic-power estimate multiplied by the simulated duration.
SAIF directly matched 56% of MLP nets and 58% of LeNet-5 nets; Vivado
estimated activity for the rest. Device static power is not assigned to one
inference. These reports use virtual IO and are not routed or board power.
Both designs miss the 4 ns virtual timing target.

### AlexNet synthesis and simulation status

AlexNet synthesis completed with 222,023 LUTs (58,133 logic and 163,840
LUTRAM), 1,147 FF, 386 RAMB36, 2 RAMB18, and 8 DSP. WNS is -11.012 ns under
the virtual 4 ns clock. The behavioral stream simulation passed. The
post-synthesis XSim run was stopped after 2 minutes 43 seconds without
completing its 3,072-byte inference. There is no post-synthesis PASS or SAIF
power number.

## 5. Sparsity, pruning, and reduced-precision experiments

Several different stages were tried and kept distinct:

- **Direct channel removal:** L1-ranking and removing conv2 filters without
  retraining caused a severe accuracy loss. This screen was rejected as a
  compressed-model result.
- **Network Slimming:** an L1 penalty was applied to conv2 BatchNorm scales,
  32 of 128 channels were removed, and the compact model was fine-tuned. With
  5,000 training examples, two regularization epochs, two fine-tuning epochs,
  and seed 861, full test accuracy changed from 89.78% to 86.94% (-2.84 pp).
  MACs fell 15.95% (89.26M to 75.03M); weights fell 8.11% (1,312,704 to
  1,206,208). This is software FP32 only and is not counted as an FPGA gain.
- **W6/W4 screening:** a 256-example screen gave W6 accuracy 90.62% and W4
  87.11%, against W8 89.45%. Ideal packed sizes were 984,528 B and 656,352 B.
  The small sample and lack of matching RTL mean there is no claimed hardware
  or accuracy gain.
- **SCNN-style sparse screen:** layer weight zero fractions were only
  0.1–1.6%. Combining activation and weight zeros under an independence
  assumption suggests 43.3% of MAC pairs could be skipped, but the RTL has no
  sparse data format or skip logic. Value/index storage for the measured
  weight zeros costs 1.86–2.35x dense weight storage before row pointers.
- **HWC/Eyeriss-v2-inspired screen:** a software read-word count suggests
  spatial-major channel-last layouts can lower wide-word reads for some
  AlexNet layers. No matching RTL or FPGA result exists.

The runnable experiment code and more detail are in
[`docs/EFFICIENCY_EXPERIMENTS.md`](../docs/EFFICIENCY_EXPERIMENTS.md).

## 6. Transformer checkpoint and RTL work

A real TinyStories-260K checkpoint was exported: 5 layers, DIM=64, HIDDEN=172,
8 query heads, 4 KV heads, vocabulary 512, and maximum sequence 512. The
checkpoint is 1,056,540 B and has 260,032 unique FP32 parameters. Unique INT8
weight/embedding values occupy 259,328 B (75.1% below the FP32 parameter
payload); exported arrays store 292,096 values because classifier and
embedding are separate arrays. The compressed NPZ export is 306,192 B.

The RTL now parameterizes matvec width for 1, 2, or 4 lanes and KV cache width
for INT4 or INT8. One-token position-zero Verilator tests pass against the
matching integer reference for all six lane/cache combinations:

| Lanes | Cycles/token | INT4 capacity at 512 tokens | INT8 capacity at 512 tokens |
|---:|---:|---:|---:|
| 1 | 266,178 | 163,840 B | 327,680 B |
| 2 | 136,514 | 163,840 B | 327,680 B |
| 4 | 71,682 | 163,840 B | 327,680 B |

This measures a generated token at position zero only. The cache-capacity
values assume the current per-query-head cache copies and are declared
capacity calculations, not mapped BRAM. FP32 software predicts token 403 for
token ID 1 while the INT8 reference and RTL predict token 1. The quality
mismatch means the size/cycle results are not a quality-preserving comparison.
No real text corpus, multi-token perplexity result, or useful quality baseline
was produced.

Vivado synthesis was attempted at four lanes and INT8 cache with a 16-token
cache cap. Vivado consumed approximately 14–17 GB resident memory and ended
before producing a complete report or checkpoint. At the user's request, no
further resource-heavy synthesis was run. Transformer FPGA resource and timing
numbers are therefore absent.

During RTL verification, a truncated classifier output index was corrected to
cover the vocabulary width, and weight-bank address widths were increased to
avoid wrapping for 1-/2-lane layouts. All six one-token variants then passed.

### 6a. On-chip generation loop (added 2026-11-02)

The host used to run the token loop: one `start` per forward pass, reading the result
and feeding it back. `rtl/generate_ctrl.sv` (prompt buffer, `prompt_len`,
`max_new_tokens`, optional EOS stop, output stream and buffer, request validation,
core restart per request) and `rtl/transformer_generate_top.sv` (wiring to the unchanged
`transformer_top`) move the loop on chip. `max_new_tokens` generated tokens take
`prompt_len + max_new_tokens - 1` passes.

Verification: `tb/tb_generate_ctrl.sv` (mock core with variable latency/hold, four buffer
geometries, directed and random runs; all 24 injected controller faults were caught) and
`tb/tb_transformer_generate.sv` (real core, one `start` per request; every token, output
buffer entry and INT8 logit checked; restart without reset, EOS, rejected requests,
out-of-vocabulary token, `start` and prompt writes while busy). Python:
`python/transformer_sim.py --on-chip-loop`, `make gpt-test-onchip`,
`tests/test_generate_flow.py` (the suite is now 70 tests with G12). On stories260K at 64 lanes the
24-pass request takes 122,498 cycles against 122,376 for the core alone (loop cost
5 cycles per pass + 2), with logits bit-identical to the host-driven run; the 129-pass
request (position 128) takes 793,868 against 793,221. The Yosys estimate for the
controller is 246 LUT / 219 FF (16-token context) to 409 LUT / 203 FF / 1 RAMB18 (512).
`skip_prompt_logits` (G10) lets the prompt passes before the last skip the final norm,
classifier and argmax (new `skip_head` input on `transformer_top` and `op_sequencer`): 540 cycles
saved per skipped pass at 64 lanes, 122,376 -> 120,216 cycles for a 5-token prompt over 24 passes
and 327,540 -> 306,480 for a 40-token prompt over 60, with identical tokens and identical logits
for the remaining passes. It is off unless the host sets it, so all earlier numbers are unchanged.

Row-parallel matvec (G11, `ROWS` = 2 or 4): `matvec_stream` computes `ROWS` output rows per group
from weight banks re-laid out by `pack_transformer.py --rows` (bank `slot * lanes + lane`; the same
weights, not copies), with `ROWS` accumulators and requantisers, whole-group RoPE in `transformer_top`
and a `WIDTH`-wide `argmax_unit`; `ROWS` must be 1 or even and divide 64, 32, 172 and 512. At 64
lanes the 24-pass request takes 122,376 / 72,552 / 47,640 core cycles at 1 / 2 / 4 rows (5,099 ->
1,985 cycles/token), bit-exact at every lanes (4-64) x rows (1-4) point and in the 129-pass run
(793,221 -> 391,515). Yosys: matvec 4,318 -> 16,787 LUT and 72 -> 285 DSP at 4 rows (about 90K LUT and
844 DSP for the whole design, estimate). `ROWS` = 1 is the default and unchanged. New: `tb_matvec_rows`
(differential against the single-row engine), `tb_argmax_vec`, `tests/test_rows_flow.py`,
`make gpt-test-rows`, `--rows` on `transformer_sim.py` / `gpt_demo.py`.

Prompt batching (G12): `transformer_top` takes up to `BATCH` consecutive prompt tokens per start (`token_id`
widened, new `batch_n`), `matvec_stream` applies each weight to `TOKENS` operand vectors at once, and
`generate_ctrl` feeds the prompt in chunks when `skip_prompt_logits` is set (core starts, not tokens, now
cost the 5-cycle loop overhead). Attention, the norms and SiLU stay per token and in order, so the result is
exactly causal. At 64 lanes x 4 rows the 5-token request takes 47,016 -> 42,200 core cycles and the 40-token
request 134,616 -> 90,068, bit-exact (24 and 129 passes, partial and multi-chunk prompts). Yosys: matvec 16,787
-> 66,109 LUT and 285 -> 1,137 DSP at 4 tokens (130,905 / 2,273 at 8). `BATCH` = 1 is cycle-exact with the
previous design. New: `tb_matvec_rows` TOKENS mode, batched mock core in `tb_generate_ctrl`,
`tests/test_batch_flow.py`, `--batch` on `transformer_sim.py`, `make gpt-test-batch`; thirty injected faults
were all caught.

Not done: a host interface for the wrapper, a Vivado run of it
(`scripts/vivado_transformer_synth.tcl` accepts it as a top module but has not been
run), a measurement of the host time saved, and a watchdog. Sections 6 and 9 above
describe the earlier four-lane position-zero state of the Transformer work; the later
64-lane multi-token results are in [`docs/EFFICIENCY_GAINS.md`](../docs/EFFICIENCY_GAINS.md).

## 7. Constraints, tools, and interpretation

Vivado reports target the correct U250 part but use a virtual clock/IO XDC.
There is no package pin plan, PCIe endpoint, host runtime, place-and-route
result, bitstream, or physical card power measurement. Synthesis WNS and
resource counts do not prove a deployable design or a sustained 250 MHz clock.

The GPU software fine-tune ran only after a Python environment with PyTorch
became available. An earlier CUDA wheel download timed out on an NVIDIA
dependency; that setup attempt is not a measured GPU comparison. OpenVINO was
installed in `.venv-gpu`, but no CPU/iGPU/dGPU-versus-U250 benchmark is
recorded.

## 8. Main files changed or added

- **CNN compiler/runtime:** `python/compile.py`, `python/sim.py`, `python/stream_sim.py`.
- **CNN RTL:** `rtl/cnn_accel.sv`, `rtl/feature_ram_replica.sv`,
  `rtl/pool_engine.sv`, `rtl/cnn_accel_stream_top.sv`.
- **CNN Vivado flow:** `scripts/vivado_post_synth.tcl`,
  `scripts/vivado_power_saif.tcl`, `scripts/vivado_report_checkpoint.tcl`,
  `constraints/u250/core_virtual_io.xdc`, and stream power testbench.
- **Efficiency experiments:** `python/efficiency_experiments.py`,
  `python/structured_sparsity.py`, reports under `build/efficiency/` when run.
- **Transformer:** `python/pack_transformer.py`, `python/ref_int.py`,
  `python/transformer_one_token_report.py`, `python/transformer_sim.py`,
  `python/transformer_sweep.py`, `rtl/transformer_top.sv`,
  `rtl/matvec_stream.sv`, `rtl/attention_unit.sv`, and
  `scripts/vivado_transformer_synth.tcl`. On-chip generation loop:
  `rtl/generate_ctrl.sv`, `rtl/transformer_generate_top.sv`,
  `tb/tb_generate_ctrl.sv`, `tb/tb_transformer_generate.sv`,
  `tests/test_generate_flow.py`. Row-parallel matvec: `rtl/matvec_stream.sv`, `rtl/argmax_unit.sv`,
  `python/pack_transformer.py`, `tb/tb_matvec_rows.sv`, `tb/tb_argmax_vec.sv`, `tests/test_rows_flow.py`.
- **Documentation and profiles:** `README.md`, `docs/RESULTS.md`,
  `results/sweep_mlp.json`, `results/synth_profiles_yosys.json`, and the
  `reports/` directory.

## 9. Final status

The strongest completed evidence is (a) INT8 export size and full-test CNN
accuracy, (b) bit-exact CNN behavioral cycles and the L/P trade-off, (c) MLP
and LeNet post-synthesis simulation and SAIF-based power estimates, (d)
multi-token Transformer checks with every INT8 logit exact (through position
128), and (e) Transformer quality on 6,400 held-out tokens (89.97% top-1
agreement, perplexity 3.66 vs 3.45 FP32). The main unfinished items are
feature-map BRAM inference, AlexNet post-synthesis power, Transformer Vivado
synthesis, lower-bit/sparse hardware realization, and physical U250 validation. The prioritized validation list is in
[`validation_status.md`](validation_status.md).
