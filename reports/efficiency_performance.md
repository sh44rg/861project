# Model efficiency results

Updated: 2026-10-31. This report separates measured software/RTL behavior from
Vivado synthesis estimates and from unimplemented optimization ideas. The CNN
models are project-trained models. No official pretrained download of the
canonical MLP, LeNet-5, or AlexNet is used as an accuracy baseline; comparisons
below use the project's own FP32 checkpoints.

## CNN checkpoint size and accuracy

The checked-in FP32 checkpoint and quantized export sizes are actual file sizes.
Accuracy and argmax agreement use each model's full 10,000-image test set (MNIST for the MLP and LeNet-5, CIFAR-10 for AlexNet).

| Model | Parameters | FP32 accuracy | INT8 accuracy | Argmax agreement | FP32 checkpoint | INT8 export | File reduction |
|---|---:|---:|---:|---:|---:|---:|---:|
| MLP 784-128-64-10 | 109,184 | 98.28% | 98.28% | 99.98% | 445,319 B | 102,185 B | 77.1% |
| LeNet-5 | 61,470 | 99.22% | 99.23% | 99.95% | 258,881 B | 62,936 B | 75.7% |
| AlexNet, CIFAR-10 32x32 adaptation | 1,312,704 | 89.79% | 89.85% | 99.48% | 5,285,464 B | 1,180,570 B | 77.7% |

The INT8 export preserves the reported test accuracy for these checkpoints.
That does not mean quantization improves accuracy generally.

## CNN latency and array-size trade-off

Cycle counts below are bit-exact simulator results for the listed profiles.
Latency assumes 200 MHz; it is not a measured U250 or laptop latency. The
scalar baseline is one multiplier. Array area below is Yosys 0.66 MAC-engine
area, not full-model area.

| Model | Scalar cycles | L8/P4 cycles | Speed-up | L8/P4 at 200 MHz |
|---|---:|---:|---:|---:|
| MLP | 109,211 | 3,443 | 31.7x | 17.2 us |
| LeNet-5 | 422,879 | 15,765 | 26.8x | 78.8 us |
| AlexNet | 89,453,719 | 2,789,528 | 32.1x | 13.95 ms |

| MAC-engine profile | Multipliers | LUT | FF | DSP48E2 |
|---|---:|---:|---:|---:|
| L8/P1 | 8 | 2,157 | 541 | 12 |
| L8/P4 | 32 | 5,534 | 1,240 | 48 |
| L16/P8 | 128 | 15,763 | 2,691 | 160 |
| L32/P8 | 256 | 26,383 | 3,731 | 288 |
| L32/P16 | 512 | 50,106 | 7,130 | 576 |
| L32/P32 | 1,024 | 97,444 | 13,929 | 1,152 |

For the model sweeps, L16/P8 is generally a balanced point: it uses 4x the
L8/P4 multiplier count and takes roughly one quarter of its cycles. L32/P8
reduces cycles further at 8x the multiplier count. L32/P32 sharply increases
resources and can have diminishing returns, especially for LeNet-5. These
MAC-engine estimates omit feature-map storage, wrapper logic, placement, and
timing closure, so they do not establish a U250 fit by themselves.

## Feature-map storage and full-core Vivado results

The RAM-friendly CNN configuration uses L8/P1, eight synchronous read
replicas, unfused pooling, and one shared write port per ping-pong buffer. This
removes the unsupported multiport access pattern and allows full-core synthesis.
MLP, LeNet-5, and AlexNet wrapper behavior accepts the complete input stream and
returns the same class as the reference.

The completed MLP and LeNet-5 runs target the U250 part with a virtual 4 ns
clock and virtual IO; neither includes placement or routing. Both post-synthesis
stream simulations pass:

| Model | Total LUTs (logic + LUTRAM) | FF | RAMB36 | RAMB18 | DSP | Dynamic power | Device static | Dynamic energy per simulated inference | Stream result | WNS at 250 MHz |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| MLP | 4,846 (2,242 + 2,560) | 541 | 32 | 2 | 5 | 0.196 W | 2.948 W | ~11.36 uJ | 784 B, class 7 | -2.210 ns |
| LeNet-5 | 17,971 (6,084 + 11,840) | 718 | 16 | 2 | 8 | 0.733 W | 2.958 W | ~205.42 uJ | 784 B, class 7 | -10.975 ns |
| AlexNet | 222,023 (58,133 + 163,840) | 1,147 | 386 | 2 | 8 | not measured | not measured | not measured | 3,072 B, class 3 | -11.012 ns |

MLP's simulated inference takes 57.943 us; LeNet-5 takes 280.239 us.
Multiplying duration by SAIF-based dynamic power gives the approximate dynamic
energy shown above. SAIF matched 56% of MLP nets and 58% of LeNet-5 nets; Vivado
estimated activity for the rest. Static device power is not attributed to one
inference. These are boardless estimates, not U250 measurements.

The timing reports show 29 failing MLP endpoints and 137 failing LeNet-5
endpoints at 250 MHz; neither design meets the virtual timing target. Feature
copies still map to distributed LUT RAM in these runs. A `ram_style="block"`
hint has been added for a follow-up synthesis check; its impact is not included
here. AlexNet full-core synthesis also completed. Its 222,023 LUTs include
163,840 LUTRAMs for replicated feature maps; it uses 386 RAMB36 and 8 DSPs.
WNS is -11.012 ns at 250 MHz. The post-synthesis simulation was stopped after
2 minutes 43 seconds without completing the 3,072-byte inference. A later
`L=16, P=1` run also passed behavioral inference and synthesized with 442,589
LUTs (327,680 LUTRAM), 1,379 FFs, 386 RAMB36, 2 RAMB18, and 8 DSPs; synthesis
WNS was -11.071 ns at the virtual 4 ns clock. Its post-synthesis XSim run was
stopped after 16:27 without a PASS marker. The 66 MB SAIF file was partial, so
there is no valid AlexNet SAIF-based power result. These are unplaced estimates.

An MLP placement-and-routing retry met timing only at a relaxed virtual clock:
the 4 ns route had WNS -1.439 ns (47 failing endpoints), the 6 ns route had
-0.171 ns (2 failing endpoints), and the 8 ns route had +0.480 ns (zero failing
endpoints). The 8 ns route's vectorless power report estimates 3.044 W total
(0.098 W dynamic, 2.946 W static) at low confidence; it is not an activity-
based or measured board-power result. The virtual IO constraints do not prove
U250 shell timing.

The virtual XDC specifies a clock and virtual input/output delays, not U250
board pins. These synthesis reports are not placed-and-routed results, do not
prove 250 MHz operation, and do not make the accelerator deployable on a card.

## Structured sparsity, lower precision, and SCNN screen

A GPU Network Slimming experiment trained the AlexNet adaptation with a
BatchNorm gamma L1 penalty, removed 32 of 128 conv2 channels, then fine-tuned
the compact model. On the full test split, accuracy changed from 89.78% to
86.94% (-2.84 percentage points), MACs fell 15.95% (89.26M to 75.03M), and
weights fell 8.11% (1,312,704 to 1,206,208). The run used 5,000 training
examples and two epochs per phase; it is a small experiment, not a fully
converged compression result. It remains a software-only FP32 checkpoint and
has not been compiled into RTL or shown to reduce FPGA resources.

The first-pass INT8 weight screen found 90.62% validation accuracy for W6
(ideal packed weights 984,528 B) and 87.11% for W4 (656,352 B), compared with
89.45% for W8 on a 256-example sample. W6/W4 storage savings are theoretical:
the current CNN datapath and ROM format are INT8. The W4 sample lost 2.34
points; the W6 sample is too small to establish an accuracy gain.

The SCNN-style screen found only 0.1%-1.6% zero weights per layer. A simple
independence estimate combining activation and weight zeros gives 43.3% of
MAC pairs as possible skips, but the RTL has no sparse compaction or
zero-skipping mechanism. This is an opportunity estimate, not a speed, area,
or energy gain. Value-plus-index storage for the observed weight zeros is
estimated at 1.86x-2.35x dense storage before row pointers.

The Network Slimming method follows [Liu et al., ICCV 2017](https://openaccess.thecvf.com/content_ICCV_2017/papers/Liu_Learning_Efficient_Convolutional_ICCV_2017_paper.pdf).
The quantization screen is motivated by [HAQ, CVPR 2019](https://openaccess.thecvf.com/content_CVPR_2019/papers/Wang_HAQ_Hardware-Aware_Automated_Quantization_With_Mixed_Precision_CVPR_2019_paper.pdf).
The dataflow ideas are related to [Eyeriss v2](https://arxiv.org/abs/1807.07928)
and [SCNN](https://arxiv.org/abs/1708.04485).

## Transformer checkpoint experiment

The RTL was extended for a real TinyStories-260K checkpoint: 5 layers,
DIM=64, hidden=172, 8 query heads, 4 KV heads, and vocabulary 512. The source
checkpoint is 1,056,540 B. It has 260,032 unique FP32 parameters. The exported
INT8 values contain 259,328 unique weight/embedding bytes, about 75.1% smaller
than the FP32 parameter payload; the current format separately stores the
classifier table and embedding table, so its exported arrays contain 292,096
INT8 values. The compressed `weights.npz` is 306,192 B.

For token ID 1 at position 0, the FP32 software baseline predicts token 403;
the INT8 reference predicts token 1. The RTL simulation passes against the
integer reference: it returns token 1, matches the reference logits, and takes
71,682 cycles at four matvec lanes. This top-1 mismatch is a one-token result,
not a dataset accuracy result. No tokenizer or evaluation corpus was available
for perplexity. The RTL test uses a two-position maximum cache because only the
first position is exercised; the active causal context is one token.

The one-token position-zero RTL check passes for every combination below.
Each lane count was measured directly in Verilator; each INT4/INT8 cache
variant was checked against its corresponding integer reference. At this
position there are no prior cache entries, so this test does not measure the
long-context performance effect of cache precision.

| Matvec lanes | INT4 cache cycles | INT8 cache cycles | Full 512-token declared cache, INT4 / INT8 |
|---:|---:|---:|---:|
| 1 | 266,178 | 266,178 | 163,840 B / 327,680 B |
| 2 | 136,514 | 136,514 | 163,840 B / 327,680 B |
| 4 | 71,682 | 71,682 | 163,840 B / 327,680 B |

The cycle sweep is for one generated token, at position zero; it is not a
full-context token-generation benchmark. Cache storage numbers are declared
capacity calculations using the current per-query-head cache copies. Synthesis
uses a 16-token cache cap, and the constraints are an assumed 10 ns virtual
clock with no board IO or placement/routing. A Vivado synthesis run for this
configuration was attempted, but Vivado consumed roughly 14-17 GB resident
memory and ended before producing a completed synthesis report/checkpoint. No
Transformer LUT/FF/DSP/BRAM or timing result is available from that attempt.

The exporter and reference support 1-, 2-, and 4-lane weight banks and
INT8/INT4 KV caches. All three lane layouts and both cache widths pass the
position-zero RTL/reference check. The cache4 reference saturates stored values
to [-8,7]. On token ID 1, cache4 changes the INT8 model's top-five ranking but
still predicts token 1 rather than the FP32 token 403. These are functional
and cycle results, not cache-format synthesis/resource comparisons; mapped
memory use and multi-token accuracy/perplexity remain unmeasured.

### On-chip generation loop

`transformer_top` computes one forward pass per `start`, so a host had to run the
token loop itself (write the token, start, wait, read the result, feed it back).
`rtl/generate_ctrl.sv` moves that loop on chip and `rtl/transformer_generate_top.sv`
wires it to the unchanged core: the host writes the prompt buffer, programs
`prompt_len`, `max_new_tokens` and an optional EOS token, pulses `start` once, and reads
the generated token ids from an output stream or buffer. `max_new_tokens` generated
tokens take `prompt_len + max_new_tokens - 1` passes, every `start` is a fresh sequence
(the core is reset), and invalid requests are rejected without touching the core.

Simulation (Verilator) of the on-chip loop gives the same tokens and bit-identical
logits as the host-driven run (logits md5 unchanged), with a loop cost of exactly
5 cycles per pass + 2:

| Run (stories260K, every INT8 logit of every pass checked) | Passes | Core cycles | On-chip total | Loop cost |
|---|---:|---:|---:|---:|
| 64 lanes, RMSNorm 8/cycle | 24 | 122,376 | 122,498 | 122 (0.10%) |
| 64 lanes, RMSNorm 8/cycle | 129 | 793,221 | 793,868 | 647 (0.08%) |
| 4 lanes, RMSNorm 8/cycle | 24 | 1,578,696 | 1,578,818 | 122 (0.01%) |
| demo model (dim 16) | 6 | 9,636 | 9,668 | 32 (0.33%) |

Yosys estimate of the controller alone: 246 LUT / 219 FF at a 16-token context, 409 LUT /
203 FF / 1 RAMB18 at 512 tokens, no DSPs (about 0.3-0.5% of the roughly 78K-LUT design
estimate). The controller testbench (mock core, four buffer geometries, 24 injected
faults all caught) and the integrated testbench (real core, one `start` per request,
EOS, rejected requests, restart without reset) pass.

With `skip_prompt_logits` the prompt passes before the last also skip the final norm,
classifier and argmax (their output is discarded): 540 cycles saved per skipped pass at 64
lanes, 122,376 -> 120,216 core cycles for a 5-token prompt over 24 passes (1.77%) and
327,540 -> 306,480 for a 40-token prompt over 60 passes (6.43%), with identical tokens and
identical logits for the remaining passes. It is a host setting, off by default, so the
numbers above are unchanged; prompt-position logits are not available when it is on
(`docs/EFFICIENCY_GAINS.md` G10).

Row-parallel matvec (G11): `ROWS` output rows per matvec cycle (2 or 4, from weight banks
re-laid out by the packer; the same weights, not copies) cut the 64-lane core from 122,376 to
72,552 to 47,640 cycles for 24 passes (5,099 -> 3,023 -> 1,985 cycles/token), with every INT8
logit exact at 4 / 16 / 32 / 64 lanes and 1 / 2 / 4 rows and in the 129-pass run (793,221 ->
391,515). Cost (Yosys, matvec only): 4,318 -> 16,787 LUT and 72 -> 285 DSP at 4 rows, so about
90K LUT and 844 DSP for the whole design (estimate, 5% / 7% of the U250). The default is 1 row, so
all earlier numbers stand; the on-chip loop and the classifier skip work unchanged on top of it
(`docs/EFFICIENCY_GAINS.md` G11).

Prompt batching (G12): `BATCH` consecutive prompt tokens go through the matvec together (the weights are read
once and applied to all of them; attention, the norms and SiLU still run once per token, in order), and the
controller chunks the prompt when the classifier skip is on. At 64 lanes x 4 rows the 5-token request takes
42,200 core cycles instead of 47,016 (-10%), the 40-token request 90,068 instead of 134,616 (-33%), and
prompt processing alone is 2.3x to 2.4x faster; at 4 lanes a 5-token request saves 16%. Tokens and the
remaining logits are bit-exact (24 and 129 passes). Cost: linear in the batch, 66,109 LUT and 1,137 DSP for
the matvec at 4 tokens (130,905 / 2,273 at 8), against 16,787 / 285 for one token; the extra multipliers
idle during generation. `BATCH` = 1 is cycle-exact with the previous design (`docs/EFFICIENCY_GAINS.md` G12).

Not established: the host-side time saved (no host interface or board exists here), a
Vivado synthesis or timing result for the wrapper, and any clock. The controller has no
watchdog, and a request cannot continue an earlier sequence's KV cache. Details:
[`docs/EFFICIENCY_GAINS.md`](../docs/EFFICIENCY_GAINS.md) G9.

## Remaining efficiency work

1. Confirm the block-RAM hint maps feature banks to BRAM and preserves wrapper
   outputs; compare BRAM/LUTRAM use and timing against the current synthesis.
2. Find a practical post-synthesis simulation strategy for AlexNet and obtain
   activity-based power for it; the L=16 post-synthesis XSim run did not finish
   within 16:27 and produced no valid SAIF result.
3. Fix Transformer INT8 calibration/accuracy before making quality claims, then
   evaluate a real token corpus and report perplexity.
4. Get a Transformer synthesis run to finish within available memory, then
   compare lane/cache variants for area, timing, and mapped cache resources.
   Add multi-token and real-corpus checks before making quality/perplexity
   claims.
5. Implement the W4/W6 arithmetic and compressed sparse execution before
   reporting hardware savings from those screens.
6. Run place-and-route if the project needs a timing estimate beyond synthesis;
   a physical U250 is still needed for measured board power and sustained clock.
7. Put `transformer_generate_top` behind a real host interface (register window for
   the prompt buffer, request registers and output buffer), measure the per-token
   host cost it removes, and run it through Vivado synthesis.

## Result files

- `models/{mlp,lenet5,alexnet}/metrics.json` and checkpoint/export files.
- `results/sweep_{mlp,lenet5,alexnet}.json` and `results/synth_profiles_yosys.json`.
- `build/vivado_post_synth/`: MLP synthesis, post-synthesis simulation, timing,
  SAIF, and power reports.
- `build/vivado_post_synth_lenet5/` and `build/vivado_post_synth_alexnet/`:
  per-model runs as they complete.
- `reports/vivado_2026-11-02/`: retained Vivado utilization, timing, route,
  power, DRC, and SAIF reports; `reports/device_benchmark_alexnet.json` has
  the CPU/CUDA/iGPU/dGPU latency measurements.
- `build/efficiency/network_slimming/report.json` and
  `build/efficiency/alexnet_first_pass.json`.
- `build/transformer/tiny_stories/one_token_report.json`.
- `docs/EFFICIENCY_EXPERIMENTS.md` and `docs/U250_IMPLEMENTATION.md`.
