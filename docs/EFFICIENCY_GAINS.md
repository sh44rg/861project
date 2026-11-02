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
2 minutes 43 seconds without completing the 3,072-byte inference, so there is
no AlexNet post-synthesis PASS marker or SAIF power result. The behavioral
wrapper did pass for 3,072 bytes and class 3. The area/timing report comes from
the synthesized checkpoint and is still an unplaced estimate.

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

## Remaining efficiency work

1. Confirm the block-RAM hint maps feature banks to BRAM and preserves wrapper
   outputs; compare BRAM/LUTRAM use and timing against the current synthesis.
2. Find a practical post-synthesis simulation strategy for AlexNet and obtain
   activity-based power for it; the current XSim run did not finish promptly.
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
7. Put `transformer_generate_top` behind a real host interface (XDMA/AXI-Lite register
   window for the prompt buffer, the request registers and the output buffer), measure
   the per-token host cost it removes, and run it through Vivado synthesis.
8. With `ROWS` = 4 attention is the largest op (27% of cycles at 24 passes, more at longer context:
   the two query heads of a KV group run one after the other and each does a score pass and an exp
   pass). Running the heads together or fusing the passes is the next cycle reduction; per-op overhead
   (about 240 cycles per token by subtraction) and the norms follow.

## Result files

- `models/{mlp,lenet5,alexnet}/metrics.json` and checkpoint/export files.
- `results/sweep_{mlp,lenet5,alexnet}.json` and `results/synth_profiles_yosys.json`.
- `build/vivado_post_synth/`: MLP synthesis, post-synthesis simulation, timing,
  SAIF, and power reports.
- `build/vivado_post_synth_lenet5/` and `build/vivado_post_synth_alexnet/`:
  per-model runs as they complete.
- `build/efficiency/network_slimming/report.json` and
  `build/efficiency/alexnet_first_pass.json`.
- `build/transformer/tiny_stories/one_token_report.json`.
- `docs/EFFICIENCY_EXPERIMENTS.md` and `docs/U250_IMPLEMENTATION.md`.

---

# Optimisation log (final session, Nov 1-2)

Each entry states the problem, what changed, how it was measured, and the
before/after numbers. Everything below was re-verified bit-exact (RTL against
the integer golden model) unless marked otherwise. Tools: Verilator 5.054,
Icarus Verilog 13, Yosys 0.70. Simulation numbers are behavioural; there is no
Vivado or board in this environment.

## Tiny GPT

Workload: TinyStories-260K (llama2.c checkpoint: 5 layers, dim 64, 8 query / 4 KV
heads, hidden 172, vocabulary 512, trained on TinyStories). Quality is measured
on 50 TinyStories validation stories the calibration never saw (6,400 tokens,
first 128 tokens of each story), teacher-forced: **top-1 agreement** with the
FP32 model's argmax and **perplexity** of each model on the true next token.
The FP32 model is `python/llama_float.py`, which matches llama2.c's `run.c`
exactly (same greedy text on stories260K and stories15M) and
`python/llama_torch.py` (agrees to 6e-6).

### G1. Per-tensor activation calibration (accuracy, data-only)

*Problem.* The original export quantised every activation tensor with one
fixed scale (1/32), while the RTL hard-wires several scale-dependent constants:
RMSNorm output scale, softmax exponent table (exp(-d/16)), score divisor,
SiLU table (x*sigmoid(x/16)) and its >>5 shift. Those only line up for one
accidental scale choice, so the INT8 model was effectively broken: top-1
agreement 1.4%, perplexity 112 against FP32's 3.45, and generated text such as
`Once upon a time a t s shehe hhehehehe t t t ...`.

*Change* (`python/calibrate.py`, `python/export.py`, `python/fixed.py`).
1. The FP32 model runs over 100 calibration stories and records activation
   ranges per tensor and layer (residual stream, post-RoPE q/k, v, gate, up,
   SiLU product, attention scores, logits, RMSNorm output).
2. `make_plan` derives one consistent scale set. Every matrix already carries a
   per-row multiplier/shift, so per-tensor scales cost nothing in hardware: the
   residual stream has one global scale; q, k, v, up and hidden scales are per
   layer; the product sq*sk is fixed by the (global) softmax table temperature
   tau and the score divisor D, with D the largest power of two that still lets
   q and k fill their INT8 range. The SiLU table is regenerated for the
   calibrated gate scale with amplitude chosen to fill INT16, and the SiLU
   product shift is raised from 5 to 14 so the table keeps its resolution. The
   RMSNorm output scale 1/norm_scale is chosen from the normalised-activation
   range, and the logit scale from the classifier output range.
3. The only RTL change is exposing three constants as parameters
   (`NORM_SCALE`, `SCORE_DIV`, `SILU_SHIFT`; defaults reproduce the old
   hardware). The SiLU and exp tables are ROM contents (`silu.mem`,
   `exp.mem`), so they are data. The exporter, golden model (`ref_int.py`) and
   packer share one definition (`fixed.arithmetic_contract`); a legacy model.json
   without these keys behaves bit-for-bit as before (checked: the demo export is
   byte-identical).
4. Percentiles were chosen by sweeping 40 configurations on stories 1000-1015
   (development set), then evaluated once on stories 2000-2050.

*Result* (same 50 held-out stories, 6,400 tokens):

| Export | Top-1 agreement with FP32 | Perplexity | Sample text |
|---|---:|---:|---|
| FP32 (reference) | 100% | 3.453 | `Once upon a time, there was a little girl named Lily. She loved to play outside in the park.` |
| Original single-scale INT8 | 1.4% | 112.3 | gibberish |
| Calibrated, percentile 99.99 everywhere | 80.9% | 4.278 | - |
| **Calibrated, tuned (res 98.5 / act 99.9 / score 99 / norm 99.9)** | **90.0%** | **3.664** | `Once upon a time, there was a little girl named Lily. She loved to play with her toys and her toys. One day, Lily's mommy told her they were going to the park...` |

Sweep findings (development set, perplexity): clipping the rare residual
outliers beats covering them (residual percentile 100: 7.2; 99.99: 4.2;
99.9: 3.5; 98.5: 3.39); score percentile and logit mode (all vs top-1 range)
made no measurable difference. Remaining gap to FP32 (+6% perplexity) comes
from INT8 activations and the integer RMSNorm/softmax/SiLU approximations.
Result file: `results/gpt_quality_stories260k.json`.

*Limits.* One checkpoint; perplexity over the first 128 tokens of each story;
the INT8 model still diverges from FP32 greedy text after ~16-20 tokens.

### G2. Wider matvec lanes with zero-padded rows (cycles)

*Problem.* `transformer_top` supported only 1-4 lanes and required both model
widths (64 and the FFN width 172) to divide the lane count; 172 = 4 x 43 allows
nothing wider than 4.

*Change.* `matvec_stream` now computes `ceil(in_dim / LANES)` chunks per row and
masks the lanes past `in_dim` in the last chunk; `pack_transformer.py` zero-pads
each row to a whole number of chunks; `transformer_top` generates one weight ROM
per lane from `W_PREFIX` (any lane count up to 64) instead of four hard-wired
arrays. New unit tests run `matvec_stream` with `IN_DIM` = 5, 6, 7 on 4 lanes.

*Measured* (24 forward passes of the calibrated stories260K model: prompt of 5
tokens plus 19 generated; every INT8 logit vector of every step compared with
the golden model, identical logits for all lane counts):

| Lanes | Cycles (24 tokens) | Cycles / token | Speed-up vs 1 lane | vs 4 lanes |
|---:|---:|---:|---:|---:|
| 1 | 6,410,352 | 267,098 | 1.0x | - |
| 2 | 3,298,416 | 137,434 | 1.9x | - |
| 4 | 1,742,448 | 72,602 | 3.7x | 1.0x |
| 8 | 968,304 | 40,346 | 6.6x | 1.8x |
| 16 | 577,392 | 24,058 | 11.1x | 3.0x |
| 32 | 385,776 | 16,074 | 16.6x | 4.5x |
| 64 | 286,128 | 11,922 | 22.4x | 6.1x |

Scaling is sub-linear because only the multiply-accumulate phase shrinks. The
per-op profile at 32 lanes (`--profile`, per 24 tokens) shows the rest:
up/gate 25.7%, QKV+RoPE 21.6%, down 17.5%, attention 12.8%, three RMSNorms
9%, classifier 6.8%, out-projection 6.2%. From the control flow, an estimated
3,100 cycles per token (620 per layer) are spent copying each input vector into
the matvec engine one element per cycle. These are the targets of G3 and G4.

### G3-G5. Removing control overhead: zero-copy operands, parallel attention, folded RoPE

The G2 profile showed that, as lanes grow, the matvec arithmetic stops
dominating and the surrounding control does. Three changes, each measured
bit-exact against the golden logits (same 24-token run, 7 lane counts, all
producing the identical `logits_all.mem`, md5 9858a33e...):

* **G3 Zero-copy operands (ours).** The sequencer used to copy every matvec
  input vector, and every RMSNorm input, into the unit's private register file
  one element per cycle (`DIM`/`HIDDEN` cycles per matvec, ~620 per layer).
  `matvec_stream` and `rmsnorm_unit` now have an `EXTERNAL_X` mode that reads
  the producer's buffer combinationally (the buffers are not written while the
  unit is busy), so the copy loop and the private `x_mem` disappear.
  (64 lanes: 286,128 -> 201,840 cycles for G3 alone.)
* **G4 Parallel attention across KV heads (ours; motivated by the plan's
  "parallel attention" item).** One `attention_unit` per (layer, KV head)
  already existed, but the sequencer ran them one KV head at a time, reloading
  K, V and Q through a one-element-per-cycle port. Now K/V are written to all
  KV-head caches of the layer at once, the Q of query-head `q_local` is loaded
  into every group simultaneously, and the groups run concurrently; the
  sequencer waits for all of them. Attention cycles per 24 tokens:
  49,440 -> 12,720 (3.9x; 4 KV heads).
* **G5 RoPE folded into the QKV output stream (ours).** The old flow stored
  Q/K, then loaded each of 12 heads into `rope_stream`, rotated, and stored
  back (~250 cycles/layer). Now the even element of each pair is kept and the
  odd element completes the rotation as the matvec emits it, with the same
  Q1.14 symmetric-round arithmetic and the cos/sin read straight from the
  position table. `rope_stream` is no longer instantiated. QKV+RoPE cycles at
  64 lanes: 45,240 -> 17,280 (2.6x).

**Cumulative result** (calibrated stories260K, 24 forward passes, every INT8
logit of every step checked; cycles are behavioural-simulation counts):

| Lanes | Baseline (G2) | After G3+G4+G5 | Gain | Cycles / token | Speed-up vs 1-lane baseline |
|---:|---:|---:|---:|---:|---:|
| 1 | 6,410,352 | 6,261,384 | 1.02x | 260,891 | 1.0x |
| 2 | 3,298,416 | 3,149,448 | 1.05x | 131,227 | 2.0x |
| 4 | 1,742,448 | 1,593,480 | 1.09x | 66,395 | 3.9x |
| 8 | 968,304 | 819,336 | 1.18x | 34,139 | 7.8x |
| 16 | 577,392 | 428,424 | 1.35x | 17,851 | 14.4x |
| 32 | 385,776 | 236,808 | 1.63x | 9,867 | 26.4x |
| 64 | 286,128 | 137,160 | **2.09x** | 5,715 | **46.8x** |

Against the original 4-lane design (72,602 cycles/token), the 64-lane design
needs 5,715 cycles/token: 12.7x fewer. At an assumed 250 MHz that would be
about 44K tokens/s per sequence; the clock is an assumption (see
`reports/validation_status.md`), not a measurement. At 64 lanes the remaining
time is up/gate (31%), down (18%), QKV (13%), RMSNorms (14%), attention (9%),
classifier (9%), out-projection (6%); the matvec engine now produces one
output row per cycle, so the next step would be output-channel parallelism.

### G6. Tiny GPT resource estimate by per-module synthesis (Yosys 0.70, xcup)

The brief allows module-level synthesis plus extrapolation. `make gpt-synth`
(`python3 python/synth.py --gpt`) synthesises each GPT block out of context
(stories260K geometry: dim 64, hidden 172, vocabulary 512, head dim 8). To make
this possible the per-lane buses of `matvec_stream` and `rmsnorm_unit` were
changed from unpacked arrays to packed vectors and the elaboration-time `$fatal`
checks are skipped under `SYNTHESIS`; the simulation results were re-run after
the change (identical logits). Raw data: `results/synth_gpt_yosys.json`.

| Module | Parameters | LUT | FF | DSP48E2 |
|---|---|---:|---:|---:|
| matvec_stream | 1 lane | 1,126 | 185 | 9 |
| matvec_stream | 4 lanes | 1,351 | 198 | 12 |
| matvec_stream | 16 lanes | 2,071 | 196 | 24 |
| matvec_stream | 32 lanes | 2,903 | 195 | 40 |
| matvec_stream | 64 lanes | 4,318 | 194 | 72 |
| matvec_stream (G11) | 64 lanes x 2 rows | 8,476 | 264 | 143 |
| matvec_stream (G11) | 64 lanes x 4 rows | 16,787 | 406 | 285 |
| matvec_stream (G12) | 64 lanes x 4 rows x 4 tokens | 66,109 | 1,270 | 1,137 |
| matvec_stream (G12) | 64 lanes x 4 rows x 8 tokens | 130,905 | 2,422 | 2,273 |
| rmsnorm_unit | dim 64 | 2,385 | 23 | 79 |
| attention_unit | context 16 | 3,546 | 397 | 24 |
| attention_unit | context 32 | 9,026 | 2,704 | 40 |
| attention_unit | context 64 | 14,288 | 5,267 | 72 |
| argmax_unit | 16-bit index | 60 | 51 | 0 |
| argmax_unit (G11) | 16-bit index, 4 values per cycle | 139 | 51 | 0 |
| op_sequencer | 5 layers | 25 | 16 | 0 |
| generate_ctrl (G9, G10) | context 16, prompt buffer 16 | 251 | 219 | 0 |
| generate_ctrl (G12) | context 16, prompt buffer 16, batch 8 | 598 | 459 | 0 |
| generate_ctrl (G9, G10) | context 512, prompt buffer 512 (1 RAMB18) | 416 | 203 | 0 |

*Scaling.* The matvec engine is linear in lanes (about +50 LUT and +1 DSP per
lane after a ~1.1K-LUT base, which is the 64-bit accumulator and requantiser).
Attention is not: its K/V caches are register arrays with combinational
all-position reads, so cost grows with context length (the 16 -> 32 jump is the
caches turning into flip-flops). It is instantiated once per (layer, KV head),
20 times.

*Full-design extrapolation (64 lanes, context 16, excluding transformer_top
glue, buffers and memories):* matvec 4.3K + RMSNorm 2.4K + 20 x attention 3.5K
(= 70.9K) + argmax/sequencer 0.1K = **about 78K LUT, 631 DSP**
(480 attention + 72 matvec + 79 RMSNorm), i.e. under 5% of the
U250's LUTs and 5% of its DSPs. Memories (from byte counts, not synthesis):
weight banks 4,152 words x 64 lanes = 265,728 B (2.5% zero padding over 259,328
B), embedding 32,768 B (a separate copy of the classifier rows, so 65 KB could
be saved by sharing), KV cache 163,840 B at the full 512-token context in INT8.

*With row-parallel matvec (G11, `ROWS` = 4)* the matvec grows from 4.3K to 16.8K LUT and from
72 to 285 DSP, so the same extrapolation gives **about 90K LUT and 844 DSP** (5.2% of the U250's
LUTs, 6.9% of its DSPs), still excluding glue, buffers and memories. The matvec_stream rows above
were resynthesised after its G11 rewrite and moved by at most 20 LUT (no change in FF or DSP).

*Limitation.* The register-based attention cache does not scale to a 512-token
context (about 41K flip-flops per unit by extrapolating the 32- and 64-token
points, x 20 units). A real build needs the caches in BRAM/URAM with registered
reads, which in turn serialises the score loop; that redesign is not done.
Vivado has not been run on any GPT module in this environment; these are Yosys
estimates only.

### G7. stories15M through the same flow (Python integer reference only)

`checkpoints/stories15M.bin` (6 layers, dim 288, hidden 768, 6 heads, vocabulary
32,000) runs through the identical calibrate -> export -> integer-reference
path (`results/gpt_quality_stories15m.json`; 12 held-out stories, 1,152
tokens): **63.3% top-1 agreement with FP32, perplexity 6.53 vs FP32 2.61**.
Development sweeps showed the residual stream of this model has much heavier
outliers than the 260K model: with the 260K percentiles the perplexity was
25.9; with no residual clipping it collapses (> 10,000); the best setting
found was residual percentile 96 / activation 99.9. This is weaker than the
260K result (+150% perplexity) and is the cost of the hardware contract's
single global residual scale and gain-free RMSNorm; per-channel residual
scales or an INT16 residual would be the next step. The RTL was **not** run on
stories15M (its 9.2 MB embedding table and 32,000-row classifier make
behavioural simulation impractical here); it is a reference-model result only.

### C1. INT8 DSP packing in the CNN MAC array (resources, ours-adapted)

*Idea* (Xilinx WP486, "Deep learning with INT8 optimization on Xilinx
devices"). The P output channels of a MAC group share each activation, so two
adjacent channels can share one multiplier: `a*(wa + wb*2^18)` is a single
27x18 product (one DSP48E2) holding `a*wa` in the low bits and `a*wb` above it.
The low product is the sign-extended low 16 bits; the high product is the upper
16 bits plus the borrow bit when the low product is negative.

*Verification.* `mac_engine` has a `PACK` parameter (default 1; `PACK=0` is the
previous design). The identity was checked exhaustively over all 16.7 million
(activation, wa, wb) INT8 triples (`tests/test_gpt_flow.py`), and the RTL was
re-run bit-exact: 120/120 random layer shapes (including odd P, where the last
channel is unpaired), LeNet-5 40/40, AlexNet 20/20.

*Resources* (Yosys 0.70, `results/synth_pack_yosys.json`; note these use a newer
Yosys than the older table in RESULTS.md, so compare PACK=0 with PACK=1 within
this table only):

| L x P | DSP PACK=0 | DSP PACK=1 | LUT PACK=0 | LUT PACK=1 | CARRY PACK=0 | CARRY PACK=1 |
|---|---:|---:|---:|---:|---:|---:|
| 32 x 8 | 288 | 160 (-44%) | 17,707 | 18,908 (+6.8%) | 1,299 | 2,073 |
| 32 x 16 | 576 | 320 (-44%) | 33,144 | 35,472 (+7.0%) | 2,047 | 3,574 |
| 32 x 32 | 1,152 | 640 (-44%) | 64,011 | 68,721 (+7.4%) | 3,519 | 6,588 |

Cycle counts are unchanged (same schedule). The trade is 512 fewer DSPs against
about 4.7K more LUTs at 32 x 32 (the product splitting and borrow correction).
The default AlexNet 32 x 32 design drops from 1,152 to 640 DSP48E2 (40.9% to
about 22% of one SLR's 2,877). Not measured: Vivado's own DSP inference and
timing for the packed multiplier (this environment has Yosys only).

### G8. RMSNorm with several elements per cycle (cycles, small area cost)

*Problem.* After G3-G5 the three RMSNorms per layer were 14% of 64-lane cycles:
the unit divided one element per cycle, so each took `DIM` (64) cycles.

*Change.* `rmsnorm_unit` has an `OPC` parameter: OPC divide-and-saturate lanes
run in parallel and write OPC elements of the normalised vector per cycle
(`out_vec`; `out_index`/`out_data` keep the old single-element meaning, so the
original unit test is unchanged and passes). `transformer_top` takes `RMS_OPC`
(default 1; the simulation flow defaults to 8).

*Measured* (stories260K, 24 forward passes, 64 lanes, identical logits
md5 9858a33e... for every OPC, every logit of every step checked):

| OPC | Cycles (24 tokens) | vs OPC=1 | RMSNorm LUT (Yosys 0.70) | FF |
|---:|---:|---:|---:|---:|
| 1 | 137,160 | - | 2,385 | 23 |
| 2 | 128,712 | -6.2% | - | - |
| 8 | **122,376** | **-10.8%** | 3,955 (+1,570) | 75 |
| 16 | 121,320 | -11.5% | 5,645 (+3,260) | 137 |
| 64 | 120,528 | -12.1% | - | - |

OPC=8 is the knee: nearly all of the gain for under 1.6K extra LUTs. At 4 lanes
the gain is 1.0% (1,593,480 -> 1,578,696), because the matvec dominates there.
**Final GPT figures:** 64 lanes, OPC 8: 122,376 cycles / 24 tokens = **5,099
cycles/token, 14.2x fewer than the original 4-lane design (72,602)**.

### G9. On-chip generation loop (host interaction, tiny area cost)

*Problem.* `transformer_top` does one forward pass per `start`. The host had to run
the token loop itself: write `token_id`, pulse `start`, wait for `done`, read
`next_token`, and then feed back either the next prompt token or the generated one.
That is typically three or four host-visible transactions (token and start writes,
a wait for done, a result read) per forward pass, for every pass of the prompt and of
the generation. The core finishes a token in 5,099 cycles
(about 20-51 us at 250-100 MHz, all clocks assumed). A host round trip per token, which
over PCIe typically costs microseconds to tens of microseconds (a general figure, not
measured here), can therefore be comparable to the compute time it waits for. The
host-side cost is **not measured** here (there is no host interface or board in this
project); what is measured is the cost of removing it.

*Change.* A controller around the unchanged core (`rtl/generate_ctrl.sv`, wired to
`transformer_top` by `rtl/transformer_generate_top.sv`):

* a prompt buffer (written through `prompt_we` / `prompt_addr` / `prompt_data`, ignored
  while busy), `prompt_len`, `max_new_tokens` and an optional EOS token, all sampled on a
  single `start` pulse (a `start` while busy is ignored); `skip_prompt_logits` (G10) is
  sampled there too;
* the loop itself: pass k feeds `prompt[k]` for k < `prompt_len`, then the previous
  output; outputs before the last prompt token are discarded; **`max_new_tokens`
  generated tokens take `prompt_len + max_new_tokens - 1` passes** (the last token is
  never fed back; `IntegerTransformer.generate` feeds it once more, with identical
  tokens);
* every `start` is a fresh sequence: the controller resets the core for two cycles
  (position 0, empty KV cache) instead of relying on the host to do it;
* generated tokens appear on a `gen_valid` / `gen_index` / `gen_token` stream and in an
  output buffer (`out_rd_addr` / `out_rd_data`), with `gen_count`, a `done` pulse, and
  `total_cycles`;
* optional stop after the first generated token equal to `eos_token` (included in the
  output);
* rejected requests (`error` + `done`, core untouched): `prompt_len = 0`,
  `max_new_tokens = 0`, `prompt_len` larger than the buffer, or more than `SEQ` passes;
  a prompt token >= `VOCAB` stops the run at that pass with `error`.

`transformer_top` is not modified, so every earlier result (cycle counts, logits md5
9858a33e...) still stands. The controller has no watchdog, and the prompt is loaded
through a plain write port rather than the valid/ready stream sketched in the plan.

*Verification.*

* `tb/tb_generate_ctrl.sv` runs the controller against a mock core (variable latency and
  busy-hold time, a next-token function that depends on position, so a missing restart or
  wrong token shows) for four buffer geometries (power-of-two, non-power-of-two, degenerate
  1-entry, small vocabulary): about 315 runs each, directed (limits, EOS on and off,
  rejected requests, vocabulary boundary, mid-run reset, `start` and prompt writes while
  busy) plus 300 random. A host-side reference predicts every token, the pass count and the
  fed token of every pass. **All 24 injected controller faults were caught** (for example no
  restart, an off-by-one on the first generated token, prompt writes accepted while busy,
  EOS ignoring its enable, `max_new_tokens` or the context limit off by one, a stale
  fed-back token, a one-cycle core reset). The first version of this bench let two of them
  through (an off-by-one on the vocabulary check, and the two-cycle core reset); both
  checks were added.
* `tb/tb_transformer_generate.sv` drives the real core through the new top level with one
  `start` per request and checks every streamed token, the output buffer, `gen_count`, the
  number of passes the core ran, and every INT8 logit of every pass against the packed
  golden vectors: the full request, the same request again without a reset, one token only,
  an EOS stop, three rejected requests (the core must see no pass), an out-of-vocabulary
  prompt token, and a start plus prompt writes while busy. It also requires the loop cost
  to equal exactly `5 * passes + 2` cycles. This bench catches 19 of the same 24 faults;
  the other five need a core that holds `busy` longer or resets in one cycle, or request
  sizes the demo golden data does not reach, and are covered by the mock-core bench.
* `python/transformer_sim.py --on-chip-loop` runs the same bench for a real export
  (`make gpt-test-onchip`); `tests/test_generate_flow.py` runs both benches from the Python
  suite (70 tests in total with G10 to G12).

*Measured* (stories260K, prompt 1,403,407,261,378, every INT8 logit of every pass checked;
Verilator; the logits are bit-identical to the host-driven run in every row):

| Run | Passes | Core cycles | On-chip total | Loop cost | Share |
|---|---:|---:|---:|---:|---:|
| 64 lanes, RMS OPC 8 | 24 | 122,376 | 122,498 | 122 | 0.10% |
| 64 lanes, RMS OPC 8 | 129 | 793,221 | 793,868 | 647 | 0.08% |
| 4 lanes, RMS OPC 8 | 24 | 1,578,696 | 1,578,818 | 122 | 0.01% |
| demo model (dim 16), OPC 1 | 6 | 9,636 | 9,668 | 32 | 0.33% |

The loop costs exactly 5 cycles per forward pass plus 2 for the whole request, whatever
the core does: 5,099 -> 5,104 cycles/token at 64 lanes. Early stops behave as specified:
`max_new_tokens = 1` runs 5 passes in 24,572 cycles, and an EOS on the third generated token
runs 7 passes in 34,540 cycles (64 lanes; both include the same 5 * passes + 2). The
129-pass run reaches position 128, as the earlier host-driven run did.

*Area* (Yosys 0.70, out of context, `generate_ctrl` only): context 16 with a 16-entry
prompt buffer **246 LUT, 219 FF, 0 DSP**; the full 512-token context with 512-entry
buffers **409 LUT, 203 FF, 0 DSP, 1 RAMB18** (the rest as LUTRAM). Against the roughly
78K-LUT design estimate that is 0.3-0.5%. The whole wrapper has not been synthesised: the
Yosys flow here is per module and out of context, and Vivado is not available
(`scripts/vivado_transformer_synth.tcl` now accepts `transformer_generate_top` as its
sixth argument; it has not been run).

*What this does and does not show.* It shows the loop is functionally exact and costs 0.1%
of the cycles. It does not show a measured end-to-end speed-up: the benefit is the
removed host round trips per token (and the host being free during the request), which
needs a host interface to measure. Each request starts a fresh sequence, so a
multi-turn chat that keeps its KV cache across requests is not supported.

### G10. Skipping the classifier on prompt passes (cycles, single-turn requests)

*Problem.* In a request the output of every prompt pass except the last is thrown
away, yet the core still runs the final RMSNorm, the 512-row classifier and the argmax
for it. Profile at 64 lanes (24 passes): classifier 12,504 cycles (10.2%), final norm 360,
argmax 188, about 540 cycles per pass (measured below as the actual saving).

*Change.* `transformer_top` has a new `skip_head` input, sampled on `start` with the token.
`op_sequencer` (new `skip_head` input, sampled on its `start`) ends the pass right after
the last layer's down projection, so the layers and the KV cache are exactly as before;
only the final norm, classifier and argmax are left out. A skipped pass produces no
logits, leaves `next_token` unchanged and keeps `token_valid` low; `position` still
advances. `generate_ctrl` has a `skip_prompt_logits` input (sampled on `start`, like
`eos_enable`): when set it marks every prompt pass except the last (`pass < prompt_len - 1`),
and never a generating pass. With the input at 0, which is the default of every earlier
test and flow, the core behaves exactly as before (122,376 cycles, logits md5 9858a33e...).

*Measured* (Verilator; tokens identical and every remaining logit of the last prompt pass and of
every generated pass exact; skipped passes stream no logits):

| Run | Prompt passes skipped | Saved per pass | Core cycles | With skip | Saving |
|---|---:|---:|---:|---:|---:|
| 64 lanes, 5-token prompt, 24 passes | 4 | 540 | 122,376 | 120,216 | 1.77% |
| 64 lanes, 5-token prompt, 129 passes | 4 | 540 | 793,221 | 791,061 | 0.27% |
| 64 lanes, 40-token prompt, 60 passes | 39 | 540 | 327,540 | 306,480 | 6.43% |
| 4 lanes, 5-token prompt, 24 passes | 4 | 8,220 | 1,578,696 | 1,545,816 | 2.08% |
| demo model (dim 16), 3-token prompt, 6 passes | 2 | 164 | 9,636 | 9,308 | 3.40% |

The saving per pass is the same at every position (norm + classifier + argmax do not depend
on the context), so it grows linearly with the prompt: it matters for long prompts and short
generations and is small for the usual 5-token prompt. The classifier is 512 rows times
`ceil(64 / lanes)` chunks, which is why 4 lanes save 8,220 per pass.

*Verification.* `tb_op_sequencer` runs a full and a skip pass (17 and 14 operations).
`tb_generate_ctrl` makes the mock core check `skip_head` on every pass and answer skipped passes
with a poisoned token, over the same geometries, directed and random runs.
`tb_transformer_generate` repeats the requests with skipping (full, restart with a start and
prompt writes while busy, one token, EOS stop), checks the number of logit vectors, the
golden logits of the remaining passes, `token_valid` on every pass and that the saving per
skipped pass is a positive constant. The first request after power-up is a skip request: the
KV caches are not cleared by a core reset, so a later request can find the values an earlier one
wrote, and an injected fault that skipped the last layer survived until this was added. Twelve
injected skip faults (flag set on a generating pass or on the last prompt pass, never set,
ignoring the enable, live instead of latched input, sequencer ignoring the flag, ending one
layer early, `busy` left high, `token_valid` always high, flag not latched in the core) are all
caught; the 24 earlier controller faults are still caught by the unit bench (19 by the integrated one).

*Area.* One flip-flop more in the sequencer (25 LUT / 16 FF, was 26 / 15), one in the core, two in the controller (245 -> 246 LUT, 217 -> 219 FF at context 16; see the G6 table). The other module rows did not change when the synthesis was rerun.

*Limits.* Prompt-position logits no longer exist when it is enabled, so anything that needs them
(scoring a prompt, perplexity over the prompt) must leave it off. It is a host setting, off by
default.

### G11. Row-parallel matvec (cycles; more multipliers)

*Problem.* After G1-G10 the five matvec ops (QKV, out-projection, up/gate, down, classifier)
were 86% of all cycles at 64 lanes. The engine produced one output row per `ceil(in_dim / LANES)`
cycles and the weight banks were read one row at a time (4,152 row-chunks per token), so the only
way to go faster was more lanes, and lanes beyond the model width (`DIM` = 64) sit idle.

*Change.* `matvec_stream` has a `ROWS` parameter and computes `ROWS` output rows at once:
`LANES x ROWS` multipliers, `ROWS` accumulators and `ROWS` requantisers. Rows are processed in
groups; group g takes `ceil(in_dim / LANES)` cycles and presents rows g*ROWS ... g*ROWS+ROWS-1
together on `out_vec` (`out_index` is the first row, `out_data` is slot 0). The same x chunk feeds
every slot.

* **Weight layout (no duplication).** Bank `s * LANES + l` holds lane l of the rows with
  `row % ROWS == s`: word `g * chunks + c` is `weight[g*ROWS + s][c*LANES + l]`. All banks use one
  common word address, each bank is `ROWS` times shallower, and the total weight bytes are
  unchanged. `pack_transformer.py --rows R` writes it (file count = lanes x R, round-trip checked
  for every matrix); with R = 1 it is the original layout.
* **Coefficients** (multiplier, shift) are read `ROWS` at a time, one address per slot.
* **Consumers.** Whole groups are written to the Q/K/V/projection/gate/up buffers. RoPE rotates the
  (even, odd) pairs of a group together with the formula of the single-row path (a group always
  holds whole pairs because `ROWS` is even). `argmax_unit` has a `WIDTH` parameter and reduces
  `WIDTH` values per cycle (lowest index wins ties, as before). The logit debug port carries a
  `logit_vec` of `ROWS` logits per valid cycle (`logit_data` is slot 0).
* **Constraint.** `ROWS` must be 1 or even and divide every output dimension (64, 32, 172, 512), so
  1, 2 or 4 for stories260K (172 = 4 x 43). `transformer_top`, `matvec_stream` and the packer check it.
* **Default** `ROWS = 1` is bit-exact with the old design and the old port shapes.

*Measured* (stories260K, 24 passes, 5-token prompt, Verilator, every INT8 logit exact in every
cell; logits md5 9858a33e... as before):

| Lanes | ROWS 1 | ROWS 2 | ROWS 4 |
|---:|---:|---:|---:|
| 4 | 1,578,696 | 800,712 | 411,720 |
| 16 | 413,640 | 218,184 | 120,456 |
| 32 | 222,024 | 122,376 | 72,552 |
| 64 | 122,376 | 72,552 | **47,640** |

At 64 lanes that is 5,099 -> 3,023 -> **1,985 cycles/token** (1.69x and 2.57x; 36.6x fewer than the
original 4-lane design's 72,602). The speedup is below `ROWS` because only the matvec ops shrink
(105,504 -> 30,768 cycles, 3.4x); the profile at `ROWS` = 4 is attention 12,720 (27%), up/gate 11,880
(25%), down 6,840 (14%), QKV 5,760 (12%), norms 3,963 (8%), classifier 3,288 (7%), out-projection
3,000 (6%), argmax 188. Attention is now the largest op and its cost grows with context: the
129-pass run (position 128) takes 391,515 core cycles instead of 793,221 (2.03x).

Rows and lanes trade one for the other at equal multiplier count: 32 lanes x 2 rows (64
multipliers) equals 64 lanes x 1 row exactly (122,376), and 32 x 4 equals 64 x 2 (72,552); 16 x 4 is
1.6% better than 64 x 1 because it wastes less on the zero-padded 172-wide down projection. Rows are
what lets the design use more than 64 multipliers per pass, since lanes beyond the model width idle.

The other mechanisms still work with it: the on-chip loop adds the same 5 cycles per pass + 2 (47,762
vs 47,640 cycles for 24 passes), and `skip_prompt_logits` saves 156 cycles per skipped pass (the
classifier is 4x faster): 47,640 -> 47,016 for a 5-token prompt.

*Area* (Yosys 0.70, out of context, MAX_IN 172, MAX_OUT 512, 64 lanes): matvec_stream 4,318 LUT / 194 FF /
72 DSP at 1 row, 8,476 / 264 / 143 at 2, **16,787 / 406 / 285 at 4**; `argmax_unit` 60 -> 139 LUT at 4
values per cycle. The weights are re-banked, not copied: 256 banks instead of 64, each a quarter as
deep, so the total weight memory is unchanged (BRAM mapping not measured; a quarter-deep bank still
needs at least one BRAM18, so the BRAM count is expected to stay in the same range).

*Verification.* `tb_matvec_rows` runs a `ROWS = 1` engine (standard layout) and a `ROWS = R` engine
(banked layout) on the same random INT8 data for six lane/row/shape combinations, two matrices at
different base addresses each, including extreme values: every row identical, `out_index` and
`out_data` consistent, and busy time exactly `OUT_DIM/R * chunks`. `tb_argmax_vec` checks widths 1, 2,
4, 8 against a first-maximum reference on 400 random streams each (many ties, all-equal vectors,
gaps). The full model passes at every lanes x rows cell above; the demo model at rows 1, 2, 4 in the
host loop and the on-chip loop; `gpt_demo.py --rows 4` (FP32 vs INT8 golden vs RTL, layer dumps)
matches bit for bit. Nineteen injected faults (output slots reversed, same coefficient for all
slots, wrong `out_index`, group count off by one, every slot reading bank 0, wrong word stride,
accumulator not cleared, argmax tie rule and index, RoPE pair index, wrong V write index, wrong
bank base or classifier base, wrong argmax last-group index, stale `logit_vec`, RoPE skipped on
Q) were run: 18 were caught. The survivor, swapping the even/odd outputs of every RoPE pair, is an
equivalent mutant: the same permutation is applied to Q and K, so every q.k product is unchanged and
no output can differ.

*Limits.* `ROWS` is capped at 4 for stories260K by the 172-wide FFN (8 would need zero-padded rows and
an output mask, which is not implemented). The coefficient and RoPE tables are read through several
combinational ports, which a synthesis tool must replicate or bank; this was not synthesised as a
whole design, and no timing exists (the wider argmax reduction and the ROWS parallel 64x32-bit
requantisers are new combinational load). Attention, the norms and the per-op overhead are unchanged
and are now over half of the cycles.

### G12. Prompt batching (cycles for the prompt; many more multipliers)

*Problem.* A single-turn request spends its first `prompt_len` passes on tokens whose output is
discarded. Generated tokens are sequential, but the prompt tokens are all known up front, so they can
share work. With G11 the 5-token prompt of the 24-pass request is still 8,351 of 47,016 core cycles
(18%), and a 40-token prompt is 79,716 of 134,616 (59%).

*Change.* `transformer_top` has a `BATCH` parameter: one `start` carries `batch_n` (1..BATCH)
consecutive tokens (`token_id` is now `BATCH*16` bits wide, new `batch_n` input) through every layer
together. `matvec_stream` has a matching `TOKENS` parameter: the weights, their addresses and the
coefficients are shared, while every token has its own operand stream, its own `ROWS` accumulators and
requantisers and its own results, so the matvec ops take the time of one token. Everything else stays
shared and runs token by token, in order: RMSNorm on the single unit, attention (token t writes its K/V
and then queries a context that includes tokens 0..t, so the result is exactly causal), SiLU on the
existing 172 units. RoPE uses each token's own position. The residual add is parallel. The head works
on the last token of the batch only. `BATCH` = 1 is cycle-exact with the old core (9,636 / 5,376 /
3,456 cycles on the demo, 122,376 / 47,640 on stories260K) and adds no logic.

`generate_ctrl` (new `BATCH` parameter) turns the prompt into chunks of up to `BATCH` tokens when the
host sets `skip_prompt_logits`: only the chunk that ends with prompt token `prompt_len - 1` keeps the head,
and it emits the first generated token; generated tokens still go one per start. Prompt words are read
through `BATCH` ports at once, so there are no extra controller cycles. Without `skip_prompt_logits`, or at
`BATCH` = 1, nothing changes. The loop cost is 5 cycles per core start + 2 (starts, not tokens).
Constraints: `BATCH` > 1 needs `ROWS` >= 2 (the single-row RoPE path is not batched), 1 <= `BATCH` <= 255.

*Measured* (stories260K, 64 lanes, `ROWS` = 4, Verilator, every logit that exists exact; core cycles):

| Request | BATCH 1 (G10) | BATCH 4 | BATCH 5 | BATCH 8 | BATCH 16 |
|---|---:|---:|---:|---:|---:|
| 5-token prompt, 24 passes | 47,016 | 43,404 | **42,200** | | |
| 5-token prompt, 129 passes | 391,515 (no skip) | | 386,075 | | |
| 40-token prompt, 60 passes | 134,616 | | | 92,476 | **90,068** |
| prompt + first token only, 5-token | 8,351 | | 3,535 | | |
| prompt + first token only, 40-token | 79,716 | | | 37,576 | 35,168 |

That is 10.2% off the 5-token request (11.4% against no skipping at all), 33% off the 40-token request, and
2.4x to 2.3x faster prompt processing. At 4 lanes, where the matvec dominates, a 5-token prompt saves 16%
(411,720 -> 345,600; prompt + first token 76,521 -> 18,705). Gains flatten because attention, the norms and the
per-op overhead stay sequential per token: the 40-token prompt costs about 880 cycles per token at `BATCH` 16
against 1,993 unbatched.

*Area* (Yosys 0.70, matvec_stream only, 64 lanes, 4 rows): 16,787 LUT / 406 FF / 285 DSP for one token,
**66,109 / 1,270 / 1,137 at 4 tokens and 130,905 / 2,422 / 2,273 at 8**: linear in `TOKENS`, because every
token needs its own multipliers and requantisers. That puts the whole design at roughly 140K LUT and 1,700
DSP at `BATCH` 4 (8% of the LUTs, 14% of the DSPs of a U250) and 204K LUT and 2,830 DSP at 8 (estimates,
excluding glue and memories). The extra multipliers only work while the prompt is processed; generation
uses one token slot. `generate_ctrl` grows from 246 to 251 LUT at `BATCH` 1 and is 598 LUT / 459 FF at 8. No
extra weight banks or read ports are needed (that is the difference from `ROWS`).

*Verification.* `tb_matvec_rows` runs the batched engine against the single-row engine once per token on
random data (seven lane/row/token combinations, busy time exactly independent of the token count).
`tb_generate_ctrl` models batched starts in its mock core (chunk size, token ids, skip flag, position
advance by the chunk) over nine buffer geometries including `BATCH` larger than the prompt, with prompt lengths
at every chunk boundary and bad tokens in the first and a later chunk. `tb_transformer_generate` checks every
token and every logit of a batched request, the expected number of core starts and the `5 * starts + 2` loop
cost; the first request after power-up is a batched skip request so no stale KV cache can hide a missing write.
Demo model: prompts of 1, 2, 3, 8, 9, 13 and 15 tokens at `BATCH` 2 to 16 and `ROWS` 2 or 4; the real model at 4
and 64 lanes, 24 and 129 passes (position 128) and a 40-token prompt. Thirty injected faults (wrong chunk size,
batching without the skip flag, wrong head flag, position advancing by one, same RoPE position, K/V written at the
wrong position, wrong context length, Q/K/attention/SiLU/residual/V working on token 0 only, wrong final-norm
token, tokens sharing operands or coefficients, ...) were all caught; one of them is only caught by a prompt
whose last chunk has more than one token, so both prompt shapes are in `make test-transformer`.

*Limits.* Attention, the norms and the SiLU are not batched, so the gain is bounded; a shorter prompt gains
little (1.8% at 5 tokens with G10 alone, 10% with batching). Sharing the requantisers between tokens would cut
the area but is not done. No Vivado or timing for the wide datapath; a 2,000-multiplier array may not close at
the same clock. Batching implies skipping the prompt logits (only the last prompt token has any), so scoring a
prompt needs it off.

### C2. Choosing the array size per model (analysis of the existing sweeps)

No RTL change: the compiler/RTL already accept any L x P, so each workload can
use the array that suits it. The figure of merit is cycles x multipliers
(area-time product; lower is better), from `results/sweep_*.json` (bit-exact
simulated cycles):

| Model | Smallest area-time | Default 32x32 | Reading |
|---|---|---|---|
| MLP | 8x4: 0.110M; 16x8: 0.113M (883 cycles); 32x8: 0.119M (463) | 0.140M (137 cycles, 77.8% util.) | Any array up to 32x16 stays within 14% of the minimum; 16x8 is 8x fewer multipliers than 32x32 for 6.4x the latency. |
| LeNet-5 | 8x4: 0.504M; 32x8: 0.531M (2,074 cycles, 78.4% util.) | 1.430M (1,396 cycles, 29.1% util.) | 32x32 spends 2.7x the area-time of 32x8 for 1.5x lower latency; 32x8 uses 4x fewer multipliers and runs at 78% utilisation. |
| AlexNet | 8x4: 89.27M ... 32x32: 90.32M (88,206 cycles, 98.8% util.) | same | Within 1.2% of minimum up to 32x32, so the large array is free here; beyond that (64x16 and wider) utilisation falls and area-time rises up to 7%. |

Recommendation: keep 32x32 for AlexNet, use roughly 32x8 for LeNet-5 and 16x8
for the MLP when those models are the only workload (fewer DSPs and BRAM read
ports for similar or better efficiency). A single shared 32x32 accelerator runs
all three, at the cost of 29% (LeNet-5) and 78% (MLP) utilisation. With INT8
DSP packing (C1) the multiplier counts above map to half as many DSPs.
