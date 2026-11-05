# Five optimization demos: changes, implementation, and results

Use [DEMO_GUIDE.md](DEMO_GUIDE.md) for opening the projects and running them in
Vivado. This document explains what to say about each optimization and what
the measurements establish.

The combined project is `build/vivado_demos/optimization_demos.xpr`. Its
simulation sets contain only optimized configurations. Baseline numbers below
come from the earlier verified comparison runs; their separate Vivado projects
were subsequently removed. Optimized case-0 results were checked again during
project setup. The additional prompt cases and module resource comparisons
are results from the earlier verified runs, not newly executed measurements
for this document.

Fresh demo recordings use `test waveform outputs/`. Arithmetic outputs are
shown in signed decimal; packed vectors expand into individual signed INT8
lanes. Indices and token/class IDs remain unsigned.

Cycle reductions are `(baseline − optimized) / baseline`. Cycle-based speedup
is `baseline / optimized`, assuming the same clock frequency. Neither is a
measurement of software wall time or a guarantee of FPGA timing closure.

## Results at a glance

| Demo | Change | Baseline → optimized | Main result |
|---|---|---|---|
| 1. Transformer RMSNorm | Emit eight normalized values per valid cycle | 19,528 → 14,600 request cycles | 4,928 cycles saved; 25.24% fewer; 1.338× cycle-based speedup |
| 2. LeNet fused pooling | Update pooled outputs directly from convolution results | 2,982 → 1,396 cycles/image | 53.19% fewer cycles; feature-buffer depth falls 75% |
| 3. Transformer generation | Buffer the prompt, automate generation, skip unused prompt prediction heads | 14,642 → 14,018 controller-total cycles | One host start; 624 cycles saved by skipped heads; same four generated tokens |
| 4. AlexNet flattened reduction | Pack reduction lanes across channel boundaries | 217,691 → 110,423 cycles/image | 49.28% fewer cycles with the same 32×32 compute array |
| 5. Streaming vector argmax | Consume classifier outputs as groups of four | 512 scalar values → 128 four-value groups | Streaming selection; 1,200 randomized unit trials across three seeds; no isolated end-to-end speedup measured |

The two CNN demonstrations use different models. Do not add their savings
together or present them as one model's combined speedup.

## 1. Transformer: eight-output RMSNorm

**Optimized simulation set:** `transformer_rmsnorm_8wide_case0`

**Testbench:** `tb_transformer_top`

### What changed and why

The previous configuration emitted one normalized INT8 value per valid cycle.
A 64-element vector therefore required 64 output cycles. Normalization occurs
repeatedly in the transformer, so this serialized output phase added substantial
latency.

The optimized configuration uses `RMS_OPC=8`: eight values are emitted together,
reducing that output phase to eight cycles per 64-element vector. The model,
weights, prompt, and integer normalization formula remain the same.

### How we implemented it

In [rmsnorm_unit.sv](rtl/rmsnorm_unit.sv), the `OPC` parameter controls a generated
set of output lanes. Each lane reads `xs[index + lane]`, applies the same scale
and RMS divisor, saturates the result to signed INT8, and places its byte in
`out_vec`. The output index advances by `OPC` after each valid group.

[transformer_top.sv](rtl/transformer_top.sv) passes `RMS_OPC` into the unit and
consumes the packed output vector. This widens the output computation and
transfer; it does not change RMSNorm into a different mathematical operation.

The RMS calculation is shared. We did not make every part of the transformer
eight times faster.

### Measured numbers

The comparisons use the TinyStories260K export with `DIM=64`, five transformer
layers, `LANES=64`, `ROWS=4`, and an 8-bit KV cache.

| Prompt | Forward passes | Scalar cycles | Eight-output cycles | Saved | Reduction |
|---|---:|---:|---:|---:|---:|
| Once upon a time | 8 | 19,528 | 14,600 | 4,928 | 25.24% |
| A little dog | 9 | 22,059 | 16,515 | 5,544 | 25.13% |
| The sun was shining | 12 | 29,772 | 22,380 | 7,392 | 24.83% |

A full forward pass has two normalizations per layer and one final
normalization: `2 × 5 + 1 = 11`.

```text
Output cycles saved per normalization = 64 − 8 = 56
Cycles saved per full forward pass     = 11 × 56 = 616
Case-0 request saving                  = 8 × 616 = 4,928
```

Expected optimized console result:

```text
PASS transformer_top forwards=8 total_cycles=14600
```

The console total covers all eight passes; the waveform's `cycle_count` is
per pass. Every streamed logit is checked against the integer reference. The
case-0 verification also compared 4,096 logits and 1,024 values from the final
two residual layers across the eight passes.

### What to show and say

Show `dut.rms_out_valid`, `dut.rms_out_index`, and `dut.rms_out_vec`. During valid
outputs, the index progresses `0, 8, 16, …, 56`. Show the final PASS and total
cycle count.

> We widened normalization output to eight values per cycle. For this prompt,
> that saves 4,928 cycles while preserving the integer outputs.

**Tradeoff:** more output lanes use more logic. The synthesis figures below
show the cost, and the measured RMSNorm modules did not meet a 10 ns clock
constraint. These cycle results alone do not establish a faster routed clock.

## 2. CNN: fused pooling and unused-output elimination

**Optimized simulation set:** `lenet_pooling_fused_case0`

**Testbench:** `tb_cnn_accel`

**Input:** MNIST test image 0, using LeNet

### What changed and why

Separate convolution and pooling first materialize the unpooled feature map,
then read it to calculate pooled outputs. This requires additional work and a
larger intermediate buffer.

The optimized design updates the pooled feature map as convolution values
arrive. The compiler can also restrict convolution to positions that contribute
to valid pooling windows, avoiding unused border outputs where the geometry
allows it.

### How we implemented it

[compile.py](python/compile.py) combines a convolution and its following pool
into a fused descriptor. It records the pooling geometry and sizes the output
as the pooled map instead of emitting a separate pooling descriptor.

For fused execution, the useful convolution extent is:

```text
useful height = (pooled height − 1) × pool stride + pool kernel
useful width  = (pooled width  − 1) × pool stride + pool kernel
```

[pool_fuse.sv](rtl/pool_fuse.sv) maps incoming convolution values to their pooling
windows. It initializes the destination on the first contribution and then
keeps the larger signed INT8 value. It generates pooled write addresses,
write enables, and data, including updates for overlapping windows.

[cnn_accel.sv](rtl/cnn_accel.sv) connects this logic to the MAC result stream and
feature buffers. The selected configuration uses `ENABLE_FUSE=1`.

### Measured numbers

This comparison holds `L=32`, `P=32`, and flattened reduction fixed.

| Measurement | Separate pooling (A3) | Fused pooling (A4) |
|---|---:|---:|
| Cycles/image | 2,982 | 1,396 |
| Feature-buffer depth per bank | 4,704 bytes | 1,176 bytes |
| Capacity across two feature banks | 9,408 bytes | 2,352 bytes |

That is **1,586 cycles saved**, **53.19% fewer cycles**, and a **2.136×
cycle-based speedup**. Feature-buffer depth falls by **75%**. These byte counts
are configured logical capacity, not measured FPGA BRAM utilization.

The cycle counts hold for all three prepared LeNet images. Their predictions
are `7`, `2`, and `1`. For image 0, both variants produce these final logits:

```text
-27, -22, -17, -18, -14, -47, -27, 78, -27, -2
```

Expected optimized result:

```text
PASS cnn_accel class=7 label=7 cycles=1396 (L=32 P=32)
```

### What to show and say

Show `dut.mac.out_valid`, `dut.fuse`, `dut.fuse_we`, and `cycle_count`, together
with the console's layer-reference checks.

> We pool convolution outputs as they arrive, avoiding the full unpooled
> intermediate map. LeNet completes in 1,396 cycles with the same logits and
> one quarter of the feature-buffer depth.

**Scope:** this LeNet comparison demonstrates fusion. It does not isolate a
border-trimming gain. AlexNet's first pooled convolution is an example where
only 31×31 of the original 32×32 convolution positions are needed. MLP has no
pooling and therefore receives no pooling-fusion benefit.

## 3. Transformer: prompt buffer, automatic generation, and skipped heads

**Simulation set:** `transformer_prompt_generation_case0`

**Testbench:** `tb_transformer_generate`

### What changed and why

A one-token core alone requires a controller to supply prompt tokens, feed back
predictions, collect outputs, and determine when generation ends. Computing a
prediction head for every earlier prompt token also performs work whose logits
are not needed for the requested generated sequence.

We added an on-chip prompt/generation controller. After loading the prompt,
one host `start` launches the request. Earlier prompt tokens still build the
KV cache but can skip their final normalization, classifier, and argmax.
The final prompt token keeps its prediction head to produce the first new token.

### How we implemented it

[generate_ctrl.sv](rtl/generate_ctrl.sv) stores prompt IDs in `prompt_mem`,
latches request settings, drives successive `core_start` pulses, and feeds
generated IDs back into the core. It also streams/stores generated outputs
and handles length limits, EOS, restart, and invalid requests.

[transformer_generate_top.sv](rtl/transformer_generate_top.sv) connects that
controller to the real transformer core. `skip_prompt_logits` causes the
controller to assert `core_skip_head` for eligible earlier prompt passes.
[op_sequencer.sv](rtl/op_sequencer.sv) then finishes after the transformer layers
instead of scheduling final normalization, classifier, and argmax.

The demo uses `BATCH=1`. Although the controller supports prompt batching,
these figures measure sequential automatic generation and skipped heads,
not an additional batching speedup.

### Measured numbers

For “Once upon a time”, the prompt contains five token IDs including the start
token. Four generated tokens require eight core passes in total:
`5 + 4 − 1 = 8`.

| Configuration | Core cycles | Controller-total cycles |
|---|---:|---:|
| Skip disabled | 14,600 | 14,642 |
| Skip enabled | 13,976 | 14,018 |

Four earlier prompt heads are skipped, saving **624 cycles**, or **156 per
head**. That is **4.27% fewer core cycles** and **4.26% fewer total cycles**.
The controller adds 42 cycles to either request (`5 × 8 + 2`).

The first skip-enabled request generates:

```text
432, 383, 286, 261
```

The skip-disabled request produces the same sequence. The other prepared
prompts skip five and eight heads, saving 780 and 1,248 core cycles respectively.

The bench executes 15 requests, including equivalence, EOS, restart, and
invalid-request checks. Its final message is:

```text
PASS transformer_generate runs=15 forwards=8 tokens=4 loop_overhead=42 cycles over 8 passes
```

### What to show and say

Show `prompt_we`, `prompt_addr`, `prompt_data`, one host `start`, successive
`dut.core_start` pulses, `dut.core_skip_head`, and `gen_token` when `gen_valid`
is high. The first request has skipping enabled.

> The prompt is buffered on chip, and one start launches automatic generation.
> Skipping prediction heads for earlier prompt tokens saves 624 cycles without
> changing the four generated tokens.

**Limits:** buffering and automatic generation are functional additions; a host
wall-time or communication-bandwidth improvement was not measured. This is not
a completed PCIe/DMA interface. The bench deliberately asserts `error` for
invalid requests; those expected rejections are part of the final PASS.

## 4. CNN: flattened channel × kernel reduction

**Simulation set:** `alexnet_reduction_flattened_case0`

**Testbench:** `tb_cnn_accel`

**Input:** CIFAR-10 test image 0, using AlexNet

### What changed and why

When reduction groups stop at each input-channel boundary, a small kernel can
leave most lanes unused. For example, a 3×3 kernel occupies only nine of 32
lanes, even when more input channels remain.

We flatten the input-channel and kernel-tap dimensions into one sequence and
pack consecutive reduction terms across channel boundaries. The compute
array stays `L=32`, `P=32`; its lanes receive a denser schedule.

### How we implemented it

In [compile.py](python/compile.py), flattened grouping assigns each reduction
term using:

```text
group = term_index // L
lane  = term_index % L
```

Tap descriptors and weights are packed into matching groups. The group count
is `ceil(total_terms / L)` instead of
`input_channels × ceil(kernel_taps / L)`.

[mac_engine.sv](rtl/mac_engine.sv) consumes the resulting descriptors and weight
rows through its existing group counter and lane masks. This optimization is
primarily a compiler/scheduling change, not a larger MAC array. There is no
`FLATTEN` testbench switch: the prepared memories encode the schedule.

### Measured numbers

The comparison keeps pooling fusion disabled in both variants to isolate
flattened reduction: A2 versus A3.

| AlexNet configuration | Cycles/image |
|---|---:|
| Groups stop at channel boundaries | 217,691 |
| Flattened groups | 110,423 |

This saves **107,268 cycles**, or **49.28%**, for a **1.971× cycle-based speedup**.
All three prepared images have these cycle counts. Final predictions are
`3`, `8`, and `8`, with matching integer outputs between configurations.

For the third convolution, there are 128 input channels and nine taps/channel:

```text
Unflattened groups = 128 × ceil(9 / 32) = 128
Flattened groups   = ceil(128 × 9 / 32) = 36
```

Ignoring spatial padding masks, this improves useful lane occupancy from
`9/32 = 28.125%` to `1152/(36 × 32) = 100%` for that reduction.

Expected optimized result:

```text
PASS cnn_accel class=3 label=3 cycles=110423 (L=32 P=32)
```

The separate **full AlexNet project** enables both flattening and pooling
fusion and takes **88,206 cycles** for case 0. Do not substitute that number
for the flattening-only result: it includes another optimization.

### What to show and say

At `layer_index=4` in this fusion-disabled schedule, show `dut.mac.cfg_groups=36`,
`dut.mac.g`, `dut.mac.issuing`, and `dut.mac.c_mask`. Inspect an interior pixel
because padding also affects masks.

> We fill the existing MAC lanes across channel boundaries. The third
> convolution needs 36 reduction groups instead of 128, and full-image
> inference takes 110,423 cycles with identical integer outputs.

**Limit:** standalone MAC synthesis cannot measure a compiler scheduling
improvement. Use cycle counts, descriptor/group signals, and output equality.

## 5. Transformer: streaming vector argmax

**Integrated simulation set:** `transformer_rmsnorm_8wide_case0`

**Additional unit-test set:** `streaming_vector_argmax_case0`

**Unit testbench:** `tb_argmax_vec`

### What changed and why

Token selection can be implemented by storing all classifier logits and then
scanning them. Our implementation instead selects the maximum as classifier
outputs arrive. The vector unit accepts four signed logits together at
`ROWS=4`, matching the classifier's output width.

### How we implemented it

[argmax_unit.sv](rtl/argmax_unit.sv) first finds the largest value within each
incoming group, then compares it against the running best value and index.
Strict `>` comparisons preserve the earlier index on ties when logits arrive
in index order. `in_valid` gates updates, and `in_last` publishes the result.

[transformer_top.sv](rtl/transformer_top.sv) instantiates the unit with
`WIDTH=ROWS`, feeds the classifier vector directly, and asserts
`arg_feed = do_argmax && mv_out_valid`. `arg_result_index` supplies `next_token`.
No separate post-classifier stored-logit scan is needed for token selection.

### Quantitative evidence

| Quantity | Value |
|---|---:|
| Vocabulary size | 512 logits |
| Values accepted per valid input group | 4 |
| Input groups per complete classifier output | 128 |
| Randomized unit tests per seed | 400 |
| Prepared seeds | 3 |
| Total randomized trials across all seeds | 1,200 |

The unit tests cover gaps, ties, negative values, and extreme values. Each
result is checked against the bench's independently calculated maximum and
index. The integrated transformer test checks the selected token against its
integer reference.

Expected standalone result:

```text
PASS argmax_vec: WIDTH=4 runs=400
```

**There is no isolated measured whole-model speedup for argmax.** The reduction
from 512 scalar values to 128 groups is not evidence of exactly 384 cycles saved:
classifier production timing, gaps, and overlapping work also matter. Do not
attribute the RMSNorm demo's 4,928-cycle saving to argmax; both RMSNorm variants
already use vector argmax.

### What to show and say

In the integrated waveform, show `dut.mv_out_valid`, `dut.mv_out_vec`,
`dut.arg_feed`, `dut.arg_result_valid`, `dut.arg_result_index`, and `next_token`.
In the unit test, compare `result_index/result_value` with `best_i/best_v`
when `result_valid` is high.

> Token selection consumes four classifier logits at a time while they stream
> out. The selected maximum and index match the reference, including ties and
> signed values.

## Synthesis evidence and its limits

Historical Vivado 2026.1 out-of-context results for `xcu250-figd2104-2L-e`:

| Module configuration | LUTs | FFs | DSPs | BRAM36 | WNS at a 10 ns clock constraint |
|---|---:|---:|---:|---:|---:|
| RMSNorm `OPC=1`, `DIM=64`, external input | 4,745 | 23 | 13 | 0 | −2.095 ns |
| RMSNorm `OPC=8`, `DIM=64`, external input | 8,522 | 81 | 13 | 0 | −2.172 ns |
| Argmax `WIDTH=1`, 16-bit index | 35 | 51 | 0 | 0 | +8.800 ns |
| Argmax `WIDTH=4`, 16-bit index | 94 | 51 | 0 | 0 | +8.123 ns |

RMSNorm's wider output costs 3,777 extra LUTs and 58 extra FFs, with the same
DSP count. Vector argmax costs 59 extra LUTs with unchanged FF/DSP counts.
These figures explain the resource-versus-throughput tradeoff.

These are synthesis estimates, without routing or external I/O timing
constraints. Negative RMSNorm slack means it failed that 10 ns constraint;
positive argmax slack does not establish timing closure for the entire system.
The GUI synthesis script now runs only the optimized configurations; scalar
rows are retained here solely as historical comparisons.

## What correctness and the input cases mean

CNN exact references use **PyTorch integer arithmetic**. The transformer
testbench's original expected memories use **NumPy integer arithmetic**.
`demo_pytorch.py` now also runs an independent **PyTorch integer transformer**
and compares its outputs with actual HDL dumps for all three RMSNorm and
generation cases. It checks the final two residual layers, all emitted logits,
and generated tokens. For argmax, it independently regenerates each seeded
input and uses `torch.max` to check the DUT's value and index.
The separate floating-point
PyTorch model is useful for quality comparisons, but is not expected to match
quantized INT8 outputs bit for bit.

`case0`, `case1`, and `case2` reuse the same testbench source and hardware
configuration within a variant. CNN cases change the test image and expected
outputs. Transformer cases change the prompt, expected outputs, and required
forward-pass count. Argmax cases change the random seed. Weights stay fixed.

A behavioral PASS establishes correctness for the exercised inputs and
control cases. It is not a complete-dataset accuracy measurement or evidence
of routed timing, board power, or application wall-time speedup. The retained
CNN ablations are in `results/sweep_*.json`; transformer quality metadata is in
`results/gpt_quality_stories260k.json`.
