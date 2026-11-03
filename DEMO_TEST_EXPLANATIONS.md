# Why these five demo tests matter

Use [DEMO_GUIDE.md](DEMO_GUIDE.md) for the desktop-icon and Vivado GUI steps.
This file explains the experiment, expected evidence, and limits of each claim.

The numbers below are historical results from the verified runs before cleanup.
Saved waveforms, simulation output dumps, logs, synthesis checkpoints, and
generated reports were removed at your request. Rerun the retained projects
to produce fresh evidence. Each variant has three input cases available.

## 1. Transformer: eight-output RMSNorm

**Problem:** scalar output emission takes 64 cycles to emit a 64-element
normalized vector. The transformer performs this operation repeatedly.

**Change:** `RMS_OPC=1` versus `8`, keeping the same checkpoint, prompt,
64 matvec lanes, four output rows, and 8-bit KV cache. Eight normalized values
are emitted together. The integer arithmetic and resulting values are unchanged.

| Prompt | Scalar cycles | Eight-output cycles | Reduction |
|---|---:|---:|---:|
| Once upon a time | 19,528 | 14,600 | 25.24% |
| A little dog | 22,059 | 16,515 | 25.13% |
| The sun was shining | 29,772 | 22,380 | 24.83% |

The waveform index advances 0,1,...,63 versus 0,8,...,56. There are eleven
normalizations per full forward pass, giving `11 × (64 − 8) = 616` saved
cycles per pass. The console sums all forward passes; the `cycle_count`
signal counts one pass. The bench checks every logit and predicted token.

**Demo statement:** “We reduce the normalization output time and complete the
same request in fewer cycles, while preserving the integer model outputs.”

**Limit:** this is a cycle reduction, not an eightfold complete-model speedup.
More parallel hardware costs resources. The synthesized RMSNorm variants
did not meet the tested 10 ns internal timing target.

## 2. CNN: fused pooling and unused-output elimination

**Problem:** separate pooling writes an unpooled convolution map and then
reads it again in a separate operation.

**Change:** convolution results update pooled outputs as they arrive. The
compiler can also omit convolution positions unused by valid pool windows.
The prepared LeNet pair keeps the 32×32 compute array and flattened reductions
fixed, changing only pooling fusion.

| LeNet configuration | Cycles | Feature-buffer depth per bank |
|---|---:|---:|
| Separate pooling, A3 | 2,982 | 4,704 bytes |
| Fused pooling, A4 | 1,396 | 1,176 bytes |

The unfused trace has separate `pool_start`/`pool_busy` intervals. The fused
trace shows pooled writes through `fuse_we` when convolution values arrive.
All layer values are checked against the PyTorch INT8 reference. Final logits
match between the two variants. There are two ping-pong feature-buffer banks;
the table does not describe total mapped FPGA memory.

**Demo statement:** “Pooling consumes the convolution result stream directly,
reducing cycles and intermediate storage while producing the same logits.”

**Scope:** the LeNet pair demonstrates fusion. Border elimination matters for
other geometries: AlexNet's first pooled convolution needs only 31×31 of its
32×32 spatial positions. Do not describe the LeNet improvement as a measured
border-trimming gain. MLP has no pooling and does not benefit from this change.

## 3. Transformer: prompt buffer, generation loop, and skipped prompt heads

**Problem:** a one-token core needs something to supply prompt tokens, feed
predictions back, stop generation, and return outputs. Earlier prompt tokens
also do not need prediction logits when only final generated text is requested.

**Change:** the added controller buffers the prompt, accepts one start per
request, schedules core passes, feeds back generated IDs, streams/stores
outputs, and handles EOS/restart/invalid requests. It can skip the final
normalization/classifier/argmax for earlier prompt tokens while still building
the attention cache. The final prompt token retains its prediction head.

For “Once upon a time”, four generated IDs are `432, 383, 286, 261`:

| ROWS=4 request | Core cycles | Including controller |
|---|---:|---:|
| Skip disabled | 14,600 | 14,642 |
| Skip enabled | 13,976 | 14,018 |

Four skipped heads save 624 cycles, or 156 each. The controller adds 42 cycles
for this eight-pass request: `5 × passes + 2`. The integrated bench checks
15 requests, including skip equivalence, EOS, restart, and deliberate errors.

**Demo statement:** “After loading the prompt, one host start is sufficient
for the hardware generation loop. Skipping unused prompt prediction heads
reduces work without changing the generated sequence.”

**Limits:** prompt/output buffering and EOS handling are functional additions;
their host wall-time benefit was not measured. This is not a finished PCIe,
DMA, or host register interface. An expected `error=1` in a negative test is
correct behavior when the complete bench ends in PASS.

## 4. CNN: flattened channel × kernel reduction

**Problem:** assigning one channel's small kernel to each wide reduction group
leaves compute lanes idle, even when more channels remain.

**Change:** compiler-generated tap/weight groups cross channel boundaries.
The AlexNet pair holds `L=32`, `P=32`, and fusion disabled, changing only this
packing strategy. This is A2 versus A3.

| AlexNet configuration | Cycles/image |
|---|---:|
| Channel-by-channel groups | 217,691 |
| Flattened groups | 110,423 |

For the third convolution, 128 channels × 9 taps requires 128 groups with
channel-by-channel packing but only `1152 / 32 = 36` flattened groups.
`cfg_groups`, the group counter, and lane masks expose this directly. Inspect
an interior pixel because padding independently masks lanes at image edges.
The third convolution is descriptor index 4 in the unfused demo projects.

**Demo statement:** “We keep the same compute array and improve lane usage
through the compiled schedule. Inference takes fewer cycles with identical
integer outputs.”

**Limit:** standalone MAC synthesis cannot show a change in scheduling or
memory-image contents. Use behavioral cycle counts and exact output checks.

## 5. Transformer: streaming vector argmax

**Problem:** selecting the next token after storing and rescanning all logits
would add a separate traversal.

**Change:** argmax consumes classifier outputs as they arrive. With `ROWS=4`,
four logits are accepted together, and a running maximum selects the token.
Ties retain the earlier index. A 512-logit vocabulary arrives in 128 groups.

The primary demonstration is the integrated transformer waveform: show
`mv_out_valid`, `mv_out_vec`, `arg_feed`, `arg_result_valid`, `arg_result_index`,
and `next_token`. Selection completes as part of consuming the classifier
stream. The model bench checks that the predicted token is correct.

The supplementary `tb_argmax_vec` bench compares hardware results with its
own expected maximum/index for 400 tests per seed. Three seeds provide 1,200
tests covering input gaps, ties, negative values, and extreme values.

**Demo statement:** “Token selection overlaps classifier output production,
and the vector unit consumes four logits at a time.”

**Limit:** there is no separately measured whole-model speedup for this
feature. The 512→128 group count is not a measured 384-cycle saving.

## What synthesis adds to the demonstration

Historical Vivado 2026.1 module results for `xcu250-figd2104-2L-e`:

| Variant | LUTs | FFs | DSPs | Internal WNS at 10 ns |
|---|---:|---:|---:|---:|
| RMSNorm OPC=1 | 4,745 | 23 | 13 | −2.095 ns |
| RMSNorm OPC=8 | 8,522 | 81 | 13 | −2.172 ns |
| Argmax WIDTH=1 | 35 | 51 | 0 | +8.800 ns |
| Argmax WIDTH=4 | 94 | 51 | 0 | +8.123 ns |

Use these as a resource/throughput tradeoff. These are synthesis-only,
out-of-context estimates, without routing or external I/O constraints.
They do not establish a board clock or complete-system timing closure.
The guide explains how to regenerate the reports using Vivado's GUI.

## What an exact match means

For CNNs, the golden output is computed with PyTorch integer arithmetic.
For the transformer, the bit-exact reference is NumPy integer arithmetic;
the separate FP32 PyTorch implementation is a quality comparison and need
not match INT8 bit for bit. Behavioral PASS proves the tested arithmetic and
control behavior, not physical timing, power, or complete-dataset accuracy.

The retained `results/sweep_*.json` files preserve the original CNN ablation
data, and `results/gpt_quality_stories260k.json` preserves the transformer
quality summary. Model-specific accuracy/calibration metadata remains under
`models/`. The source code and reproduction scripts are retained.
