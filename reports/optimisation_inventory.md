# Optimization inventory

Updated: 2026-11-02

This report separates optimizations that are in the tested RTL/model path from
experiments that remain software-only or analytical. The matching literature
and links are in [`papers_used.md`](papers_used.md).

## Used in the CNN model and RTL path

| Optimization | What changed | Evidence / limit |
|---|---|---|
| INT8 quantization | The CNN compiler/export path stores integer weights and uses per-layer requantization. | On project-trained checkpoints, the INT8 models retain full-test accuracy within the recorded rounding variation: MLP 98.28%, LeNet-5 99.23%, AlexNet 89.85%. This is the integer model used by the RTL. |
| Spatial/input lanes (`L`) | MAC reductions process several input terms in parallel. | CNN sweeps are bit-exact behavioral results. At L8/P4, scalar-to-array speedups are 31.7x MLP, 26.8x LeNet-5, and 32.1x AlexNet under the cycle model. Latency assumes 200 MHz. |
| Output-channel parallelism (`P`) | A shared activation group feeds multiple output channels, increasing multiply-accumulate parallelism. | Profile resource estimates grow rapidly with P. Yosys reports MAC-engine estimates only; these are not full-core U250 area. |
| Flattened channel/kernel reduction | The compiler packs the reduction into one contiguous matvec work dimension. | Included in the current compiler and bit-exact CNN regression path. It improves utilization for the recorded model shapes. |
| Fused max-pool and dead-output elimination | The normal high-throughput CNN configuration can fuse pooling into convolution and avoid materializing discarded values. | It lowers the modeled AlexNet feature-map buffer from 65,536 B to 14,400 B and LeNet-5 from 4,704 B to 1,176 B. The RAM-inference profile disables fusion because it needs supported single-port memories. |
| Stream wrapper | `cnn_accel_stream_top.sv` accepts the INT8 image stream and returns the class index. | Behavioral passes exist for MLP, LeNet-5, and AlexNet. It is an internal stream boundary, not PCIe or a complete card design. |
| Serialized ping-pong writes and replicated synchronous reads | `feature_ram_replica.sv` gives each lane a read copy with a shared serialized write path. The RAM-oriented profile uses L8/P1, eight replicas, one pooling read lane, and unfused pooling. | Full-core MLP and LeNet synthesis completed. The completed runs still mapped copies to LUTRAM; an explicit block-RAM style hint was added afterward and has not been measured. Thus this change made the core synthesizable but has not yet demonstrated BRAM savings. |
| Transformer lane width | The Transformer matvec and packed-bank address widths are parameterized for 1, 2, or 4 lanes. | All lane points directly pass one-token, position-zero Verilator checks against the integer reference: 266,178 / 136,514 / 71,682 cycles. No completed Vivado resource report. |
| Transformer on-chip generation loop | `generate_ctrl.sv` + `transformer_generate_top.sv` run the prompt-then-generate loop on chip (prompt buffer, `max_new_tokens`, optional EOS); the host issues one `start` per request instead of one per token. The core is unchanged. | Same tokens and bit-identical logits as the host-driven run for 24 and 129 passes (stories260K, 64 lanes); loop cost 5 cycles per pass + 2 (0.10% of 122,376 cycles). Yosys: 246-409 LUT, 0 DSP. The host-side time saved is not measured (no host interface); no Vivado run of the wrapper. |
| Transformer prompt batching | `BATCH` prompt tokens per core start: the matvec applies each weight to all of them (`TOKENS` operand streams, accumulators and requantisers), attention, norms and SiLU run per token in causal order, and `generate_ctrl` chunks the prompt when the classifier skip is on. | Bit-exact, `BATCH` = 1 cycle-exact. 64 lanes x 4 rows: 5-token request -10%, 40-token request -33% core cycles. Matvec area linear in tokens (66K LUT / 1,137 DSP at 4); multipliers idle during generation; needs `ROWS` >= 2; no Vivado or timing. |
| Transformer row-parallel matvec | `matvec_stream` computes `ROWS` (2 or 4) output rows per group from weight banks re-laid out by the packer (bank `slot * lanes + lane`, same weights, no copies), with `ROWS` requantisers, whole-group RoPE and a `WIDTH`-wide argmax. | Bit-exact at 4-64 lanes x 1-4 rows. 64 lanes: 5,099 -> 3,023 -> 1,985 cycles/token (2.57x at 4 rows); matvec 4,318 -> 16,787 LUT and 72 -> 285 DSP (Yosys). `ROWS` capped at 4 by the 172-wide FFN; attention (27% of cycles) is now the largest op; no Vivado, timing or BRAM mapping. |
| Transformer prompt-pass classifier skip | `skip_head` on `transformer_top` / `op_sequencer`, driven by `skip_prompt_logits` in `generate_ctrl`: prompt passes before the last skip the final norm, classifier and argmax, since their output is discarded. | Tokens and the remaining logits identical; 540 cycles per skipped pass at 64 lanes (1.77% of a 24-pass request with a 5-token prompt, 6.43% of a 60-pass request with a 40-token prompt). Prompt-position logits are not produced when enabled; off by default. |
| Transformer KV-cache precision | The attention cache supports signed INT8 and saturated signed INT4 storage. | Each format passes the same position-zero RTL/reference check; no prior cache values exist in that check. Full-context accuracy and mapped memory savings are unverified. |

## Tried, but not adopted as a verified hardware optimization

| Experiment | Result | Why it is not counted as a hardware gain |
|---|---|---|
| Network Slimming on AlexNet conv2 | Kept 96/128 channels, then fine-tuned. Full test accuracy changed 89.78% → 86.94% (-2.84 points), MACs fell 15.95%, weights fell 8.11%. | This is a small FP32 software checkpoint. It has not been quantized, compiled to the RTL format, or synthesized. |
| Direct channel pruning without retraining | Removing low-L1 filters reduced modeled MACs, but accuracy collapsed (e.g. 89.45% → 63.28% at 96 channels in the first screen). | Rejected as a useful compressed model; fine-tuning was needed. |
| W6/W4 quantization screen | On a 256-example sample, W6 reached 90.62% and W4 87.11%, versus W8 89.45%. Ideal packed bytes were 984,528 B and 656,352 B. | Sample is small; no W6/W4 arithmetic or weight packing is implemented in CNN RTL. The current hardware datapath remains INT8. |
| SCNN-style sparse execution screen | Weight zeros were sparse (0.1–1.6% per layer). Activation/weight independence estimate gives 43.3% possible zero MAC pairs. | The skip fraction is analytical; zeros are correlated and the RTL has no sparse compaction, index storage, or zero bypass. Value/index storage would be 1.86–2.35x dense for the observed weight zeros before row pointers. |
| HWC / Eyeriss-v2-inspired read order | Software counted fewer wide-word reads for spatial-major channel-last packing in some AlexNet layers. | No HWC buffer or corresponding compiler packing was implemented; no BRAM, timing, or power measurement exists. |
| Transformer INT8 weight export | TinyStories-260K's unique integer weights/embeddings take 259,328 B, about 75.1% below the FP32 parameter payload. | The FP32 one-token argmax is 403 and the integer argmax is 1. This storage comparison has a quality mismatch; there is no perplexity evaluation. The exported arrays duplicate tied classifier/embedding storage. |
| Transformer INT4 KV capacity | Declared full-context capacity is 163,840 B, half the 327,680 B INT8 capacity in the current per-query-head layout. | Capacity is arithmetic, not a Vivado BRAM report; the first-token test does not exercise prior cache entries. |

## Profiles and trade-offs

The MAC-only synthesis screen lists L8/P1 at 12 DSP48E2, L8/P4 at 48,
L16/P8 at 160, L32/P8 at 288, L32/P16 at 576, and L32/P32 at 1,152. These
are Yosys 0.66 estimates for the MAC engine, before full model storage and
physical implementation. L8/P4 is a compact cycle baseline; L16/P8 is a
middle point. L32/P32 is a throughput point, not a verified U250 fit.

For the post-synthesis RAM profile, MLP reports 4,846 total LUTs, 541 FF,
32 RAMB36, 2 RAMB18, and 5 DSP. LeNet-5 reports 17,971 total LUTs, 718 FF,
16 RAMB36, 2 RAMB18, and 8 DSP. AlexNet full-core synthesis reports 222,023
LUTs, 1,147 FF, 386 RAMB36, 2 RAMB18, and 8 DSP. These are pre-place-and-route
values at virtual constraints; see [`efficiency_performance.md`](efficiency_performance.md).
