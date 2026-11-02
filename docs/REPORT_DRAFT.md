# A generic INT8 CNN accelerator for the Alveo U250

*COL-8085 project report (draft for the group to edit; target: 5 pages).*
*Numbers are from docs/RESULTS.md and reports/vivado_2026-11-02/.*

## 1. Models and datasets

| Model | Dataset | MACs / image | Weights | Float acc. | INT8 acc. |
|---|---|---:|---:|---:|---:|
| MLP 784-128-64-10 | MNIST | 0.11 M | 109 K | 98.28% | 98.28% |
| LeNet-5 (LeCun et al., 1998; ReLU, max-pool) | MNIST | 0.42 M | 61 K | 99.22% | 99.23% |
| AlexNet topology (Krizhevsky et al., 2012), adapted to 32x32 | CIFAR-10 | 89.3 M | 1.31 M | 89.79% | 89.85% |

Accuracies are on the full 10,000-image test sets. The three models follow the
course's suggested progression (MLP, then LeNet-5, then a larger AlexNet-style
CNN on a harder RGB dataset). The AlexNet keeps the original structure: five
convolutions (5x5, 5x5, 3x3, 3x3, 3x3; 64-128-192-192-128 channels),
overlapping 3x3/2 max-pools after conv1, conv2 and conv5, and three FC layers
(256-128-10). All three are trained in PyTorch; BatchNorm is folded into the
weights before quantisation. Pre-processing (normalisation, INT8 input
quantisation) runs in software, as the brief allows.

## 2. Architecture overview

*(Figure: block diagram from README.md.)*

One accelerator, `cnn_accel`, runs all three networks. A layer-descriptor ROM
(32 words per layer, produced at build time by our compiler, `compile.py`)
configures one **MAC engine** (an array of L = 32 reduction lanes by P = 32
output channels, 1,024 INT8 multipliers), a **fused max-pool writer**, and an
optional stand-alone pool engine. Feature maps ping-pong between two buffers.
The MAC engine is a five-stage pipeline: ROM addresses; tap-table entries and
lane addresses; 1,024 multiplies and 32 balanced adder trees; accumulate and
bias; requantise and ReLU. One group of 1,024 MACs issues every cycle, and the
pipeline drains only between layers.

## 3. Design decisions

*(Choices made before measuring, with the alternative we rejected.)*

1. **One generic accelerator configured by a descriptor ROM**, rather than a
   hand-written controller per network (our first version). New models need a
   Python spec, not new RTL. The descriptor is fixed before synthesis; it is
   configuration, not a program input.
2. **FC layers as 1x1 convolutions on the same engine**, rather than a
   separate FC engine that idles during convolutions.
3. **INT8 with per-output-channel weight scales and static per-tensor
   activation scales**, with symmetric round-half-away requantisation
   `y = clamp((acc*M + 2^(S-1)) >> S)` shared bit-for-bit by PyTorch and RTL.
   The activation percentile is chosen on a held-out validation split. INT8
   matches float to within 0.1 point on all three models, so wider data types
   would only cost multipliers and memory.
4. **Output-stationary dataflow** (Eyeriss, Chen et al., ISCA 2016): partial
   sums never leave the accumulator.
5. **Ping-pong feature buffers; synchronous (BRAM-style) memories; a five-stage
   pipeline.**
6. **A 32 x 32 array sized for one SLR of the U250** (one SLR: 332K LUT, 500
   BRAM36, 320 URAM, 2,877 DSP). With 1,024 multipliers fixed, the sweep shows
   32x32 is 2% faster than 64x16 on AlexNet (88,206 vs 90,126 cycles) and
   needs half the activation-buffer read ports. Read ports decide the buffer
   cost: 256 BRAM36 at L=32 against 512 at L=64, more than one SLR has.

## 4. Optimisations

*(Each measured against our own previous version; same RTL, one change per
row. AlexNet, cycles per image, every simulated row bit-exact.)*

| Step | Change | Source | Cycles | Speed-up | MAC util. | Feature buffer |
|---|---|---|---:|---:|---:|---:|
| A0 | Scalar baseline | - | 89,453,719 | 1x | 99.8% | 64 KB |
| A1 | 32 lanes over one channel's kernel taps | standard unrolling | 6,286,783 | 14x | 44% | 64 KB |
| A2 | 32 output channels share each activation read | ours | 217,691 | 411x | 40% | 64 KB |
| A3 | Flattened channel x kernel reduction | ours | 110,423 | 810x | 79% | 64 KB |
| A4 | Fused conv+ReLU+max-pool, dead-output elimination | after Alwani et al., MICRO 2016 | 88,206 | **1,014x** | **98.8%** | 14 KB |

* **O2 (A1→A2), shared activation reads:** the multiplier count grows 32x
  while activation reads stay at L per cycle; weight rows are stored 32x32
  wide so one ROM read feeds the whole array.
* **O3 (A2→A3), flattened reduction:** lanes are filled across input
  channels, not only within one channel's k x k window, so a 3x3 kernel no
  longer leaves 23 of 32 lanes idle. AlexNet utilisation goes from 40% to 79%.
* **O4, precomputed tap table:** lane addresses are `base + offset`, with
  offsets computed by the compiler, so there are no dividers or address
  multipliers. Our first engine had one runtime divider per lane.
* **O5 (A3→A4), layer fusion:** each conv output is max-folded into every pool
  window containing it as it is written, so the full-resolution map is never
  stored (feature buffer 64 KB → 14 KB) and conv rows no window reads are
  skipped.
* **O6, 32-bit accumulation:** the compiler proves no accumulator can
  overflow, so the requantiser is a 32x32 multiplier (4 DSP48E2) instead of
  64x64.

*(Figures: docs/figures/ablation.png and sweep.png.)* The per-layer profile
shows conv2 takes 51% of AlexNet's cycles at 100% utilisation, so the array
is compute-bound where it matters; only the tiny last FC layer underuses it.

## 5. Results

**Correctness.** The testbench compares *every* layer's INT8 output with the
PyTorch integer model, not just the logits. 200 random test images per model
are bit-exact on every layer (600/600), 200 random layer shapes across six
array configurations (kernel 1-11, stride 1-3, padding 0-2, four pool shapes)
are bit-exact, and 40 images were cross-checked in a second simulator (Icarus
Verilog). The cycle model `sum(ceil(OC/P) * H_out * W_out * ceil(C*k^2/L) + 9)`
matches simulation exactly in every configuration.

**Performance** (default 32x32 array; latency at an assumed 200 MHz, not
shown by any Vivado run; see the Vivado table below):

| Model | Cycles / image | Latency | Images / s | Speed-up vs scalar |
|---|---:|---:|---:|---:|
| MLP | 137 | 0.7 us | 1.46 M | 797x |
| LeNet-5 | 1,396 | 7.0 us | 143 K | 303x |
| AlexNet | 88,206 | 441 us | 2,267 | 1,014x |

**Resources** (Yosys per-module synthesis, UltraScale+, with INT8 DSP packing):

| Module | LUT | FF | DSP |
|---|---:|---:|---:|
| mac_engine 32x32 | 101,831 | 13,929 | 640 |
| pool_fuse P=32 | 5,681 | 0 | 26 |
| requant_relu (one of 32, inside mac_engine) | 777 | 0 | 4 |

Extrapolated full design (AlexNet images, docs/RESULTS.md): about 107.5K LUT
(32% of one SLR), 13.9K FF, 666 DSP (23%), 114 URAM for weights (36%), 47 BRAM36 for
taps and coefficients (9%), plus feature buffers (256 BRAM36 if replicated per
lane). Method: engine and fused-pool logic from synthesis; ROMs mapped by width
and depth (URAM 72 b x 4096, BRAM36 72 b x 512); feature buffers by replication
per read lane. **INT8 DSP packing** (O7, WP486; two output channels per DSP)
cuts the 32x32 engine from 1,152 to 640 DSP48E2 for +7% LUT (Yosys 0.70,
same-tool comparison, bit-exact).

**Vivado (full core, XCU250-FIGD2104-2L-E, virtual I/O).** These runs use reduced
profiles, not the 32x32 array above; the 32x32 array has no Vivado run.

| Run | LUT (of which LUTRAM) | FF | RAMB36 / RAMB18 | DSP | WNS at target |
|---|---:|---:|---:|---:|---:|
| MLP L=8, P=1, synthesis | 4,846 (2,560) | 541 | 32 / 2 | 5 | -2.210 ns at 4 ns |
| LeNet-5 L=8, P=1, synthesis | 17,971 (11,840) | 718 | 16 / 2 | 8 | -10.975 ns at 4 ns |
| AlexNet L=8, P=1, synthesis | 222,023 (163,840) | 1,147 | 386 / 2 | 8 | -11.012 ns at 4 ns |
| AlexNet L=16, P=1, synthesis | 442,589 (327,680) | 1,379 | 386 / 2 | 8 | -11.071 ns at 4 ns |
| MLP L=8, P=1, routed | 4,750 (2,560) | 541 | 32 / 2 | 5 | +0.480 ns at 8 ns |

Replicated feature memories map to LUTRAM rather than BRAM, which is why LUT counts
grow with the feature-buffer size. The routed MLP failed timing at 6 ns (-0.171 ns) and
4 ns (-1.439 ns).

**Tiny GPT (second workload).** TinyStories-260K, bit-exact RTL over 24 forward
passes; INT8 vs FP32: 90.0% top-1 agreement, perplexity 3.66 vs 3.45 (held-out
stories). 72,602 -> 5,099 cycles/token (4 -> 64 lanes plus zero-copy operands,
parallel attention, folded RoPE, 8-wide RMSNorm). Per-module resources and the extrapolation
(about 78K LUT, 631 DSP at context 16) are in docs/EFFICIENCY_GAINS.md, G1-G7.
An on-chip generation loop (G9: prompt buffer, `max_new_tokens`, optional EOS; the
host issues one `start` per request instead of one per token) adds 5 cycles per token
+ 2 (122,498 vs 122,376 cycles for 24 passes) with bit-identical logits and about 0.3-0.5%
of the design's LUTs; the host-side time it saves is not measured. Prompt passes before the last can skip the
classifier (G10, optional): 540 cycles each at 64 lanes, 6.4% of a request with a 40-token prompt.
Computing 4 output rows per matvec cycle from re-banked (not duplicated) weights (G11, `ROWS` = 4) takes
the core from 5,099 to 1,985 cycles/token, bit-exact, for +12.5K LUT and +213 DSP in the matvec
(Yosys estimates); the largest remaining op is attention. Carrying the prompt through the matvec in batches
(G12) takes a further 10% (5-token prompt) to 33% (40-token prompt) off a request, but costs linear area
(66K LUT and 1,137 DSP for the matvec at 4 tokens): it only pays for prompt-heavy use.

## 6. Limitations and next steps

* The feature buffers are multi-ported in the behavioural RTL. The next step
  is a channel-last (HWC) wide-word buffer, so one BRAM read delivers L
  channels of a pixel; the tap table already supports any address pattern.
* The 32x32 resource and clock numbers are Yosys estimates and an assumed 200 MHz.
  Vivado covers only the reduced profiles above, with virtual I/O and no board.
* The Tiny GPT attention unit keeps K/V in registers (no BRAM/URAM mapping), and
  stories15M is verified in the Python reference only. Two Vivado synthesis attempts
  of the GPT stopped before producing reports.

## References

Krizhevsky, Sutskever, Hinton. ImageNet classification with deep CNNs. NeurIPS 2012.
LeCun, Bottou, Bengio, Haffner. Gradient-based learning applied to document recognition. Proc. IEEE 1998.
Chen, Emer, Sze. Eyeriss: a spatial architecture for energy-efficient dataflow for CNNs. ISCA 2016.
Alwani, Chen, Ferdman, Milder. Fused-layer CNN accelerators. MICRO 2016.
Jacob et al. Quantization and training of neural networks for efficient integer-arithmetic-only inference. CVPR 2018.
Xilinx WP486. Deep learning with INT8 optimization on Xilinx devices. 2017.
