# Presentation plan (15-20 min including Q&A)

Three speakers, about 4 minutes each, then questions. Every member should be
able to answer any question below; marks are per student.

## Slides

| # | Slide | Speaker | Content |
|---|---|---|---|
| 1 | Title | A | Generic INT8 CNN accelerator on the Alveo U250; three models, one RTL |
| 2 | Workloads | A | Table: MLP / LeNet-5 / AlexNet; MNIST and CIFAR-10; MACs, weights, float vs INT8 accuracy |
| 3 | Integer contract | A | Per-channel INT8 weights, static activation scales, requantisation formula, BN folding, 32-bit overflow proof |
| 4 | Architecture | B | Block diagram: descriptor ROM, MAC engine (32x32), pool_fuse, ping-pong buffers; FC as 1x1 conv |
| 5 | MAC engine pipeline | B | Five stages; tap table instead of dividers; shared activation reads across P channels; balanced adder trees |
| 6 | Decisions | B | One generic engine vs per-model controllers; output stationary; one SLR; 32x32 vs 64x16 (read ports) |
| 7 | Optimisations | C | Ablation chart (docs/figures/ablation.png): 1x → 14x → 411x → 810x → 1,014x on AlexNet |
| 8 | Design space | C | Sweep chart (docs/figures/sweep.png); utilisation stays above 93% on AlexNet up to 4,096 multipliers |
| 9 | Verification | C | Every layer checked; 600/600 images, 200/200 random layers, second simulator, cycle model exact |
| 10 | Resources | C | Per-module Yosys table and full-design extrapolation as % of one SLR; Vivado results for the reduced L=8, P=1 profiles (LUTRAM, routed MLP at 8 ns) |
| 11 | Limitations / next | A | Feature-buffer layout (HWC wide words), Tiny GPT (second workload: calibration, 72,602 -> 5,099 cycles/token, on-chip token loop for +5 cycles/token, 4-row matvec: 1,985 cycles/token, prompt batching), INT8 DSP packing (-44% DSP) |
| 12 | Live demo | all | `python3 python/demo.py --model alexnet --index <instructor's choice>` |

## Likely questions, and short answers

**Why 32x32 and not 64x16 or bigger?** Same multipliers, AlexNet 2% faster at
32x32, and half the activation-buffer read ports (256 vs 512 BRAM36 if
replicated per lane; 512 does not fit one SLR). Bigger arrays still scale on
AlexNet (4,096 multipliers: 23,281 cycles, 93.6% utilisation) but no longer
help LeNet-5, which is too small to fill them.

**Why is LeNet-5's utilisation low (29%)?** It has only 0.42 M MACs, 6 and 16
output channels (fewer than P = 32), and 25-tap first-layer kernels. The array
is sized for AlexNet, where utilisation is 98.8%.

**How do you know the hardware is right?** The testbench checks every layer's
whole output buffer against the PyTorch integer model, on 600 random test
images and 200 random layer shapes, in two simulators.

**Why does INT8 match float so closely?** Per-output-channel weight scales,
BatchNorm folded before quantisation, and a percentile for activation scales
chosen on held-out data. The gap is within ±0.1 point on all three models.

**Explain the requantisation.** `acc*M` with a 31-bit multiplier `M`, add
`2^(S-1)` to the magnitude, shift right by `S`, restore the sign, clamp to
[-128, 127], then ReLU. The same function is in qnet.py and requant_relu.sv.

**Can the accumulator overflow?** No. `qnet.check_accumulator_bound` proves
`sum|w| * 128 + |b| < 2^31` for every output channel of every layer, so 32
bits are enough.

**What is fused pooling exactly?** Each conv output is compared into every
pool window that contains it when it is written. The first contributor of a
window overwrites; later ones keep the maximum. The full-resolution map is
never stored, and rows and columns no window reads are not computed.

**Is the descriptor ROM a program?** No. It is fixed before synthesis, like
weights; the run-time input is only the image.

**Where do the weights go on the U250?** 1.31 M INT8 weights in 32x32-wide rows
fill 114 URAM (36% of one SLR's URAM).

**What is not finished?** The feature buffers are multi-ported in the
behavioural model; a physical build needs a banked or channel-last wide-word
buffer. Latency figures assume 200 MHz; the routed MLP (L=8, P=1, virtual I/O) met
timing at 8 ns (125 MHz) but not at 6 ns or 4 ns, the default 32x32 array has no Vivado
run, and GPT synthesis did not finish.

**Which ideas are yours?** Shared activation reads across output channels,
the flattened channel x kernel reduction, the precomputed tap table, and the
32x32 vs 64x16 read-port argument. Output-stationary dataflow (Eyeriss) and
layer fusion (Alwani et al.) are adopted and cited.
