# First-pass efficiency experiments

Date: 2026-10-31

The first pass targets the CIFAR-10 AlexNet adaptation. The runner is
[`python/efficiency_experiments.py`](../python/efficiency_experiments.py); its
machine-readable output is `build/efficiency/alexnet_first_pass.json`.

## Setup and baseline

The checked-in INT8 model has 89,257,216 MACs, 1,312,704 weights, and 88,206
estimated cycles at L=32, P=32. The 88,206 figure is the project's cycle model,
not a measured FPGA latency. The screening run evaluated 256 examples sampled
from the training-held-out validation split (seed 861); baseline accuracy was
89.45%. The NumPy integer reference matched the existing compiled reference
prediction for test image 1234.

This initial screen used NumPy and did not include Network Slimming training,
RTL synthesis, or power measurements. A later small GPU fine-tuning run is
reported below. Mixed precision starts from the checked-in INT8 weights,
leaves activations at INT8, and reports ideal packed weight sizes. HWC and
sparse results are analytical screens; neither has been synthesized or
measured for power.

## Structured conv2 channel pruning

Conv2 output filters were ranked by INT8 weight L1 norm; the lowest-ranked
filters were removed, and the matching conv3 input weights were sliced. The
compiler cycle model predicts meaningful savings, but accuracy collapses
without retraining:

| Conv2 channels retained | Validation accuracy | MACs | Weights | L=32, P=32 cycles |
|---:|---:|---:|---:|---:|
| 128 (baseline) | 89.45% | 89.26M | 1.313M | 88,206 |
| 96 | 63.28% | 75.03M | 1.206M | 74,310 |
| 64 | 31.25% | 60.80M | 1.100M | 60,414 |
| 32 | 7.81% | 46.57M | 0.993M | 46,518 |

This ranking-only screen is not a viable compressed model. A proper Network
Slimming experiment needs an L1 penalty on BatchNorm channel scales during
training, channel removal, then fine-tuning and a full test-set evaluation.

## Mixed weight precision

| Weight policy | Validation accuracy | Ideal packed weight bytes |
|---|---:|---:|
| W8 baseline | 89.45% | 1,312,704 |
| Uniform W6 | 90.62% | 984,528 |
| Uniform W4 | 87.11% | 656,352 |

On this small subset, W6 retained baseline-level accuracy and W4 lost 2.34
percentage points. The apparent W6 gain is sampling noise until a larger
validation/test evaluation confirms it. Single-layer W4 screening found the
largest accuracy drop when quantizing conv1 (layer 0); conv2 (layer 1) lost
0.39 points; the other layers ranged from baseline to +1.17 points on this
small subset. This suggests mixed precision is worth a larger,
better-calibrated sweep.

The byte counts assume bit-packed weights. The current ROM and multiplier
datapath are INT8, so these bytes are not yet realized on the FPGA. No cycle or
energy benefit is claimed until the RTL supports the chosen precision.

## SCNN-style sparse execution screen

Across layers, INT8 weight zero fractions are only 0.1%–1.6%. Storing these
weights as value-plus-index entries would cost an estimated 1.86–2.35 times the
dense weight bits before row-pointer overhead, so weight sparsity alone is a
poor compression target for this checkpoint.

Input activation zero fractions are 0.6%, 30.8%, 38.4%, 69.8%, 74.0%, 36.6%,
68.0%, and 49.8% from conv1 through fc8. Combining measured activation zeros
with weight zeros under an independence assumption gives a MAC-weighted
**43.3% potential zero-pair skip fraction** (about 38.6M of 89.3M MACs). This
is an opportunity estimate, not a cycle prediction: actual zero coordinates
are correlated, and the RTL currently has no sparse compaction or zero-skipping
path. SCNN-style activation compression and matched weight/activation routing
would be needed to turn this into measured savings.

## Eyeriss-v2-inspired HWC read screen

The compiler currently orders convolution reductions as input-channel-major,
then kernel row/column. The following estimate counts distinct wide HWC words
per 32-term reduction group. It assumes each word supplies 32 adjacent input
channels at one pixel and reorders terms spatial-major, then channel-tile-major.

| Layer | Existing CHW lane reads | HWC with current tap order (mean / max) | HWC with spatial-major taps (mean / max) |
|---|---:|---:|---:|
| conv1 | 32 | 20.3 / 25 | 9 / 12 |
| conv2 | 32 | 25 / 25 | 1 / 1 |
| conv3 | 32 | 9 / 9 | 1 / 1 |
| conv4 | 32 | 9 / 9 | 1 / 1 |
| conv5 | 32 | 9 / 9 | 1 / 1 |

This supports testing channel-last storage with spatial-major tap/weight packing.
The estimate counts read words, not BRAM blocks: wide-word width, bank conflicts,
pool-fusion read-modify-writes, and timing still need an RTL implementation and
Vivado synthesis. It does not claim an energy reduction.

## Network Slimming fine-tune

After a CUDA-enabled PyTorch environment became available, a small
Network Slimming experiment trained AlexNet's conv2 BatchNorm scale parameters
with an L1 penalty, retained 96 of 128 channels, compacted the conv2/conv3
weights, and fine-tuned the compact model. It used seed 861, 5,000 training
examples, two regularization epochs and two fine-tuning epochs, with gamma L1
coefficient 0.001.

| Model | Validation accuracy | Full test accuracy | MACs | Weights |
|---|---:|---:|---:|---:|
| Baseline | 90.2% | 89.78% | 89,257,216 | 1,312,704 |
| Conv2 96 channels, after fine-tuning | 86.9% | 86.94% | 75,027,712 | 1,206,208 |
| Change | -3.3 pp | -2.84 pp | -15.95% | -8.11% |

The un-fine-tuned pruned model scored 21.3% validation accuracy, showing why
channel removal needs fine-tuning. The compact model is currently an FP32
software checkpoint: it has not been quantized, passed through the RTL
compiler, or synthesized. This short run on a subset is evidence that the
workflow executes, not a converged accuracy/efficiency result.

## Next experiment

Repeat Network Slimming with longer training and several retained-channel
targets, then quantize and compile the best checkpoint. Evaluate W6/W4 on the
full validation set. For the RTL path, implement HWC feature buffers and
spatial-major packing, then compare bit-exact outputs, BRAM use, timing, and
activity-based power against the CHW baseline. Add sparse zero-skipping only
if measured activation sparsity justifies its indexing and control cost.

## Papers

- Liu et al., [Learning Efficient Convolutional Networks through Network
  Slimming](https://openaccess.thecvf.com/content_ICCV_2017/papers/Liu_Learning_Efficient_Convolutional_ICCV_2017_paper.pdf), ICCV 2017.
- Wang et al., [HAQ: Hardware-Aware Automated Quantization with Mixed
  Precision](https://openaccess.thecvf.com/content_CVPR_2019/papers/Wang_HAQ_Hardware-Aware_Automated_Quantization_With_Mixed_Precision_CVPR_2019_paper.pdf), CVPR 2019.
- Chen et al., [Eyeriss v2: A Flexible Accelerator for Emerging Deep Neural
  Networks on Mobile Devices](https://arxiv.org/abs/1807.07928), 2019.
- Parashar et al., [SCNN: An Accelerator for Compressed-sparse Convolutional
  Neural Networks](https://arxiv.org/abs/1708.04485), ISCA 2017.
