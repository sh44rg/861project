# Scope of literature comparisons

The CNN uses output-stationary partial sums. Eyeriss is a row-stationary spatial dataflow; the two should not be described as the same architecture. [Primary Eyeriss publication](https://hdl.handle.net/1721.1/102369).

The historical structured pruning experiment in `python/structured_sparsity.py` applies an L1 penalty to conv2 BatchNorm scales, removes channels, and fine-tunes the compact FP32 model. It is distinct from the simpler post-training filter-ranking screen in `python/efficiency_experiments.py`. The 89.78% to 86.94% historical slide result belongs to the structured experiment; it was not retrained or exported into the INT8 hardware flow in this audit. [Network Slimming paper](https://arxiv.org/abs/1708.06519).

The fresh W8/W6/W4 evaluation is a uniform weight-precision screen over 256 validation images, with INT8 activations. HAQ uses reinforcement learning and hardware feedback to select precision policies; this project screen does not reproduce that search. The updated slide labels it as inspiration. [HAQ paper](https://arxiv.org/abs/1811.08886).

The SCNN figure is an independence-based sparsity opportunity estimate. The Eyeriss-v2-labeled HWC experiment counts candidate wide-word reads analytically. Neither establishes an implemented sparse accelerator, Eyeriss-v2 interconnect, synthesized bank layout, or measured energy saving.
