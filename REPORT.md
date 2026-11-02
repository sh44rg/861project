# Project report: INT8 CNN and Tiny GPT accelerator

**Snapshot:** 3 November 2026 · **FPGA target:** Alveo U250, `XCU250-FIGD2104-2L-E`

This report consolidates the project design, trained model specifications, optimization experiments, research references, performance results, synthesis evidence, and remaining hardware checks. The project contains one parameterized INT8 CNN accelerator for three trained vision models and a separate Llama-style TinyStories transformer RTL prototype.

## Executive summary

- The MLP, LeNet-5, and CIFAR-10 AlexNet adaptation use the same CNN RTL. Their INT8 RTL outputs match the integer reference at every layer in the reported regression runs.
- Full-test-set model accuracy is 98.28% for MLP, 99.23% for LeNet-5, and 89.85% for AlexNet. INT8/FP32 class agreement is 99.98%, 99.95%, and 99.48%, respectively.
- The default CNN array is `L=32, P=32`. Behavioral cycle counts are 137, 1,396, and 88,206 cycles/image. Latencies derived at an assumed 200 MHz are 0.685 µs, 6.98 µs, and 441.03 µs; these are not U250 measurements.
- The 32×32 INT8 DSP-packing synthesis screen reduced MAC-engine DSP estimates from 1,152 to 640, with a 7.4% LUT increase in that Yosys run.
- TinyStories-260K is bit-exact against its integer reference over multi-token generation. The latest calibration evaluation reports 89.78% next-token top-1 agreement and perplexity 3.6657, versus 3.4533 for FP32. Stories15M has software-reference results only; it has not run in RTL.
- Vivado synthesis and routing cover reduced CNN profiles with virtual I/O constraints. There is no completed full-design Transformer Vivado report, U250 card run, or board power/energy measurement.

## Design and workloads

### CNN accelerator

`rtl/cnn_accel.sv` runs all three vision models using a layer-descriptor ROM. The Python compiler emits descriptors, tap tables, INT8 weight rows, requantization coefficients, and expected outputs. The datapath uses ping-pong feature buffers, a five-stage MAC pipeline, `L` input lanes, `P` output-channel parallelism, 32-bit accumulators, INT8 requantization, and optional fused max-pooling. Fully connected layers reuse the convolution engine as 1×1 convolutions.

The stream wrapper accepts an INT8 image and returns a class index. It is an internal simulation/synthesis boundary; it does not include PCIe, XDMA, a card shell, or a host driver.

### Transformer prototype

`rtl/transformer_top.sv` contains a shared matvec engine, sequencer, attention/KV-cache path, RoPE, RMSNorm, and integer lookup tables. `rtl/transformer_generate_top.sv` and `rtl/generate_ctrl.sv` add a prompt buffer and on-chip prompt/generation loop. `ROWS` computes multiple output rows per matvec group; `BATCH` applies one weight read to multiple prompt tokens. The prompt interface is a set of ports, not a finished host register interface.

## Model specifications and checkpoint sizes

The CNN models were trained in this project. Accuracy comparisons below use their own FP32 checkpoints; these are not comparisons against canonical pretrained MLP, LeNet-5, or AlexNet checkpoints. BatchNorm is folded into the exported convolution/FC weights.

| Model | Input and topology | Parameters / INT8 weights | MACs per image | FP32 checkpoint | INT8 export |
|---|---|---:|---:|---:|---:|
| MLP | MNIST 1×28×28; FC 784→128→64→10 | 109,184 | 109,184 | 445,319 B | 102,185 B |
| LeNet-5 | MNIST 1×28×28; conv 1→6, 5×5 + pool; conv 6→16, 5×5 + pool; FC 400→120→84→10 | 61,470 | 416,520 | 258,881 B | 62,936 B |
| AlexNet adaptation | CIFAR-10 3×32×32; five conv layers (64, 128, 192, 192, 128 channels), 3×3/2 overlapping pools; FC 1,152→256→128→10 | 1,312,704 | 89,257,216 | 5,285,464 B | 1,180,570 B |

The INT8 exports are 77.1%, 75.7%, and 77.7% smaller than the recorded FP32 checkpoint files. File-size reduction reflects serialization and precision; it is not a measurement of FPGA memory use.

| Model | Dataset test size | FP32 accuracy | INT8 accuracy | INT8/FP32 argmax agreement |
|---|---:|---:|---:|---:|
| MLP | 10,000 MNIST images | 98.28% | 98.28% | 99.98% |
| LeNet-5 | 10,000 MNIST images | 99.22% | 99.23% | 99.95% |
| AlexNet adaptation | 10,000 CIFAR-10 images | 89.79% | 89.85% | 99.48% |

The quantizer uses symmetric per-output-channel INT8 weights, statically calibrated per-tensor activation scales, 32-bit accumulators, and integer requantization. The selected CNN calibration percentile is 99.99, chosen from a held-out validation study.

### TinyStories checkpoints

| Checkpoint | Model shape | Evaluation | Status |
|---|---|---|---|
| TinyStories-260K | 5 layers, dimension 64, hidden dimension 172, 8 query heads / 4 KV heads, vocabulary 512, context 512 | 6,400 held-out tokens; FP32 perplexity 3.4533, INT8 perplexity 3.6657, next-token top-1 agreement 89.78% | Calibration/export and multi-token RTL validation completed |
| Stories15M | 6 layers, dimension 288, hidden dimension 768, 6 heads, vocabulary 32,000, context 256 | 1,152 positions; FP32 perplexity 2.6101, INT8 perplexity 6.5299, next-token top-1 agreement 63.28% | Python reference only; not run in RTL |

The TinyStories-260K checkpoint is 1,056,540 B and contains 260,032 FP32 parameters. The exported INT8 tensors contain 259,328 unique weight/embedding bytes; tied embedding/classifier storage is duplicated in the current format, giving 292,096 exported INT8 values. The compressed `weights.npz` is 306,192 B.

## Performance metrics

### CNN cycle results

The cycle counts are behavioral simulation/cycle-model results. The 200 MHz latency and throughput columns are derived from those cycles; they exclude host, PCIe, and board overhead.

| Model | Scalar cycles | `L=8, P=4` cycles | Default `L=32, P=32` cycles | Default speed-up vs scalar | Default latency at 200 MHz | MAC utilization at default |
|---|---:|---:|---:|---:|---:|---:|
| MLP | 109,211 | 3,443 | 137 | 797× | 0.685 µs | 77.8% |
| LeNet-5 | 422,879 | 15,765 | 1,396 | 303× | 6.98 µs | 29.1% |
| AlexNet adaptation | 89,453,719 | 2,789,528 | 88,206 | 1,014× | 441.03 µs | 98.8% |

For AlexNet at the default array, conv2 is the largest layer at 45,009 cycles (51% of the image run); conv1+pool is 5,775 cycles. The final fused-pool feature-buffer sizes are 1,024 B for MLP, 1,176 B for LeNet-5, and 14,400 B for AlexNet.

### Regression snapshot

The checked-in 200-image regression records every layer's INT8 output and the final class. These sample accuracies are distinct from the full 10,000-image model accuracies above.

| Workload | Images/shapes | Bit-exact | Hardware class accuracy on sample |
|---|---:|---:|---:|
| MLP random-image regression | 200 | 200/200 | 98.5% |
| LeNet-5 random-image regression | 200 | 200/200 | 99.0% |
| AlexNet random-image regression | 200 | 200/200 | 91.0% |
| Icarus MLP cross-check | 16 | 16/16 | 100% |
| Icarus LeNet-5 cross-check | 16 | 16/16 | 100% |
| Icarus AlexNet cross-check | 8 | 8/8 | 100% |
| Random layer geometries over six array configurations | 200 | 200/200 | — |

A final `make test` run on 3 November 2026 passed all 70 Python tests, the pooling benches, the 8-image CNN smoke regressions, the 40-case random-layer regression, and the transformer RTL target. The smoke regressions were bit-exact; AlexNet classified 5/8 correctly (62.5%), a small random sample rather than the full-test accuracy. The TinyStories calibration/export, demo, base RTL test, on-chip-loop test, 4-row tests, 5-token batch test, and Yosys resource estimates also completed. GPT RTL checks matched every INT8 logit. The run log is generated under `build/` when validation is run.

### Laptop CPU, iGPU, and dGPU comparison

FP32 AlexNet, fixed batch of 16 CIFAR-10 test images, 5 warm-up batches and 30 timed batches per backend. Runtime versions were PyTorch 2.15.0+cu134 / CUDA 13.4, OpenVINO 2026.4.1, and Python 3.14.8. Every backend agreed with PyTorch CPU on the 16 classes. OpenVINO compilation took 63.97 ms on CPU, 270.42 ms on the iGPU, and 164.36 ms on the dGPU; compile time is separate from the table. This is a latency benchmark; power and energy were not measured.

| Backend | Mean batch latency | p95 | Images/s |
|---|---:|---:|---:|
| PyTorch CPU | 8.423 ms | 8.949 ms | 1,900 |
| PyTorch CUDA, RTX 4060 Laptop GPU | 0.907 ms | 0.932 ms | 17,647 |
| OpenVINO CPU, i7-13650HX | 4.958 ms | 7.462 ms | 3,227 |
| OpenVINO Intel UHD iGPU | 8.012 ms | 8.295 ms | 1,997 |
| OpenVINO RTX 4060 dGPU | 6.113 ms | 6.381 ms | 2,618 |

### Transformer cycle results

After activation calibration and the matvec/attention/RoPE/RMSNorm changes, TinyStories-260K reached 5,099 cycles/token at 64 lanes. `ROWS=4` reduced that to 1,985 cycles/token (47,640 cycles for 24 passes). The corresponding `ROWS=2` result is 3,023 cycles/token (72,552 cycles for 24 passes). These are simulation cycles, not measured clock rates or tokens/s on a card.

| Check | Result |
|---|---|
| Multi-token reference check | Every INT8 logit exact over 24 forward passes |
| Long-context validation | Every INT8 logit exact over 129 passes, reaching position 128; 793,221 core cycles |
| On-chip generation loop | Same tokens/logits as host-driven execution; 122,376 core cycles + 122 loop cycles for 24 passes; loop overhead is 5 cycles/pass + 2. Its controller bench caught all 24 injected faults. |
| Skip classifier on earlier prompt passes | 540 cycles saved per skipped pass at 64 lanes; optional and off by default; 12 injected faults caught |
| Row-parallel matvec fault injection | 18 of 19 mutants caught; the surviving even/odd RoPE swap is equivalent |
| 5-token prompt batching (`64 lanes × 4 rows`) | 47,016 → 42,200 core cycles, about 10% fewer |
| 40-token prompt batching (`64 lanes × 4 rows`) | 134,616 → 90,068 core cycles, about 33% fewer; 30 injected faults caught |
| One-token position-zero test | At 4 lanes, 71,682 cycles; exact against the INT8 reference. This is not a long-context performance result. |

At position zero, the FP32 model predicted token 403 while the INT8 reference and RTL predicted token 1. RTL agreement with the INT8 reference does not imply FP32 quality; the corpus-level quality figures above are the relevant quality evaluation.

## FPGA resource estimates and implementation evidence

### Yosys CNN estimates

Yosys estimates are synthesis estimates, not place-and-route or U250 card measurements. `L` is input/reduction lanes and `P` is output channels processed in parallel.

| MAC engine profile | LUT | FF | DSP48E2 |
|---|---:|---:|---:|
| L=8, P=4 | 5,534 | 1,240 | 48 |
| L=16, P=8 | 15,763 | 2,691 | 160 |
| L=32, P=8 | 26,383 | 3,731 | 288 |
| L=32, P=16 | 50,106 | 7,130 | 576 |
| L=32, P=32 | 97,444 | 13,929 | 1,152 before DSP packing |

The separate Yosys 0.70 DSP-packing comparison for `L=32, P=32` measured 64,011 LUT / 13,929 FF / 1,152 DSP without packing and 68,721 LUT / 13,929 FF / 640 DSP with INT8 packing. The DSP count falls 44.4%, with LUTs increasing 7.4% in that comparison. Tool versions and synthesis scripts differ from the older profile table, so the LUT values should not be combined as one run.

A Yosys whole-design estimate for the AlexNet `L=32, P=32` profile totals about 107,512 LUT, 13,929 FF, and 666 DSP including `pool_fuse`; estimated weight storage is 114 URAM and tap/coefficient storage is 47 BRAM36. The two 14,400 B feature buffers have a simple replicated-read mapping estimate of 256 more BRAM36. This is a model-level estimate, not a completed Vivado implementation.

### Vivado results

The full-core synthesis runs target the U250 part with virtual clocks and virtual I/O. The completed CNN synthesis profile uses `L=8, P=1`, not the default 32×32 array. Replicated feature memories mapped to LUTRAM despite the block-RAM style hint.

| Model/profile | LUT (logic + LUTRAM) | FF | RAMB36 | RAMB18 | DSP | Synthesis WNS at virtual 4 ns | Power evidence |
|---|---:|---:|---:|---:|---:|---:|---|
| MLP, L8/P1 | 4,846 (2,242 + 2,560) | 541 | 32 | 2 | 5 | −2.210 ns | 0.196 W dynamic, 2.948 W static estimate; SAIF coverage 56% |
| LeNet-5, L8/P1 | 17,971 (6,084 + 11,840) | 718 | 16 | 2 | 8 | −10.975 ns | 0.733 W dynamic, 2.958 W static estimate; SAIF coverage 58% |
| AlexNet, L8/P1 | 222,023 (58,133 + 163,840) | 1,147 | 386 | 2 | 8 | −11.012 ns | No valid SAIF/power result |
| AlexNet, L16/P1 | 442,589 (includes 327,680 LUTRAM) | 1,379 | 386 | 2 | 8 | −11.071 ns | Post-synthesis simulation incomplete; partial SAIF invalid |

The MLP route retry had WNS −1.439 ns at 4 ns (47 failing endpoints), −0.171 ns at 6 ns (2 failing endpoints), and +0.480 ns at 8 ns (zero failing endpoints). At 8 ns, Vivado's vectorless low-confidence report estimated 0.098 W dynamic and 2.946 W static. These virtual-constraint results do not establish U250 shell timing or measured board power. MLP/LeNet post-synthesis stream simulations passed; AlexNet post-synthesis simulation did not complete.

### Tiny GPT Yosys module estimates

| Matvec configuration | LUT | FF | DSP |
|---|---:|---:|---:|
| 64 lanes, ROWS=1 | 4,318 | 194 | 72 |
| 64 lanes, ROWS=2 | 8,476 | 264 | 143 |
| 64 lanes, ROWS=4 | 16,787 | 406 | 285 |
| 64 lanes, ROWS=4, BATCH=4 | 66,109 | 1,270 | 1,137 |
| 64 lanes, ROWS=4, BATCH=8 | 130,905 | 2,422 | 2,273 |

These are module-level Yosys estimates. No complete Transformer Vivado utilization, timing, or mapped cache report was produced; the batch datapath also scales resource use quickly.

## Optimizations and experiment outcomes

### Used in the verified path

| Change | Result |
|---|---|
| INT8 quantization, 32-bit accumulators, calibrated activation scales | Used by the CNN RTL; full-test-set accuracy is reported above. |
| CNN L/P parallelism | Input lanes and output-channel parallelism reduce cycles; sweep results are in the generated appendix below. |
| Flatten channel×kernel reductions | Uses otherwise idle lanes in small kernels; included in the compiler and checked against RTL. |
| Fused convolution/ReLU/max-pool and dead-output elimination | Reduces intermediate feature-map writes; AlexNet buffer model falls from 65,536 B to 14,400 B. |
| INT8 DSP packing (C1) | Yosys 0.70: 1,152 → 640 DSP at L32/P32, with 7.4% more LUTs in that comparison. |
| Transformer activation calibration (G1) | Improved the earlier TinyStories-260K top-1 agreement from 1.4% to about 90%; latest evaluation reports 89.78% and perplexity 3.6657. |
| Wider matvec lanes, zero-copy operands, parallel KV-head attention, RoPE folded into QKV, 8-wide RMSNorm (G2–G5, G8) | Cumulative TinyStories-260K result improved from 72,602 to 5,099 cycles/token at 64 lanes (14.2×), with integer-reference checks. |
| On-chip generation controller (G9) | One host `start` per prompt/generation request; same tokens/logits, 5 cycles/pass + 2 controller overhead. Host-side savings remain unmeasured. |
| Skip prompt logits (G10) | Skips final norm/classifier/argmax on earlier prompt passes; 540 core cycles saved per skipped pass at 64 lanes. |
| Row-parallel matvec (G11) | `ROWS=4` reduces 64-lane execution from 5,099 to 1,985 cycles/token; Yosys matvec estimate rises from 4,318 LUT/72 DSP to 16,787 LUT/285 DSP. |
| Prompt batching (G12) | At 64 lanes × 4 rows, 40-token request core cycles fall 33%; batch resource cost is linear and most extra multipliers are idle during generation. |
| Transformer resource/profile analysis (G6/G7) | Yosys module estimates were collected; Stories15M ran through calibration/export/reference only. | No complete Transformer Vivado result; Stories15M has no RTL validation. |
| CNN per-model array analysis (C2) | Existing sweeps show different cycle/resource trade-offs by workload. | Analysis only; the current shared CNN RTL still uses a common array configuration. |

### Tried or screened, not established as hardware gains

| Experiment | Finding | Status |
|---|---|---|
| Direct AlexNet channel pruning | Removing conv2 channels without retraining collapsed validation accuracy (89.45% baseline to 63.28% at 96 channels). | Rejected without retraining. |
| Network Slimming on conv2 | Retained 96/128 channels and fine-tuned; full-test accuracy 89.78% → 86.94%, MACs −15.95%, weights −8.11%. | Small FP32 software experiment; not quantized, compiled, or synthesized. |
| W6/W4 weights (HAQ-inspired screen) | On 256 samples, W6 90.62%, W4 87.11%, W8 89.45%; ideal packed sizes 984,528 B and 656,352 B. | No corresponding CNN RTL arithmetic or full-set evaluation. |
| SCNN-style sparse execution | Only 0.1–1.6% zero weights per layer; independence estimate gives 43.3% potentially zero MAC pairs. | Analytical screen; no sparse storage, routing, or zero-skip datapath. Value/index weights would cost 1.86–2.35× dense storage before row pointers. |
| Eyeriss-v2-inspired HWC/spatial-major read order | Software estimate reduces distinct 32-channel words per reduction from 32 to 1 for conv2–conv5; conv1 mean/max becomes 9/12. | No HWC buffer or matching compiler layout implemented; no FPGA area/timing/power result. |
| INT4 KV-cache capacity | Declared 512-token cache is 163,840 B versus 327,680 B for INT8. | Position-zero checks do not exercise prior cache values; no mapped memory comparison. |
| Stories15M Transformer export/evaluation | Calibration and integer reference run over 1,152 positions. | No RTL run or full hardware resource report. |

## Papers and artifacts that informed the work

| Reference | How it was used or tested here |
|---|---|
| Jacob et al., “Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference,” CVPR 2018. [Paper](https://openaccess.thecvf.com/content_cvpr_2018/html/Jacob_Quantization_and_Training_CVPR_2018_paper.html) | Informed integer-only inference and requantization design. The project does not claim to reproduce the paper's training method exactly. |
| Wang et al., “HAQ: Hardware-Aware Automated Quantization With Mixed Precision,” CVPR 2019. [Paper](https://openaccess.thecvf.com/content_CVPR_2019/html/Wang_HAQ_Hardware-Aware_Automated_Quantization_With_Mixed_Precision_CVPR_2019_paper.html) | Motivated the W6/W4 screen; those precisions are not implemented in the CNN datapath. |
| Liu et al., “Learning Efficient Convolutional Networks Through Network Slimming,” ICCV 2017. [Paper](https://openaccess.thecvf.com/content_iccv_2017/html/Liu_Learning_Efficient_Convolutional_ICCV_2017_paper.html) | Used for a small AlexNet conv2 prune/fine-tune experiment; accuracy fell 2.84 points and no hardware gain was measured. |
| Parashar et al., “SCNN: An Accelerator for Compressed-sparse Convolutional Neural Networks,” ISCA 2017. [Paper](https://arxiv.org/abs/1708.04485) | Motivated the sparse zero-pair screen. No SCNN-style sparse RTL was built. |
| Chen, Emer, and Sze, “Eyeriss: A Spatial Architecture for Energy-Efficient Dataflow for Convolutional Neural Networks,” ISCA 2016. [Author PDF](https://people.csail.mit.edu/emer/media/papers/2016.06.isca.eyeriss_architecture.pdf) | Informed the output-stationary/data-reuse discussion. The project does not implement a full Eyeriss row-stationary PE array. |
| Chen et al., “Eyeriss v2: A Flexible Accelerator for Emerging Deep Neural Networks on Mobile Devices,” 2019. [arXiv](https://arxiv.org/abs/1807.07928) | Motivated the HWC/channel-last memory-access screen; no HWC RTL or energy result exists. |
| Alwani et al., “Fused-layer CNN accelerators,” MICRO 2016. [DOI/paper record](https://doi.org/10.1109/MICRO.2016.7783725) | Motivated fusing convolution with following pooling to reduce intermediate feature-map traffic. The project measures its own RTL/cycle results. |
| Krizhevsky, Sutskever, and Hinton, “ImageNet Classification with Deep Convolutional Neural Networks,” NeurIPS 2012. [Paper](https://papers.nips.cc/paper/4824-imagenet-classification-with-deep-convolutional-neural-networks) | Architectural background for the CIFAR-10 AlexNet adaptation; this project uses its own trained checkpoint and does not claim canonical AlexNet accuracy. |
| TinyStories-260K checkpoint from Karpathy's `tinyllamas` repository. [Repository](https://github.com/karpathy/tinyllamas) | Source of the real small Transformer checkpoint. This is a model artifact, not a research-paper result. |

## Validation limits and remaining work

| Area | Current evidence | Remaining gap |
|---|---|---|
| CNN function | Python suite and behavioral RTL regressions pass; every layer is compared to the integer model. | Sample classification accuracy varies by selected test images; use full-set model metrics for accuracy claims. |
| Feature memories | Full-core stream behavior and Vivado synthesis completed for reduced CNN profiles. | Replicated feature memories map to LUTRAM despite the BRAM hint. A new banking/layout strategy is needed to prove BRAM inference. |
| CNN timing | MLP routed run meets the relaxed virtual 8 ns constraint. | 4 ns and 6 ns constraints fail; virtual I/O is not the U250 shell. Default 32×32 profile has no full Vivado run. |
| CNN power | MLP/LeNet have SAIF-based Vivado estimates; MLP routed 8 ns has a vectorless low-confidence estimate. | No board power or energy. AlexNet post-synthesis simulation did not complete and its partial SAIF is invalid. |
| Transformer quality | TinyStories-260K has 6,400-token calibration/evaluation, exact INT8-reference RTL checks through position 128, and passing 24-token demo plus on-chip, rows, and batch flows. | Stories15M is software-only; TinyStories-260K's FP32/INT8 one-token predictions can differ. |
| Transformer resources/timing | Per-module Yosys estimates exist. | Vivado synthesis attempts stopped before a report/checkpoint. No full design timing, mapped cache, or physical clock result. |
| On-chip generation interface | Controller and integrated simulation pass. | No AXI-Lite/register window, host runtime/driver, hardware run, or host-time measurement. |
| CPU/iGPU/dGPU comparison | FP32 AlexNet batch latency measured on five software backends. | No power/energy comparison; result is specific to one 16-image batch and this laptop. |

## Reproduction and retained machine data

```sh
source .venv/bin/activate
make test
make regress regress-random
make sweep synth
make results
make gpt-data gpt-export gpt-test
```

`make results` regenerates the CNN measurement appendix in this report from the retained JSON results. Machine-readable model metrics, regression runs, sweeps, synthesis estimates, and GPT quality results are retained in `models/*/metrics.json` and `results/*.json`. The original course project brief is retained as `Project_Details2.pdf`.

## Generated CNN measurement appendix

Generated by `python3 python/report.py` from `make results`. Cycle counts come from behavioural simulation of `rtl/cnn_accel.sv` (Verilator for batch runs, cross-checked in Icarus Verilog, see below); resource numbers are Yosys estimates for UltraScale+ (`synth_xilinx -family xcup`) until `scripts/vivado_synth.tcl` is run in Vivado.

### Models and accuracy (full test sets)

| Model | Dataset | MACs/image | INT8 weights | Float acc. | INT8 acc. | INT8 = float argmax |
|---|---|---:|---:|---:|---:|---:|
| MLP 784-128-64-10 | MNIST (10,000) | 109,184 | 109,184 | 98.28% | 98.28% | 99.98% |
| LeNet-5 | MNIST (10,000) | 416,520 | 61,470 | 99.22% | 99.23% | 99.95% |
| AlexNet (CIFAR-10 adaptation) | CIFAR10 (10,000) | 89,257,216 | 1,312,704 | 89.79% | 89.85% | 99.48% |

Activation-scale percentile chosen on a 5,000-image validation split held out of training:

- MLP 784-128-64-10: 99.9: 98.26%, 99.99: 98.28%, 99.999: 98.22%, 100.0: 98.24% (chosen 99.99)
- LeNet-5: 99.9: 99.14%, 99.99: 99.18%, 99.999: 99.16%, 100.0: 99.16% (chosen 99.99)
- AlexNet (CIFAR-10 adaptation): 99.9: 89.92%, 99.99: 90.06%, 99.999: 89.90%, 100.0: 89.82% (chosen 99.99)

### Bit-exact verification

Every run compares **every layer's** INT8 output buffer with the PyTorch integer model.

| Workload | Runs | Bit-exact (all layers) | HW class = PyTorch INT8 | HW accuracy on sample |
|---|---:|---:|---:|---:|
| MLP 784-128-64-10, random test images | 200 | 200/200 | 200/200 | 98.5% |
| LeNet-5, random test images | 200 | 200/200 | 200/200 | 99.0% |
| AlexNet (CIFAR-10 adaptation), random test images | 200 | 200/200 | 200/200 | 91.0% |
| MLP 784-128-64-10, Icarus Verilog cross-check | 16 | 16/16 | 16/16 | 100.0% |
| LeNet-5, Icarus Verilog cross-check | 16 | 16/16 | 16/16 | 100.0% |
| AlexNet (CIFAR-10 adaptation), Icarus Verilog cross-check | 8 | 8/8 | 8/8 | 100.0% |
| Random layer shapes (k 1-11, stride 1-3, pad 0-2, 4 pool types, 6 array configs) | 200 | 200/200 | - | - |

### Ablation: MLP 784-128-64-10 (109,184 MACs)

Same RTL; each row adds one optimisation. Bit-exact rows were simulated; 'model' rows use the exact cycle model, which matched every simulated row.

| | Configuration | Multipliers | Cycles | Speed-up | MAC utilisation | Feature buffer | Check |
|---|---|---:|---:|---:|---:|---:|---|
| A0 | Scalar baseline: 1 multiplier, separate pool pass | 1 | 109,211 | 1.0x | 100.0% | 1,024 B | bit-exact |
| A1 | + 32 lanes over one channel's kernel taps | 32 | 3,503 | 31.2x | 97.4% | 1,024 B | bit-exact |
| A2 | + 32 output channels share each activation read | 1024 | 137 | 797.2x | 77.8% | 1,024 B | bit-exact |
| A3 | + flattened channel x kernel reduction | 1024 | 137 | 797.2x | 77.8% | 1,024 B | bit-exact |
| A4 | + fused max-pool with dead-output elimination | 1024 | 137 | 797.2x | 77.8% | 1,024 B | bit-exact |

Array sweep of the final design (MLP 784-128-64-10):

| L x P | Multipliers | Cycles | Speed-up vs scalar | Utilisation | Latency @ 200 MHz | Images/s @ 200 MHz |
|---|---:|---:|---:|---:|---:|---:|
| 8 x 4 | 32 | 3,443 | 32x | 99.1% | 17.2 us | 58,089 |
| 16 x 8 | 128 | 883 | 124x | 96.6% | 4.4 us | 226,501 |
| 32 x 8 | 256 | 463 | 236x | 92.1% | 2.3 us | 431,965 |
| 32 x 16 | 512 | 245 | 446x | 87.0% | 1.2 us | 816,327 |
| 32 x 32 | 1024 | 137 | 797x | 77.8% | 0.7 us | 1,459,854 |
| 64 x 16 | 1024 | 140 | 780x | 76.2% | 0.7 us | 1,428,571 |
| 64 x 32 | 2048 | 84 | 1300x | 63.5% | 0.4 us | 2,380,952 |
| 128 x 16 | 2048 | 88 | 1241x | 60.6% | 0.4 us | 2,272,727 |
| 128 x 32 | 4096 | 58 | 1883x | 46.0% | 0.3 us | 3,448,276 |

### Ablation: LeNet-5 (416,520 MACs)

Same RTL; each row adds one optimisation. Bit-exact rows were simulated; 'model' rows use the exact cycle model, which matched every simulated row.

| | Configuration | Multipliers | Cycles | Speed-up | MAC utilisation | Feature buffer | Check |
|---|---|---:|---:|---:|---:|---:|---|
| A0 | Scalar baseline: 1 multiplier, separate pool pass | 1 | 422,879 | 1.0x | 98.5% | 4,704 B | bit-exact |
| A1 | + 32 lanes over one channel's kernel taps | 32 | 17,861 | 23.7x | 72.9% | 4,704 B | bit-exact |
| A2 | + 32 output channels share each activation read | 1024 | 3,082 | 137.2x | 13.2% | 4,704 B | bit-exact |
| A3 | + flattened channel x kernel reduction | 1024 | 2,982 | 141.8x | 13.6% | 4,704 B | bit-exact |
| A4 | + fused max-pool with dead-output elimination | 1024 | 1,396 | 302.9x | 29.1% | 1,176 B | bit-exact |

Array sweep of the final design (LeNet-5):

| L x P | Multipliers | Cycles | Speed-up vs scalar | Utilisation | Latency @ 200 MHz | Images/s @ 200 MHz |
|---|---:|---:|---:|---:|---:|---:|
| 8 x 4 | 32 | 15,765 | 27x | 82.6% | 78.8 us | 12,686 |
| 16 x 8 | 128 | 4,088 | 103x | 79.6% | 20.4 us | 48,924 |
| 32 x 8 | 256 | 2,074 | 204x | 78.4% | 10.4 us | 96,432 |
| 32 x 16 | 512 | 1,460 | 290x | 55.7% | 7.3 us | 136,986 |
| 32 x 32 | 1024 | 1,396 | 303x | 29.1% | 7.0 us | 143,266 |
| 64 x 16 | 1024 | 1,199 | 353x | 33.9% | 6.0 us | 166,806 |
| 64 x 32 | 2048 | 1,165 | 363x | 17.5% | 5.8 us | 171,674 |
| 128 x 16 | 2048 | 1,068 | 396x | 19.0% | 5.3 us | 187,266 |
| 128 x 32 | 4096 | 1,049 | 403x | 9.7% | 5.2 us | 190,658 |

### Ablation: AlexNet (CIFAR-10 adaptation) (89,257,216 MACs)

Same RTL; each row adds one optimisation. Bit-exact rows were simulated; 'model' rows use the exact cycle model, which matched every simulated row.

| | Configuration | Multipliers | Cycles | Speed-up | MAC utilisation | Feature buffer | Check |
|---|---|---:|---:|---:|---:|---:|---|
| A0 | Scalar baseline: 1 multiplier, separate pool pass | 1 | 89,453,719 | 1.0x | 99.8% | 65,536 B | cycle model |
| A1 | + 32 lanes over one channel's kernel taps | 32 | 6,286,783 | 14.2x | 44.4% | 65,536 B | bit-exact |
| A2 | + 32 output channels share each activation read | 1024 | 217,691 | 410.9x | 40.0% | 65,536 B | bit-exact |
| A3 | + flattened channel x kernel reduction | 1024 | 110,423 | 810.1x | 78.9% | 65,536 B | bit-exact |
| A4 | + fused max-pool with dead-output elimination | 1024 | 88,206 | 1014.1x | 98.8% | 14,400 B | bit-exact |

Array sweep of the final design (AlexNet (CIFAR-10 adaptation)):

| L x P | Multipliers | Cycles | Speed-up vs scalar | Utilisation | Latency @ 200 MHz | Images/s @ 200 MHz |
|---|---:|---:|---:|---:|---:|---:|
| 8 x 4 | 32 | 2,789,528 | 32x | 100.0% | 13947.6 us | 72 |
| 16 x 8 | 128 | 697,440 | 128x | 100.0% | 3487.2 us | 287 |
| 32 x 8 | 256 | 352,600 | 254x | 98.9% | 1763.0 us | 567 |
| 32 x 16 | 512 | 176,336 | 507x | 98.9% | 881.7 us | 1,134 |
| 32 x 32 | 1024 | 88,206 | 1014x | 98.8% | 441.0 us | 2,267 |
| 64 x 16 | 1024 | 90,126 | 993x | 96.7% | 450.6 us | 2,219 |
| 64 x 32 | 2048 | 45,100 | 1983x | 96.6% | 225.5 us | 4,435 |
| 128 x 16 | 2048 | 46,489 | 1924x | 93.7% | 232.4 us | 4,302 |
| 128 x 32 | 4096 | 23,281 | 3842x | 93.6% | 116.4 us | 8,591 |

### Per-layer profile: AlexNet at the default L=32, P=32

| Layer | Cycles | Share | MACs | Utilisation |
|---|---:|---:|---:|---:|
| conv1+pool | 5,775 | 6.5% | 4,915,200 | 83.1% |
| conv2+pool | 45,009 | 51.0% | 46,080,000 | 100.0% |
| conv3 | 10,593 | 12.0% | 10,838,016 | 99.9% |
| conv4 | 15,885 | 18.0% | 16,257,024 | 99.9% |
| conv5+pool | 10,593 | 12.0% | 10,838,016 | 99.9% |
| fc6 | 297 | 0.3% | 294,912 | 97.0% |
| fc7 | 41 | 0.0% | 32,768 | 78.0% |
| fc8 | 13 | 0.0% | 1,280 | 9.6% |

### Per-module synthesis (Yosys 0.66, UltraScale+ cells)

| Module | Parameters | LUT | FF | DSP48E2 | CARRY |
|---|---|---:|---:|---:|---:|
| requant_relu | - | 777 | 0 | 4 | 71 |
| pool_fuse | P=8 | 1,486 | 0 | 4 | 254 |
| pool_fuse | P=16 | 2,869 | 0 | 11 | 486 |
| pool_fuse | P=32 | 5,681 | 0 | 26 | 950 |
| mac_engine | L=8, P=4 | 5,650 | 1,240 | 32 | 701 |
| mac_engine | L=16, P=8 | 16,418 | 2,691 | 96 | 1,513 |
| mac_engine | L=32, P=8 | 27,437 | 3,731 | 160 | 2,169 |
| mac_engine | L=32, P=16 | 52,141 | 7,130 | 320 | 3,713 |
| mac_engine | L=32, P=32 | 101,831 | 13,929 | 640 | 6,801 |
| mac_engine | L=64, P=16 | 100,320 | 11,258 | 576 | 5,793 |

### Full-design estimate on the Alveo U250 (AlexNet memory images)

Logic = mac_engine + pool_fuse (Yosys). ROMs are mapped by width and depth: weights to URAM (72 b x 4096), tap table and coefficients to BRAM36 (72 b x 512). Percentages are of one SLR (332K LUT, 500 BRAM36, 320 URAM, 2,877 DSP).

| L x P | LUT | FF | DSP | URAM (weights) | BRAM36 (taps + coef) | Feature buffers | BRAM36 if replicated per read lane |
|---|---:|---:|---:|---:|---:|---:|---:|
| 16 x 8 | 17,904 (5.4%) | 2,691 | 100 (3.5%) | 45 (14.1%) | 16 (3.2%) | 2 x 14,400 B | 128 (25.6%) |
| 32 x 8 | 28,923 (8.7%) | 3,731 | 164 (5.7%) | 58 (18.1%) | 23 (4.6%) | 2 x 14,400 B | 256 (51.2%) |
| 32 x 16 | 55,010 (16.6%) | 7,130 | 331 (11.5%) | 57 (17.8%) | 31 (6.2%) | 2 x 14,400 B | 256 (51.2%) |
| 32 x 32 | 107,512 (32.4%) | 13,929 | 666 (23.1%) | 114 (35.6%) | 47 (9.4%) | 2 x 14,400 B | 256 (51.2%) |
| 64 x 16 | 103,189 (31.1%) | 11,258 | 587 (20.4%) | 114 (35.6%) | 45 (9.0%) | 2 x 14,400 B | 512 (102.4%) |

The feature buffers are modelled behaviourally as multi-ported RAM (L reads plus the fused-pool read-modify-writes per cycle). The last column is the cost of the simplest physical mapping, one BRAM copy per read lane per buffer: it grows with L, which is why the default array is 32 x 32 rather than 64 x 16 (same multipliers, half the copies). A channel-last wide-word buffer would remove the replication; see REPORT.md, 'Limitations'.
