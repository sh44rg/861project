# Design notes for the report

These are measured results and the decision/optimization split. Cycle counts are Icarus Verilog behavioral simulations, not synthesized timing.

## Models and datasets

Three inference workloads share one integer arithmetic contract:

| Workload | Dataset | What is simulated |
| --- | --- | --- |
| Llama-style transformer | TinyStories via llama2.c checkpoints, plus a deterministic demo model | Integer reference for a checkpoint forward pass. The demo geometry also has a bit-exact RTL token pipeline. |
| LeNet-style CNN | MNIST digits, 28×28 | Full image through conv, pool, FC, and logits. PyTorch, NumPy, and RTL match bit-exactly. |
| Width-scaled AlexNet | MNIST resized to 64×64×3 | Full image through the torchvision conv/pool schedule and three FC layers. PyTorch integer conv, NumPy, and RTL match bit-exactly. |

The LeNet is two valid 3×3 convolutions (8 then 16 channels), two floor-mode 2×2 pools, a 400→64 ReLU FC layer, and a 64→10 classifier. It has 27,464 INT8 weights. On the saved quantization, the first 1,000 MNIST test images give 98.2% float accuracy, 98.2% INT8 accuracy, and 100% argmax agreement.

The AlexNet uses the single-tower schedule: 11×11 stride 4 pad 2, 3×3 stride 2 pool, 5×5 pad 2, pool, three 3×3 pad 1 convolutions, pool, then FC 64, 64, 10. Implemented channel counts are 4, 8, 16, 16, 16. Torchvision AlexNet is 64, 192, 384, 256, 256 on a 224×224 input and ends in a 6×6 map; this network’s 64×64 input produces maps of 15, 7, and 1, so the classifier sees 16 activations. There is no local-response normalization and no dropout. It has 13,772 INT8 weights and 423,500 MACs. On the first 1,000 test images: 92.9% float accuracy, 93.0% INT8 accuracy, 99.4% argmax agreement.

The transformer path still reads real `stories260K` headers and runs the integer model. The RTL token pipeline is the demo geometry only: dimension 16, hidden 32, 2 layers, 4 heads, 2 KV heads, vocabulary 32, and sequence 16. stories260K and stories15M stay on the Python reference.

## Decision: one INT8 contract

Weights are symmetric INT8, one scale per output channel. Activations use a static per-tensor scale taken from the 99.9th percentile of a 1,024-image calibration pass. Accumulators are wide integers. The output is

`clamp(symmetric_round(acc * M / 2^S))`

with bias added in accumulator units before that step. RMSNorm gains in the transformer are folded into the next matrix. CNN ReLU is applied after this clip.

A separate 2,000-image check of the 99th, 99.9th, and 100th percentiles changed INT8 accuracy by at most 0.1 point. The percentile is therefore not a meaningful accuracy optimization on this network; the per-tensor scale is kept because it needs no runtime max search.

## Decision: streaming engines, reused across layers

Each CNN controller runs one image through a single conv engine, a single pool engine, and a single FC engine. Every layer reuses those three engines; the controller only changes their configuration. Feature maps ping-pong between two memories. Kernel size, stride, and padding are layer configuration, so LeNet’s 3×3 stride-1 pool-2 path and AlexNet’s 11×11 stride-4 and 3×3 stride-2 pools share the datapath.

The transformer uses the same idea for the matrix path: one `matvec_stream` and the `op_sequencer` operation list. RMSNorm and RoPE are also single reused units. Attention is the exception. Each `attention_unit` keeps one KV-head cache and has no layer address, so `transformer_top` instances one unit per layer and KV head (four units on the demo model). A shared pair would let layer 1 overwrite layer 0 at the same position, and the next token would attend to the wrong keys.

`make demo` packs the lane banks, coefficients, embedding, RoPE tables, and SiLU table into `build/demo/top/`. `make test-rtl` runs `tb_transformer_top` on prompt tokens 1, 7, 3 and then three greedy steps. The argmaxes are 1, 0, 3, 3, 3, 3. Logits after the first token and after the full prompt match `python/ref_int.py`. Icarus measures these cycle counts:

| Forward | Token in | Argmax | Cycles |
| --- | ---: | ---: | ---: |
| 0 | 1 | 1 | 2,133 |
| 1 | 7 | 0 | 2,149 |
| 2 | 3 | 3 | 2,165 |
| 3 | 3 | 3 | 2,181 |
| 4 | 3 | 3 | 2,197 |
| 5 | 3 | 3 | 2,213 |

Each additional cached token adds 16 cycles. The demo runs attention eight times per token (2 layers × 4 query heads). Score and exponent-sum each take one cycle per cached position, and the value walk takes one cycle per head dimension, so one new position costs 8 × 2 = 16 cycles. Matvec work does not change with context length.

## Optimization: output-stationary unroll

The adopted dataflow is output stationary, as in Eyeriss (Chen, Emer, and Sze, ISCA 2016): the partial sum stays next to the accumulator, and several input/weight pairs are accepted on the same cycle. Integer addition is commutative, so the flattened tap order matches the row-wise integer reference.

On the accepting cycle of the last tap the engine adds the bias, requantizes, and writes the result. Pool retires the window maximum on that same cycle.

The comparison below is the same RTL. `make test-cnn` and `make test-alexnet` run every column. `make sim-cnn` and `make sim-alexnet` run the rightmost column. Every run is bit-exact on the packaged digit (label 7, INT8 class 7), including LeNet’s 64 FC1 values and AlexNet’s 64 FC2 values.

| Configuration | Conv lanes | FC lanes | Pool lanes | LeNet cycles | AlexNet cycles |
| --- | ---: | ---: | ---: | ---: | ---: |
| Scalar | 1 | 1 | 1 | 221,325 | 426,079 |
| Narrow | 3 | 1 | 1 | 95,949 | 150,431 |
| Unrolled | 121 | 16 | 9 | 24,301 | 10,695 |

Against the scalar column, the unrolled configuration is 9.11× fewer LeNet cycles and 39.84× fewer AlexNet cycles. The narrow column is the intermediate point: a 3-wide group helps AlexNet (2.83× versus scalar) and helps LeNet less (2.31×), because a 3×3 kernel is three groups either way.

121 conv lanes cover one 11×11 kernel, and also a 5×5 or 3×3 kernel, in a single cycle per input channel. 16 FC lanes are the widest legal dot-product group; 400, 64, and 16 are all multiples of 16, and the unit test uses a 6-input layer so the short tail is checked. 9 pool lanes cover a 3×3 window, and a 2×2 window, in one cycle.

Datapath cycles, confirmed against the simulator:

`conv outputs × input channels × ceil(k² / conv lanes) + FC outputs × ceil(inputs / FC lanes) + pool windows × ceil(k² / pool lanes) + handoff`

The handoff is 13 cycles on LeNet and 23 cycles on AlexNet, and it is the same at every width. Subtracting it from the scalar totals leaves 221,312 and 426,056 datapath cycles.

An earlier one-product engine grouped taps along a kernel row and spent one extra cycle writing each output. On this same digit it measured 230,495 and 105,119 LeNet cycles, and 428,225 and 162,245 AlexNet cycles. The scalar column above differs from those counts by exactly the removed writes: 9,170 on LeNet and 2,146 on AlexNet. The narrow AlexNet count was 162,245 on that engine and is 150,431 now. Of that 11,814-cycle gap, 2,146 are the removed writes and 9,668 are the shorter flattened groups of the 11-tap and 5-tap kernels.

## Demo sequence

1. Elaborate `tb_cnn_top`, `tb_alexnet_top`, `tb_transformer_top`, or a transformer unit bench.
2. Pick a MNIST test index and run `python3 python/cnn_torch_demo.py` for that packaged sample, or `python3 python/cnn_demo.py --index N` for an arbitrary test image.
3. Show the 64 penultimate INT8 values and the 10 final INT8 logits.
4. Run `make sim-cnn`. The testbench fails unless every value matches, then prints the class and cycle count.
5. For AlexNet, run `python3 python/alexnet_demo.py --sample 0` and `make sim-alexnet`. The checked layers are the 64 FC2 activations and the 10 logits. Sample 0 is class 7. `make sim-alexnet` is the unrolled configuration and prints 10,695 cycles. The scalar and narrow counts, 426,079 and 150,431, come from `make test-alexnet`.
6. For the transformer, run `make test-rtl` and show `PASS transformer_top forwards=6` together with the six cycle counts above. The integer reference debug dump remains the stories checkpoint view. The token pipeline is the demo geometry.

## Resources

Cycle counts above are behavioral simulations. A clock frequency or an images/second figure needs a synthesis timing report that does not exist yet. Vivado and Yosys are not installed here, so LUT, FF, BRAM, and DSP totals are intentionally absent.

Both CNNs fit a capacity check on `xcu250-figd2104-2L-e`. LeNet is 27,464 weight bytes plus two 5,408-byte feature maps. AlexNet is 13,772 weight bytes plus two 12,288-byte feature maps (the 64×64×3 image). That is a small fraction of one U250 SLR.

The unrolled datapath has 121 signed 8×8 conv multipliers and 16 signed 8×8 FC multipliers, plus one requant multiplier in each of those engines. Pool is a compare tree. A 64-bit requant product may map to more than one DSP48E2, so the multiplier count stays an organization note until synthesis reports DSP48E2 sites. The scalar configuration is the same RTL with those widths set to 1.

The transformer remains the design that stresses on-chip weight storage. The demo top's packed banks are 1,280 rows across four lanes and 288 coefficient rows, which is still a capacity note until a synthesis report exists. Resource numbers stay per-module synthesis plus extrapolation, as in `docs/VIVADO_DEMO.md`.
