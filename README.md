# Integer transformer, LeNet, and AlexNet

This repository implements three INT8 inference workloads for the Alveo U250
project: a Llama-style transformer, a LeNet-style MNIST CNN, and a width-scaled
AlexNet. All three use the rounding and requantization contract in
`python/fixed.py`. Both CNNs are simulated end to end. The demo transformer
(16-wide, 2 layers, 32 tokens) also has a bit-exact RTL token pipeline.
See `docs/DESIGN.md` for the measured cycles and the decision versus
optimization split.

The checked-in default is a deliberately small deterministic transformer
(`demo`: 16-wide, 2 layers, 32 tokens) so that the complete software flow and
RTL unit tests finish in seconds. The same Python arithmetic is parameterized
for llama2.c checkpoints; generated memory files are consumed directly by the
RTL.

## Quick start

Requirements: Python 3.10+, NumPy, GNU Make, and Icarus Verilog 12+ (or
Vivado/XSim).

```sh
make setup
make all
```

`make all`:

1. generates and exports a deterministic quantized demo model;
2. runs the integer transformer and writes golden tokens/debug tensors;
3. generates RTL unit-test vectors and lane-banked memory files;
4. runs the Python tests, the transformer unit tests and demo token pipeline,
   and the LeNet and AlexNet simulations at scalar, 3-wide, and fully unrolled
   datapaths.

Useful targets:

```sh
make demo       # regenerate the transformer demo, golden outputs, and vectors
make test-py    # fixed-point, transformer, and CNN reference tests
make test-rtl   # transformer units and the demo token pipeline, with iverilog
make test-cnn   # LeNet units plus scalar, 3-wide, and unrolled image runs
make test-alexnet
make sim-cnn    # one LeNet image, unrolled datapath
make sim-alexnet
make clean
```

## MNIST CNN demo

```sh
python3 python/cnn_torch_demo.py --sample 0
python3 python/cnn_demo.py --index 17
make sim-cnn
```

The PyTorch command prints the penultimate INT8 layer and the final INT8
logits. `make sim-cnn` fails unless the RTL produces those same values. The
packaged network reaches 98.2% INT8 accuracy on 1,000 MNIST test images, with
100% argmax agreement against the float model. On the packaged digit, Icarus
measures 221,325 cycles with a scalar datapath and 24,301 cycles with the
unrolled datapath (121 conv lanes, 16 FC lanes, 9 pool lanes). `make sim-cnn`
is the unrolled run.

## AlexNet demo

The second CNN uses the torchvision AlexNet kernel schedule on MNIST resized
to 64×64 and repeated across three channels. Widths are 4, 8, 16, 16, 16 and
the classifier is 64, 64, 10. The saved model is `models/alexnet/quantized.npz`.
Retrain with `python3 python/alexnet_train.py`.

```sh
python3 python/alexnet_demo.py --sample 0
make sim-alexnet
```

Sample 0 is the digit 7. The integer logits are `-52 -4 11 16 -36 -18 -106 45 1 14`.
On 1,000 test images the float model is 92.9% accurate, the INT8 model is
93.0%, and the two argmaxes agree on 99.4%. On the packaged digit, Icarus
measures 426,079 cycles with a scalar datapath and 10,695 cycles unrolled.
`make sim-alexnet` is the unrolled run. The RTL check covers the 64-value FC2
layer and the 10 logits.

## Demo transformer

`make demo` exports the deterministic model and packs `build/demo/top/` for
`transformer_top`. `make test-rtl` ends in `tb_transformer_top`. The prompt is
tokens 1, 7, 3. The six argmaxes are 1, 0, 3, 3, 3, 3, and the logits after the
first token and after the full prompt match the integer reference. Icarus
measures 2133, 2149, 2165, 2181, 2197, and 2213 cycles for those six forwards.

## Exporting a llama2.c checkpoint

```sh
python3 python/export.py \
  --checkpoint path/to/stories260K.bin \
  --output build/stories260k \
  --lanes 8
```

The exporter reads dimensions from the checkpoint header instead of relying on
hard-coded model sizes. It folds RMSNorm gains into the following matrix
columns, quantizes matrix rows to INT8, and emits JSON metadata plus lane-banked
hex files. Run `python3 python/ref_int.py --model build/stories260k/model.json`
to produce golden outputs.

## Repository layout

- `python/`: transformer export and reference, CNN training, quantization, and
  the demos
- `rtl/`: the demo transformer token pipeline, the shared conv/pool/FC engines,
  and both CNN controllers
- `tb/`: self-checking behavioral testbenches
- `models/cnn/`: trained float weights and the quantized LeNet
- `models/alexnet/`: trained float weights and the quantized AlexNet
- `build/`: generated memories, logs, and debug dumps
- `docs/`: design measurements and the Vivado demo

## Current boundary

Both CNN image paths and the demo transformer token pipeline are verified in
behavioral simulation. stories260K and stories15M still run as the integer
reference after export. Synthesis utilization and achievable clock are still
open. Cycle counts in `docs/DESIGN.md` are Icarus measurements.
