# Slides audit against the experiment record

Reviewed `Files/slides.pdf`, all 18 pages, on 5 November 2026. Page numbers below are the PDF's slide numbers. Evidence includes current result JSON, RTL/Python sources, retained demo logs, and experiment reports recovered read-only from Git history. The slides and implementation were not modified.

Most headline cycle counts are traceable to real experiment records. The main problems are mixed configurations, overbroad verification claims, and terminology. One focused Icarus reproduction also exposed a packing edge case that the mathematical identity test misses.

**1. Slide 8 — exhaustive INT8 packing verification does not cover the implemented operand width. High priority.**

The slide says all 16.7 million activation/weight-pair combinations were checked. `tests/test_gpt_flow.py:59` does enumerate all signed INT8 triples, but computes `wb * 2**18 + wa` in NumPy INT64. In `rtl/mac_engine.sv:115`, the packed operand `wpk` is only **26 signed bits**. When `wb = -128` and `wa < 0`, that sum underflows the 26-bit representation.

A fresh Icarus check instantiated the actual `mac_engine` with `L=1, P=2, PACK=1`, drove activation `1`, and forced the internal weight register to `16'h80ff` (`wa=-1, wb=-128`). Its product outputs were:

```text
actual mac_engine: a=1 wa=-1 wb=-128 low=-1 high=128 expected=(-1,-128)
CONFIRMED: full-range INT8 packing mismatch
```

This was a focused combinational check of the actual RTL, not a full inference test. The three saved CNN exports all have weight range **[-127, 127]**, as prescribed by `python/qnet.py:47`; the randomized layer generator also excludes -128 weights (`python/compile.py:361`). Thus the reported checkpoint matches and random-layer passes are compatible with this bug. The compiler nevertheless accepts -128 weights (`python/compile.py:65`).

Correction: distinguish an exhaustive *mathematical identity* test from RTL validation over the exported weight range. Full signed INT8 support requires correcting the packed intermediate width and validating it before claiming exhaustive RTL coverage. A signed 27-bit packed operand can represent the problematic sum; that is a proposed fix, not a change made in this audit.

**2. Slides 4 and 9 — Eyeriss is incorrectly described as output-stationary. High priority.**

Our CNN engine retains each output partial sum locally and is reasonably described as output-stationary. Eyeriss's named dataflow is **row-stationary**, explicitly stated in the [MIT publication record](https://dspace.mit.edu/entities/publication/f6342515-2b7d-411c-a8ad-a9edb23dd394). The historical project reference list also explicitly says our RTL does not implement a full Eyeriss row-stationary array.

Correction: “Our engine uses output-stationary accumulation; Eyeriss informed our discussion of data reuse and dataflow.” Remove “as in Eyeriss” and “Eyeriss … Output-stationary data reuse.”

**3. Slide 15 — the batching speedups and area figures describe different batch sizes. High priority.**

The G12 experiment table in historical `docs/EFFICIENCY_GAINS.md` records:

| Prompt/request | Baseline | Batched | Configuration producing that result |
|---|---:|---:|---|
| 5-token prompt, 24 forward passes | 47,016 | 42,200 | `LANES=64, ROWS=4, BATCH=5` |
| 40-token prompt, 60 forward passes | 134,616 | 90,068 | `LANES=64, ROWS=4, BATCH=16` |
| 5-token prompt, 24 forward passes | 47,016 | 43,404 | `LANES=64, ROWS=4, BATCH=4` |

The quoted **66,109 LUT / 1,137 DSP** is the **matvec module alone at BATCH=4** under Yosys 0.70+post. It is not the area associated with either plotted optimized result, nor whole-core area. Both plotted baselines already enable prompt-head skipping.

Correction: label each bar with batch size, forward-pass count, and head-skipping setting. If pairing performance with the measured batch-4 area, use **43,404 cycles**, a **7.68%** reduction for the five-token request. Alternatively keep the existing graph and clearly separate the batch-4 area example. Do not imply batch-16 area was measured from the batch-4 figure.

**4. Slide 15 — 540 cycles saved per skipped head applies to ROWS=1; the four-row design saves 156. High priority.**

The historical G10 result is 540 cycles at 64 lanes and one row. After G11, the documented saving is **156 cycles** at 64 lanes and four rows. The current generation log directly verifies this: `build/demo_gui/prompt_0/simulation.log:2` reports **14,600 -> 13,976 core cycles**, saving **624 = 4 × 156** for four earlier prompt positions.

Only prompt positions **before the final prompt token** skip the head; the last prompt token must produce the first generated token. Also, the skipped work includes final RMSNorm, classifier, and argmax, not just the classifier.

Correction: “At 64 lanes and four rows, skip the final norm/classifier/argmax on earlier prompt positions: 156 cycles per skipped head.” If retaining 540, explicitly identify the historical one-row configuration.

**5. Slides 2, 13, 14, 15 and 18 — cycles per forward pass are presented as cycles per generated token. High priority.**

The historical optimized number is **47,640 / 24 = 1,985 cycles per forward pass**, averaged across a particular prompt-plus-decode run. The original **72,602** is likewise **1,742,448 / 24**. These are not fixed single-token latency measurements. Attention cost grows with position.

The current eight-pass log, `build/demo_gui/rms_wide_0/simulation.log`, lists **1,755, 1,775, …, 1,895 cycles** per pass and **14,600 total**. That is **1,825 per pass** for this shorter request. With a five-token prompt, eight passes produce four new tokens; the relationship is `passes = prompt_len + max_new_tokens - 1` (`rtl/generate_ctrl.sv:80`).

Correction: label the headline “average core cycles/forward pass over 24 passes, five-token prompt.” Specify prefill/decode boundaries for any generated-token latency. The **36.6×** ratio is valid for the same 24-pass benchmark, assuming equal clock frequency. The historical prose saying “five prompt plus nineteen generated” should not be used to infer the output count: the final prompt pass already predicts the first new token.

**6. Slide 16 — the Vivado limitations are outdated. High priority.**

“Every GPT module [has] no Vivado run” is contradicted by the retained demo record in `DEMO_TEST_EXPLANATIONS.md`, under “Synthesis evidence and its limits”:

| Module | Vivado LUT | DSP | WNS at 10 ns |
|---|---:|---:|---:|
| RMSNorm, OPC=1 | 4,745 | 13 | -2.095 ns |
| RMSNorm, OPC=8 | 8,522 | 13 | -2.172 ns |
| Argmax, WIDTH=1 | 35 | 0 | +8.800 ns |
| Argmax, WIDTH=4 | 94 | 0 | +8.123 ns |

These are documented historical out-of-context synthesis results, not routed whole-core timing. RMSNorm failed the 10 ns synthesis constraint. Current demo simulation logs also establish actual transformer simulation in Vivado/XSim.

The CNN wording is also too narrow: historical reports include **AlexNet L=16/P=1** synthesis as well as L=8/P=1. They do not demonstrate a completed 32×32 implementation.

Correction: “No completed Vivado implementation of the 32×32 CNN or whole transformer core. RMSNorm and argmax have out-of-context Vivado synthesis results; reduced CNN profiles L8/P1 and AlexNet L16/P1 were synthesized.” Keep the routed MLP 8 ns / failed 6 ns caveat.

**7. Slides 11, 14–16 — GPT resource figures need configuration and tool-version labels.**

The slide's 4,318/16,787 matvec LUT counts and 3,546 LUT per attention unit are genuine historical **Yosys 0.70+post** results (`a1d9d91:results/synth_gpt_yosys.json`). A later saved **Yosys 0.66** table has substantially different LUT counts; these are different tool runs, so the slide values should not simply be called arithmetic errors.

More consequentially, the displayed **2,385-LUT RMSNorm is OPC=1**, whereas the final cycle results use **OPC=8**. Historical G8 measurements give **3,955 LUT for OPC=8**, a 1,570-LUT increase. The **3,546-LUT / 24-DSP attention unit is MAX_CONTEXT=16**, whereas the 24-pass performance run needs a cache capacity of at least 24. The historical table gives **9,026 LUT / 40 DSP at context 32**, illustrating how strongly area depends on context.

The approximately **90K LUT / 844 DSP** figure is a sum of selected modules, excluding glue, buffers and memories; the original report explicitly states those exclusions. “Whole core without memories” drops two of them. With the same context-16 module sum but OPC=8 LUT count, the sum is approximately **91,826 LUT**; this still does not represent the 24-pass configuration or a synthesized whole core. Do not substitute a new DSP total without matched OPC=8 synthesis data.

Correction: state Yosys version, `ROWS`, `RMS_OPC`, context capacity, and excluded blocks. Either retain the area as an explicitly separate context-16 module estimate or obtain matched area data for the timed configuration.

**8. Slides 2, 5 and 18 — AlexNet's scalar baseline is modeled, not simulated in the retained sweep.**

`results/sweep_alexnet.json` records A0 as **`simulated: false`, `bit_exact: null`**, with predicted cycles 89,453,719. A1–A4 have simulation and bit-exact flags. `python/sweep.py:48` explicitly substitutes the prediction when the simulation limit is exceeded.

Correction: “89,453,719 modeled scalar cycles -> 88,206 simulated optimized cycles.” The 1,014× ratio is correctly calculated, but its provenance should be visible, especially alongside “every change … checked.” This finding concerns the retained sweep, not proof that no scalar run ever occurred elsewhere.

**9. Slide 5 — A0 -> A1 changes pooling parallelism as well as MAC lanes.**

“Each step adds one idea” and attributing the full 14× gain to 32 MAC lanes do not match `python/sweep.py:20`: A0 uses `pool_lanes=1`, while A1 uses `pool_lanes=9` as well as changing MAC lanes 1 -> 32.

Correction: label A1 “32 MAC lanes + nine pooling lanes,” or isolate the lane change in a separate measurement. A1 -> A2 does keep activation-read lanes at 32 while increasing output channels from 1 to 32.

**10. Slides 6, 7 and 18 — “MAC utilisation” is a dense-equivalent metric, not measured lane activity.**

`python/sweep.py:79` computes `original_dense_MACs / (cycles * L * P)`. The numerator includes convolution padding terms and, after fusion, outputs deliberately eliminated by the compiler. Therefore “98.8% utilisation” and “93.6% busy” are not direct observations that that fraction of multipliers performs useful work.

An independent geometry calculation from `python/nets.py` and the fused extent rule in `python/compile.py` gives:

- Original dense MAC count: **89,257,216**.
- After eliminating unconsumed convolution positions, still including padding terms: **88,954,816**.
- Terms with valid input coordinates and real output channels: **74,760,640**.
- The last quantity divided by `88,206 × 1,024` is **82.77%**, and divided by `23,281 × 4,096` is **78.40%**.

These last values are calculated useful non-padding term rates, not hardware switching/power measurements; zero-valued weights and activations are not removed. The RTL masks invalid taps (`rtl/mac_engine.sv:129`).

Correction: keep the existing values but label them **dense-equivalent MAC efficiency**, with the formula. Do not call them measured busy-lane percentages. Cycle counts and speedup ratios are unaffected.

**11. Slide 6 — the memory figures are per ping-pong bank.**

`feature_buffer_bytes` in the sweep is `FM_DEPTH`, and `rtl/cnn_accel.sv:45` declares both `fm0` and `fm1` at that depth. Thus **65,536 -> 14,400 B is per bank**, while total logical ping-pong storage is **131,072 -> 28,800 B**, before any replication.

Correction: add “per bank” or state both totals. Slide 7's 512-BRAM estimate already accounts for two banks and 64 replicas under its stated mapping assumption.

**12. Slide 3 — the integer contract overgeneralizes both widths and ReLU.**

“Every tensor is INT8” is too broad: CNN weights/activations are INT8, biases and accumulators are INT32, and the requantization product is INT64 (`python/qnet.py`, `rtl/requant_relu.sv`). ReLU is enabled per layer; each model's final classifier explicitly sets `relu=False` (`python/nets.py`). The transformer additionally uses 64-bit matvec accumulators and 16-bit SiLU/RoPE tables, and does not use the CNN's ReLU contract.

Correction: “CNN weights and stored activations are INT8; accumulation is INT32 and requantization uses a 64-bit product. Apply ReLU only where specified; the classifier remains signed.” Clearly scope this slide to CNNs. Also change the GPT calibration cross-reference from **slide 10 to slide 12**.

**13. Slide 10 — screening experiments are missing essential evaluation qualifiers.**

The **W8 89.45%, W6 90.62%, W4 87.11%** figures are from a **256-example validation sample**, not the 10,000-image test split behind slide 3. The W6 improvement cannot be compared directly with the slide-3 89.85% test accuracy. The experiment is HAQ-inspired precision screening, not HAQ's automated hardware-aware search.

The **43.3% skippable MAC** number is an **independence-based estimate** from marginal weight/activation zero rates, not a direct count of actual paired zeros. See `python/efficiency_experiments.py:234`. The code computes `1 - (1 - weight_zero) * (1 - activation_zero)` and MAC-weights the layer estimates.

The Network Slimming numbers are supported by the historical report but refer to a small **FP32 software** experiment using 5,000 training examples and two epochs per phase, not the quantized hardware model.

Correction: add “256 validation images; software-only precision screen,” “estimated under independence,” and “FP32 pruning/fine-tuning experiment.” Preserve the existing statement that sparse hardware was not built.

**14. Slides 12 and 18 — 90.0% is a valid older result, but differs from the current saved artifact. Provenance issue, not a fabricated number.**

The current `results/gpt_quality_stories260k.json` gives **89.78125%** agreement and **3.665747** INT8 perplexity over 6,400 positions. However, `3fe2872:results/gpt_quality_stories260k.json` gives **89.96875%** and **3.663509**, which correctly round to **90.0% / 3.66**. Historical validation notes explicitly distinguish these two runs.

Correction: either use **89.8% / 3.67** from the currently retained artifact, or retain **90.0% / 3.66** with the historical run identified and its result artifact restored alongside the presentation. Specify that this is agreement with FP32, not accuracy against ground-truth next tokens. Historical quality evaluation used 50 held-out stories, the first 128 tokens each; calibration used 100 different stories.

**15. Slides 2 and 17 — verification framework and test-count claims need qualification.**

The original GPT expected memories use the NumPy `IntegerTransformer` (`python/ref_int.py`, `python/pack_transformer.py`), while the CNN golden flow uses PyTorch. The newer demo independently compares transformer outputs with a PyTorch integer model for the prepared RMSNorm/generation cases. `DEMO_TEST_EXPLANATIONS.md:443` makes this distinction explicitly. It does not establish that *every historical optimization* was checked against the independent PyTorch transformer.

The current tree contains **75 test methods**, including five in `tests/test_demo_pytorch.py`; “70 Python tests” describes the older suite. This audit counted definitions and did not rerun the complete suite, so it does not claim 75 passing tests.

The claimed **600/600 CNN image matches** and **200/200 random-layer checks across six configurations** are supported by historical regression JSON. “Across six configurations” should not be read as 200 cases at each configuration. The row-parallel real-model grid documented in G11 is lanes **4/16/32/64 × rows 1/2/4**; earlier one-row sweeps included 1 and 2 lanes. Avoid implying every Cartesian combination of all lane counts and rows was exercised.

Correction: “CNN: PyTorch golden; GPT optimization sweeps: NumPy integer golden, with independent PyTorch checks added for the demo cases.” Give the test count with revision/date.

**16. Slide 8 — the DSP percentage comparison mixes module scope.**

For the stated one-SLR budget of 2,877 DSPs:

- MAC engine only: **1,152 / 2,877 = 40.04%**, **640 / 2,877 = 22.25%**.
- Adding the historical 26-DSP fused pool: **1,178 / 2,877 = 40.95%**, **666 / 2,877 = 23.15%**.

The slide's “40.9% -> about 22%” mixes the first denominator's full MAC+pool numerator with a MAC-only packed numerator. The **44.44% DSP reduction** and **7.36% LUT increase** are correct for the MAC-engine table (1,152 -> 640 DSP, 64,011 -> 68,721 LUT).

Correction: label the table “MAC engine only” and use **40.0% -> 22.2%**, or use the same MAC+pool scope at both ends. Resource percentages elsewhere also need a consistent distinction between full-device capacity and shell-specific user-region budgets.

**17. Slides 1 and 14 — architectural shorthand should be narrowed.**

“One INT8 engine … for CNNs and then … GPT” can imply a common physical datapath, but `cnn_accel.sv:111` instantiates `mac_engine`, whereas `transformer_top.sv:374` instantiates a separate `matvec_stream`. There is one shared engine within each workload family, not one shared implementation across both.

Likewise, four rows is the limit of the **current unpadded row layout**, since supported `ROWS` must divide DIM, KV_DIM, HIDDEN and VOCAB (`rtl/transformer_top.sv:320`). The FFN width 172 does not create a fundamental hardware limit; padding/masking output rows could relax it. “Lanes beyond 64 sit idle” also needs “for 64-wide projections”: the down projection has reduction width 172, and the current RTL explicitly caps LANES at 64, so a >64-lane whole-model sweep was not performed.

Correction: title the work “INT8 CNN and transformer acceleration” or otherwise distinguish the two engines; state “four rows is the current layout limit without output-row padding.”

**18. Slides 1 and 18 — unfinished metadata.**

The PDF still contains entry-number placeholders, a third-member placeholder, and unfilled contribution fields. The course footer is `COL-8085`, while the workspace is under `COL861`; verify the official course identifier before changing it. These are presentation issues, not experimental findings.

**Numbers that checked out**

- CNN float/INT8 accuracy pairs exactly match all three `models/*/metrics.json` files.
- AlexNet A1–A4 cycles **6,286,783 -> 217,691 -> 110,423 -> 88,206** match the retained sweep; A0's modeled **89,453,719** and the **1,014.15×** ratio are arithmetically consistent.
- AlexNet **64×16 = 90,126 cycles**, versus **32×32 = 88,206**, is **2.18%** slower, consistent with “about 2%.”
- The historical GPT progression **72,602 -> 11,922 -> 5,715 -> 5,099 -> 1,985** is consistent for its 24-pass experiment.
- G8 saves **616 cycles per full forward pass**: `11 normalizations × (64 - 8)`. Its historical **10.8%** saving and the current four-row demo's **25.24%** saving use different total-cycle baselines; both are consistent.
- The historical four-row attention share is **12,720 / 47,640 = 26.70%**, correctly rounded to 27%.
- The **five cycles per core start plus two** controller overhead is supported by the current eight-start request: **42 cycles**. With batching, count core starts rather than individual prompt tokens.
- Packing's **1,152 -> 640 DSP** and **64,011 -> 68,721 LUT** table is supported by its Yosys 0.70 results, subject to the range/verification issue above.

**Evidence and reproduction**

Current files of particular relevance:

- `results/sweep_alexnet.json`, `results/sweep_lenet5.json`, `results/sweep_mlp.json`
- `models/{mlp,lenet5,alexnet}/metrics.json`, `results/gpt_quality_stories260k.json`
- `DEMO_TEST_EXPLANATIONS.md`, `build/demo_gui/{rms_wide_0,prompt_0}/simulation.log`
- `python/{sweep,compile,nets,qnet,efficiency_experiments,transformer_sim}.py`
- `rtl/{mac_engine,cnn_accel,transformer_top,generate_ctrl,matvec_stream}.sv`
- `tests/test_gpt_flow.py`

Historical evidence can be retrieved without changing the checkout, from the `Files` repository:

```bash
git show '26aca3c^:docs/EFFICIENCY_GAINS.md'
git show '26aca3c^:reports/validation_status.md'
git show '26aca3c^:reports/efficiency_performance.md'
git show 'a1d9d91:results/synth_gpt_yosys.json'
git show '376563b^:results/synth_pack_yosys.json'
git show '376563b^:results/regress_random_layers.json'
git show '376563b^:results/regress_alexnet.json'
git show '376563b^:results/regress_lenet5.json'
git show '376563b^:results/regress_mlp.json'
git show '3fe2872:results/gpt_quality_stories260k.json'
```

The focused packing reproduction used the following bench with the existing RTL:

```systemverilog
`timescale 1ns/1ps
module test;
  mac_engine #(.L(1), .P(2), .PACK(1)) dut (
    .clk(1'b0), .rst_n(1'b0), .start(1'b0), .act_data(8'd1)
  );
  initial begin
    force dut.c_w = 16'h80ff;
    #1;
    $display("low=%0d high=%0d; expected -1, -128",
             $signed(dut.prodv[0]), $signed(dut.prodv[1]));
    $finish;
  end
endmodule
```

```bash
iverilog -g2012 -s test -o /tmp/col861_pack_actual \
  /tmp/col861_pack_actual.sv rtl/mac_engine.sv rtl/requant_relu.sv
vvp /tmp/col861_pack_actual
```

No fresh training, dataset-wide inference, synthesis, or complete regression suite was run for this audit. Reported historical measurements are distinguished from the fresh arithmetic checks and focused RTL reproduction.
