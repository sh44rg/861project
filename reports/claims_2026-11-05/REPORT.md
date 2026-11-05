# Fresh model and post-synthesis claim reports

Prepared from the current project on 5 November 2026. **33/42 synthesis configurations completed; 7 incomplete attempts; 2 optional configurations closed after claim review; no pending runs.**
**Updated presentation:** [slides-1.pdf](../../slides-1.pdf) · [Original backup](slides-1.original.pdf) · [Current 26-slide claim map](slide_claims.md) · [CSV](slide_claims.csv) · [PDF change log](pdf_changes.json) · [Source integrity](source_integrity.json) · [Experiment notes](EXPERIMENT_NOTES.md) · [What changed](SOURCE_CHANGES.md) · [Literature scope](LITERATURE_SCOPE.md) · [Historical source records](historical_evidence/provenance.json) · [Claim priorities](../../claims-priority.md) · [Final run review](RUN_REVIEW.md).

All 90 frozen source files retain their hashes. No existing RTL/model/testbench implementation was changed. The new experiment runners were added before the source-freeze instruction. The tracked deletion of `slides.pdf` and arrival of `slides-1.pdf` preceded this PDF-editing turn.


The implementation was not altered to force the slide numbers. Vivado 2026.1 targets `xcu250-figd2104-2L-e` in out-of-context synthesis at **5 ns (200 MHz)**. Data inputs/outputs have assumed 0.5 ns maximum-delay budgets (setup analysis only, not hold signoff); reset is a false path. Combinational modules use a virtual clock. These I/O constraints expose paths omitted by older internal-clock-only reports, so their WNS values are not directly comparable. Routing, clock placement, board I/O, and board power are not established.

Each successful synthesis folder contains utilization, hierarchical utilization, timing, timing-coverage and DRC reports, a synthesized checkpoint, exact parameters/constraints, and the Vivado log. Failed or stopped jobs retain their error/resource-limit evidence. Source snapshots and hashes are included. Early jobs with invalid conditional XDC commands were superseded and are excluded from all results below.

[Claim matrix CSV](claim_matrix.csv) · [Synthesis CSV](synthesis_summary.csv) · [Run manifest](manifest.json) · [Python test log](python_tests.log)

**Final evidence decision**

Additional synthesis is unnecessary for the retained behavioral and software claims. Historical figures are retained only in their original scope. No B5/B16 area, current whole-GPT area, complete optimized-CNN implementation or achieved 200 MHz is asserted. See [run review](RUN_REVIEW.md) and [claim priorities](../../claims-priority.md). All audit jobs and deferred launchers are stopped.

**Whole-model synthesis attempts**

Optimized CNN = L32/P32, flattened reduction, fused pooling. RAM profile = L8/P1, eight synchronous feature replicas, unfused pooling. TinyStories full-core = DIM64/HIDDEN172, 5 layers, L64/R4, RMS_OPC8, context24, calibrated ROMs. The RAM profile is a separate configuration, not proof that the 32×32 design fits.

| Model/profile | Status | LUT | FF | DSP | BRAM tiles | WNS, ns | Reports |
|---|---|---:|---:|---:|---:|---:|---|
| mlp_optimized | failed | — | — | — | — | — | [log](synthesis/mlp_optimized/console.log) |
| mlp_ram | completed | 4800.0 | 541.0 | 5.0 | 33.0 | -0.591 | [utilization](synthesis/mlp_ram/utilization.rpt), [timing](synthesis/mlp_ram/timing.rpt) |
| lenet5_optimized | failed | — | — | — | — | — | [log](synthesis/lenet5_optimized/console.log) |
| lenet5_ram | completed | 17929.0 | 718.0 | 8.0 | 17.0 | -9.815 | [utilization](synthesis/lenet5_ram/utilization.rpt), [timing](synthesis/lenet5_ram/timing.rpt) |
| alexnet_optimized | failed | — | — | — | — | — | [log](synthesis/alexnet_optimized/console.log) |
| alexnet_ram | completed | 221815.0 | 1147.0 | 8.0 | 387.0 | -9.852 | [utilization](synthesis/alexnet_ram/utilization.rpt), [timing](synthesis/alexnet_ram/timing.rpt) |
| gpt_full_ctx24_l64_r4 | failed | — | — | — | — | — | [log](synthesis/gpt_full_ctx24_l64_r4/console.log) |

**Module measurements**

| Configuration | Status | LUT | FF | DSP | BRAM tiles | WNS, ns | Reports |
|---|---|---:|---:|---:|---:|---:|---|
| requant_int32 | completed | 514.0 | 0.0 | 4.0 | 0.0 | -2.687 | [utilization](synthesis/requant_int32/utilization.rpt), [timing](synthesis/requant_int32/timing.rpt) |
| pool_fuse_p16 | completed | 2431.0 | 0.0 | 0.0 | 0.0 | 1.708 | [utilization](synthesis/pool_fuse_p16/utilization.rpt), [timing](synthesis/pool_fuse_p16/timing.rpt) |
| pool_fuse_p32 | completed | 4353.0 | 0.0 | 30.0 | 0.0 | 0.492 | [utilization](synthesis/pool_fuse_p32/utilization.rpt), [timing](synthesis/pool_fuse_p32/timing.rpt) |
| cnn_mac_l1_p1_pack0 | completed | 1181.0 | 584.0 | 4.0 | 0.0 | -2.039 | [utilization](synthesis/cnn_mac_l1_p1_pack0/utilization.rpt), [timing](synthesis/cnn_mac_l1_p1_pack0/timing.rpt) |
| cnn_mac_l32_p1_pack0 | completed | 5897.0 | 879.0 | 4.0 | 0.0 | -2.039 | [utilization](synthesis/cnn_mac_l32_p1_pack0/utilization.rpt), [timing](synthesis/cnn_mac_l32_p1_pack0/timing.rpt) |
| cnn_mac_l32_p32_pack0 | completed | 109541.0 | 15450.0 | 128.0 | 0.0 | -2.178 | [utilization](synthesis/cnn_mac_l32_p32_pack0/utilization.rpt), [timing](synthesis/cnn_mac_l32_p32_pack0/timing.rpt) |
| cnn_mac_l32_p32_pack1 | completed | 50313.0 | 15569.0 | 640.0 | 0.0 | -2.113 | [utilization](synthesis/cnn_mac_l32_p32_pack1/utilization.rpt), [timing](synthesis/cnn_mac_l32_p32_pack1/timing.rpt) |
| cnn_mac_l64_p16_pack1 | completed | 41947.0 | 12030.0 | 576.0 | 0.0 | -2.113 | [utilization](synthesis/cnn_mac_l64_p16_pack1/utilization.rpt), [timing](synthesis/cnn_mac_l64_p16_pack1/timing.rpt) |
| cnn_mac_l8_p4_pack1 | completed | 4074.0 | 1433.0 | 32.0 | 0.0 | -2.039 | [utilization](synthesis/cnn_mac_l8_p4_pack1/utilization.rpt), [timing](synthesis/cnn_mac_l8_p4_pack1/timing.rpt) |
| cnn_mac_l16_p8_pack1 | completed | 9422.0 | 2997.0 | 96.0 | 0.0 | -2.039 | [utilization](synthesis/cnn_mac_l16_p8_pack1/utilization.rpt), [timing](synthesis/cnn_mac_l16_p8_pack1/timing.rpt) |
| cnn_mac_l32_p8_pack1 | completed | 15123.0 | 4039.0 | 160.0 | 0.0 | -2.039 | [utilization](synthesis/cnn_mac_l32_p8_pack1/utilization.rpt), [timing](synthesis/cnn_mac_l32_p8_pack1/timing.rpt) |
| cnn_mac_l32_p16_pack1 | completed | 27075.0 | 7965.0 | 320.0 | 0.0 | -2.178 | [utilization](synthesis/cnn_mac_l32_p16_pack1/utilization.rpt), [timing](synthesis/cnn_mac_l32_p16_pack1/timing.rpt) |
| cnn_mac_l64_p32_pack1 | failed | — | — | — | — | — | [log](synthesis/cnn_mac_l64_p32_pack1/console.log) |
| cnn_mac_l128_p16_pack1 | failed | 73338.0 | 20460.0 | 1088.0 | 0.0 | — | [log](synthesis/cnn_mac_l128_p16_pack1/console.log) |
| cnn_mac_l128_p32_pack1 | stopped_after_review | — | — | — | — | — | [log](synthesis/cnn_mac_l128_p32_pack1/console.log) |
| gpt_rms_opc1 | completed | 5239.0 | 23.0 | 13.0 | 0.0 | -55.851 | [utilization](synthesis/gpt_rms_opc1/utilization.rpt), [timing](synthesis/gpt_rms_opc1/timing.rpt) |
| gpt_rms_opc8 | completed | 9415.0 | 81.0 | 13.0 | 0.0 | -56.469 | [utilization](synthesis/gpt_rms_opc8/utilization.rpt), [timing](synthesis/gpt_rms_opc8/timing.rpt) |
| gpt_matvec_l4_r1_b1 | completed | 1240.0 | 178.0 | 9.0 | 0.0 | -6.155 | [utilization](synthesis/gpt_matvec_l4_r1_b1/utilization.rpt), [timing](synthesis/gpt_matvec_l4_r1_b1/timing.rpt) |
| gpt_matvec_l64_r1_b1 | completed | 8859.0 | 184.0 | 9.0 | 0.0 | -7.779 | [utilization](synthesis/gpt_matvec_l64_r1_b1/utilization.rpt), [timing](synthesis/gpt_matvec_l64_r1_b1/timing.rpt) |
| gpt_matvec_l32_r2_b1 | completed | 8858.0 | 253.0 | 16.0 | 0.0 | -8.114 | [utilization](synthesis/gpt_matvec_l32_r2_b1/utilization.rpt), [timing](synthesis/gpt_matvec_l32_r2_b1/timing.rpt) |
| gpt_matvec_l64_r2_b1 | completed | 16608.0 | 262.0 | 16.0 | 0.0 | -8.308 | [utilization](synthesis/gpt_matvec_l64_r2_b1/utilization.rpt), [timing](synthesis/gpt_matvec_l64_r2_b1/timing.rpt) |
| gpt_matvec_l64_r4_b1 | completed | 31665.0 | 404.0 | 30.0 | 0.0 | -7.888 | [utilization](synthesis/gpt_matvec_l64_r4_b1/utilization.rpt), [timing](synthesis/gpt_matvec_l64_r4_b1/timing.rpt) |
| gpt_matvec_l64_r4_b4 | completed | 111937.0 | 1268.0 | 114.0 | 0.0 | -8.561 | [utilization](synthesis/gpt_matvec_l64_r4_b4/utilization.rpt), [timing](synthesis/gpt_matvec_l64_r4_b4/timing.rpt) |
| gpt_matvec_l64_r4_b5 | failed | — | — | — | — | — | [log](synthesis/gpt_matvec_l64_r4_b5/console.log) |
| gpt_matvec_l64_r4_b16 | stopped_after_review | — | — | — | — | — | [log](synthesis/gpt_matvec_l64_r4_b16/console.log) |
| gpt_attention_ctx16 | completed | 4527.0 | 1164.0 | 16.0 | 0.0 | -52.085 | [utilization](synthesis/gpt_attention_ctx16/utilization.rpt), [timing](synthesis/gpt_attention_ctx16/timing.rpt) |
| gpt_attention_ctx24 | completed | 5249.0 | 1680.0 | 24.0 | 0.0 | -52.239 | [utilization](synthesis/gpt_attention_ctx24/utilization.rpt), [timing](synthesis/gpt_attention_ctx24/timing.rpt) |
| gpt_attention_ctx64 | completed | 8547.0 | 4279.0 | 64.0 | 0.0 | -52.649 | [utilization](synthesis/gpt_attention_ctx64/utilization.rpt), [timing](synthesis/gpt_attention_ctx64/timing.rpt) |
| gpt_argmax_w1 | completed | 35.0 | 51.0 | 0.0 | 0.0 | 3.475 | [utilization](synthesis/gpt_argmax_w1/utilization.rpt), [timing](synthesis/gpt_argmax_w1/timing.rpt) |
| gpt_argmax_w4 | completed | 95.0 | 51.0 | 0.0 | 0.0 | 1.654 | [utilization](synthesis/gpt_argmax_w4/utilization.rpt), [timing](synthesis/gpt_argmax_w4/timing.rpt) |
| gpt_sequencer | completed | 26.0 | 16.0 | 0.0 | 0.0 | 3.93 | [utilization](synthesis/gpt_sequencer/utilization.rpt), [timing](synthesis/gpt_sequencer/timing.rpt) |
| gpt_controller_ctx24_b1 | completed | 203.0 | 219.0 | 0.0 | 0.0 | 2.799 | [utilization](synthesis/gpt_controller_ctx24_b1/utilization.rpt), [timing](synthesis/gpt_controller_ctx24_b1/timing.rpt) |
| gpt_controller_ctx24_b5 | completed | 405.0 | 350.0 | 0.0 | 0.0 | 2.111 | [utilization](synthesis/gpt_controller_ctx24_b5/utilization.rpt), [timing](synthesis/gpt_controller_ctx24_b5/timing.rpt) |
| gpt_controller_ctx64_b16 | completed | 2782.0 | 1744.0 | 0.0 | 0.0 | 2.099 | [utilization](synthesis/gpt_controller_ctx64_b16/utilization.rpt), [timing](synthesis/gpt_controller_ctx64_b16/timing.rpt) |
| gpt_controller_ctx512_b1 | completed | 180.0 | 187.0 | 0.0 | 1.0 | 2.946 | [utilization](synthesis/gpt_controller_ctx512_b1/utilization.rpt), [timing](synthesis/gpt_controller_ctx512_b1/timing.rpt) |

**Fresh model correctness and quality**

| Evaluation | Result | Evidence |
|---|---|---|
| mlp_final | PASS=True, 137 cycles | [JSON](verification/mlp_final.json) |
| lenet5_final | PASS=True, 1396 cycles | [JSON](verification/lenet5_final.json) |
| alexnet_final | PASS=True, 88206 cycles | [JSON](verification/alexnet_final.json) |
| alexnet_A0 | PASS=True, 89453719 cycles | [JSON](verification/alexnet_A0.json) |
| alexnet_A1 | PASS=True, 6286783 cycles | [JSON](verification/alexnet_A1.json) |
| alexnet_A2 | PASS=True, 217691 cycles | [JSON](verification/alexnet_A2.json) |
| alexnet_A3 | PASS=True, 110423 cycles | [JSON](verification/alexnet_A3.json) |
| lenet5_unfused | PASS=True, 2982 cycles | [JSON](verification/lenet5_unfused.json) |
| alexnet_l64_p16 | PASS=True, 90126 cycles | [JSON](verification/alexnet_l64_p16.json) |
| alexnet_l128_p32 | PASS=True, 23281 cycles | [JSON](verification/alexnet_l128_p32.json) |
| gpt_r1_opc1_24passes | PASS=True, 137160 core cycles / 24 passes | [JSON](verification/gpt_r1_opc1_24passes.json) |
| gpt_r1_opc8_24passes | PASS=True, 122376 core cycles / 24 passes | [JSON](verification/gpt_r1_opc8_24passes.json) |
| gpt_r2_opc8_24passes | PASS=True, 72552 core cycles / 24 passes | [JSON](verification/gpt_r2_opc8_24passes.json) |
| gpt_r4_opc8_24passes | PASS=True, 47640 core cycles / 24 passes | [JSON](verification/gpt_r4_opc8_24passes.json) |
| gpt_generate_b1_prompt5 | PASS=True; see parameters and measured run lines | [JSON](verification/gpt_generate_b1_prompt5.json) |
| gpt_generate_b4_prompt5 | PASS=True; see parameters and measured run lines | [JSON](verification/gpt_generate_b4_prompt5.json) |
| gpt_generate_b5_prompt5 | PASS=True; see parameters and measured run lines | [JSON](verification/gpt_generate_b5_prompt5.json) |
| gpt_generate_b16_prompt40 | PASS=True; see parameters and measured run lines | [JSON](verification/gpt_generate_b16_prompt40.json) |
| mlp_test_accuracy | 10000 images: FP32 98.28%, INT8 98.28% | [JSON](verification/mlp_test_accuracy.json) |
| lenet5_test_accuracy | 10000 images: FP32 99.22%, INT8 99.23% | [JSON](verification/lenet5_test_accuracy.json) |
| alexnet_test_accuracy | 10000 images: FP32 89.79%, INT8 89.85% | [JSON](verification/alexnet_test_accuracy.json) |
| mlp_regression200 | 200/200 bit-exact | [JSON](verification/mlp_regression200.json) |
| lenet5_regression200 | 200/200 bit-exact | [JSON](verification/lenet5_regression200.json) |
| gpt_quality_6400positions | 6400 positions: agreement 89.78125%, perplexity 3.665747 vs FP32 3.453328 | [JSON](verification/gpt_quality_6400positions.json) |
| gpt_historical_baseline | PASS=True, 72602.0 average cycles, historical revision b5e78f0 | [JSON](verification/gpt_historical_baseline.json) |
| alexnet_regression200 | 200/200 bit-exact | [JSON](verification/alexnet_regression200.json) |
| gpt_independent_torch | PASS=True; see parameters and measured run lines | [JSON](verification/gpt_independent_torch.json) |
| random_layers200 | 200/200 bit-exact | [JSON](verification/random_layers200.json) |
| gpt_quality_single_scale | 6400 positions: agreement 1.37500%, perplexity 112.302496 vs FP32 3.453328 | [JSON](verification/gpt_quality_single_scale.json) |
| alexnet_lowbit_sparse_seed861 | 256 validation images: W8 89.45%, W6 90.62%, W4 87.11%; sparse estimate 43.26% | [JSON](verification/alexnet_lowbit_sparse_seed861.json) |
| gpt_quality_p9999 | 6400 positions: agreement 81.00000%, perplexity 4.319883 vs FP32 3.453328 | [JSON](verification/gpt_quality_p9999.json) |
| packing_edge | Confirmed counterexample: expected (-1, -128), observed (-1, +128) | [JSON](verification/packing_edge.json) |

**Post-synthesis functional simulation**

These runs simulate the synthesized CNN netlist with a real test image through its public stream ports. They check the final class, not all internal tensors. They are functional netlist simulations without routed delays/SDF.

- **alexnet_ram**: not completed (timeout; see result JSON for stage), no numerical mismatch established; [result](post_synthesis_simulation/alexnet_ram/result.json) / [simulation log](post_synthesis_simulation/alexnet_ram/simulation.log).
- **lenet5_ram**: passed=True, status=completed; [result](post_synthesis_simulation/lenet5_ram/result.json) / [simulation log](post_synthesis_simulation/lenet5_ram/simulation.log).
- **mlp_ram**: passed=True, status=completed; [result](post_synthesis_simulation/mlp_ram/result.json) / [simulation log](post_synthesis_simulation/mlp_ram/simulation.log).

**Legacy 18-page deck claim coverage**

The numbered entries below refer to the earlier `slides.pdf`, not the newer 26-page deck. Use [the current slide-by-slide claim map](slide_claims.md) for `slides-1.pdf`.

1. **Slides 1,4,11: Shared CNN engine and shared GPT matvec architecture.** Evidence: RTL + synthesis. Two different engines, one reused within each workload family.
   [cnn_mac_l32_p32_pack1](synthesis/cnn_mac_l32_p32_pack1/result.json), [gpt_matvec_l64_r4_b1](synthesis/gpt_matvec_l64_r4_b1/result.json).

2. **Slides 2,18: AlexNet 89,453,719 -> 88,206 cycles; 1,014x.** Evidence: fresh behavioral simulation. Scalar baseline is now simulated as well as modeled. Cycle ratio assumes equal clock.
   [alexnet_optimized](synthesis/alexnet_optimized/result.json), [alexnet_A0](verification/alexnet_A0.json), [alexnet_final](verification/alexnet_final.json).

3. **Slides 2,13,18: GPT 72,602 -> 1,985 average cycles; 36.6x.** Evidence: fresh behavioral simulation. Averages over 24 forward passes, not fixed generated-token latency. Historical baseline uses the original single-scale arithmetic; optimized run is calibrated.
   [gpt_full_ctx24_l64_r4](synthesis/gpt_full_ctx24_l64_r4/result.json), [gpt_historical_baseline](verification/gpt_historical_baseline.json), [gpt_r4_opc8_24passes](verification/gpt_r4_opc8_24passes.json).

4. **Slides 2: AlexNet 89M MACs / 1.3M weights; GPT geometry.** Evidence: model metadata / compiler. Exact CNN values: 89,257,216 dense MACs and 1,312,704 weights. GPT: 5 layers, dim 64, hidden 172, 8 Q / 4 KV heads, vocabulary 512.

5. **Slides 3: MLP 98.28/98.28; LeNet 99.22/99.23; AlexNet 89.79/89.85 accuracy.** Evidence: fresh full-test software evaluation. 10,000 test images/model. Synthesis does not measure accuracy.
   [mlp_test_accuracy](verification/mlp_test_accuracy.json), [lenet5_test_accuracy](verification/lenet5_test_accuracy.json), [alexnet_test_accuracy](verification/alexnet_test_accuracy.json).

6. **Slides 3: INT32 requantizer uses four DSPs.** Evidence: fresh Vivado synthesis. Current 32-bit design tested. No artificial 64-bit baseline was invented for the approximately-16-DSP comparison.
   [requant_int32](synthesis/requant_int32/result.json).

7. **Slides 3: INT8 tensor/rounding/ReLU contract.** Evidence: RTL inspection + functional simulation. INT8 stored weights/activations; INT32 bias/accumulation and INT64 product; ReLU is conditional. GPT has a separate contract.
   [mlp_final](verification/mlp_final.json), [lenet5_final](verification/lenet5_final.json), [alexnet_final](verification/alexnet_final.json).

8. **Slides 4,9: Output-stationary, as in Eyeriss.** Evidence: literature/RTL attribution. Correction: our accumulation is output-stationary; Eyeriss is row-stationary. Synthesis cannot establish literature attribution.

9. **Slides 5: A1 14x; A2 411x / 29x incremental.** Evidence: fresh behavioral simulation. A0 -> A1 also changes POOL_LANES from 1 to 9; cannot attribute the whole gain to MAC lanes alone.
   [cnn_mac_l1_p1_pack0](synthesis/cnn_mac_l1_p1_pack0/result.json), [cnn_mac_l32_p1_pack0](synthesis/cnn_mac_l32_p1_pack0/result.json), [cnn_mac_l32_p32_pack0](synthesis/cnn_mac_l32_p32_pack0/result.json), [alexnet_A0](verification/alexnet_A0.json), [alexnet_A1](verification/alexnet_A1.json), [alexnet_A2](verification/alexnet_A2.json).

10. **Slides 6: Flattening: 217,691 -> 110,423 cycles.** Evidence: fresh behavioral simulation. Compiler schedule changes; unchanged MAC parameters do not produce a separate module-area saving.
   [cnn_mac_l32_p32_pack1](synthesis/cnn_mac_l32_p32_pack1/result.json), [alexnet_A2](verification/alexnet_A2.json), [alexnet_A3](verification/alexnet_A3.json).

11. **Slides 6: Fusion: 110,423 -> 88,206; buffers 65,536 -> 14,400 bytes.** Evidence: fresh behavioral simulation / compiler. Memory figures are per ping-pong bank; before physical replication.
   [pool_fuse_p32](synthesis/pool_fuse_p32/result.json), [alexnet_optimized](synthesis/alexnet_optimized/result.json), [alexnet_A3](verification/alexnet_A3.json), [alexnet_final](verification/alexnet_final.json).

12. **Slides 6: 121 runtime dividers removed by tap tables.** Evidence: historical design claim. Current RTL is synthesized, but no matched fresh before/after 121-divider synthesis experiment is claimed.
   [cnn_mac_l32_p32_pack1](synthesis/cnn_mac_l32_p32_pack1/result.json).

13. **Slides 6,7,18: 40.0/78.9/98.8% utilization and 93.6% busy.** Evidence: derived metric. Dense MACs/(cycles*L*P), not measured lane activity; includes padding and eliminated outputs.
   [alexnet_A2](verification/alexnet_A2.json), [alexnet_A3](verification/alexnet_A3.json), [alexnet_final](verification/alexnet_final.json), [alexnet_l128_p32](verification/alexnet_l128_p32.json).

14. **Slides 7: 64x16 is about 2% slower than 32x32.** Evidence: fresh behavioral simulation + synthesis. 
   [cnn_mac_l32_p32_pack1](synthesis/cnn_mac_l32_p32_pack1/result.json), [cnn_mac_l64_p16_pack1](synthesis/cnn_mac_l64_p16_pack1/result.json), [alexnet_final](verification/alexnet_final.json), [alexnet_l64_p16](verification/alexnet_l64_p16.json).

15. **Slides 7: 4096 multipliers: AlexNet scaling; LeNet 29% efficiency.** Evidence: fresh behavioral simulation + synthesis. The slide efficiency is a dense-equivalent metric.
   [cnn_mac_l128_p32_pack1](synthesis/cnn_mac_l128_p32_pack1/result.json), [alexnet_l128_p32](verification/alexnet_l128_p32.json), [lenet5_final](verification/lenet5_final.json).

16. **Slides 7: 512 BRAM36 for 64 replicated read lanes cannot fit one chosen SLR budget.** Evidence: analytical memory mapping. A proposed mapping, not an inferred BRAM measurement. Full-model reports show what Vivado actually maps. Shell/SLR budget is distinct from full-device resources.

17. **Slides 8,9: Packing 1152 -> 640 DSP; 64.0K -> 68.7K LUT.** Evidence: fresh Vivado comparison against historical Yosys. Native Vivado inference may map unpacked INT8 multiplies to LUTs. No USE_DSP attributes were added to force the slide result.
   [cnn_mac_l32_p32_pack0](synthesis/cnn_mac_l32_p32_pack0/result.json), [cnn_mac_l32_p32_pack1](synthesis/cnn_mac_l32_p32_pack1/result.json).

18. **Slides 8: All 16.7M INT8 triples and random layers verify packing.** Evidence: mathematical test + RTL counterexample. The exhaustive Python identity test passes but omits the RTL 26-bit packed-operand truncation. wb=-128, wa=-1, a=1 produces +128 rather than -128. Saved CNN weights exclude -128.
   [random_layers200](verification/random_layers200.json).

19. **Slides 9: Research attribution / original contribution labels.** Evidence: literature/implementation review. No synthesis result can establish novelty; use the separate slides_audit.md corrections.

20. **Slides 10: Network Slimming 15.95% fewer MACs; 89.78 -> 86.94 accuracy.** Evidence: historical FP32 software experiment. No pruned RTL/checkpoint in the current hardware flow; no post-synthesis result exists for this screen.

21. **Slides 10: W6 90.62%; W4 87.11%; W8 89.45%.** Evidence: fresh software precision screen. 256 validation examples, original seed 861; current arithmetic/ROM remains INT8. No W6/W4 hardware was synthesized.
   [alexnet_lowbit_sparse_seed861](verification/alexnet_lowbit_sparse_seed861.json).

22. **Slides 10: 43.3% sparse MAC skips and HWC read savings.** Evidence: fresh software opportunity estimates. 43.3% is independence-based; neither compressed sparse hardware nor HWC read hardware is implemented.
   [alexnet_lowbit_sparse_seed861](verification/alexnet_lowbit_sparse_seed861.json).

23. **Slides 11: Sequencer 25 LUT; 20 attention units; tables.** Evidence: fresh Vivado module synthesis. 25 LUT is a Yosys estimate, not a Vivado requirement. Attention table uses the actual calibrated exp ROM.
   [gpt_sequencer](synthesis/gpt_sequencer/result.json), [gpt_attention_ctx16](synthesis/gpt_attention_ctx16/result.json), [gpt_attention_ctx24](synthesis/gpt_attention_ctx24/result.json), [gpt_full_ctx24_l64_r4](synthesis/gpt_full_ctx24_l64_r4/result.json).

24. **Slides 12,18: Tuned GPT approximately 90% agreement / 3.66 perplexity.** Evidence: fresh 6400-position software evaluation. Current export reproduces 89.78125% / 3.665747; slide 90.0% comes from a different historical export.
   [gpt_quality_6400positions](verification/gpt_quality_6400positions.json).

25. **Slides 12: Single scale 1.4% / 112; p99.99 80.9% / 4.28; dev residual sweep.** Evidence: fresh software quality comparisons; historical dev sweep. These are software quality claims, not post-synthesis claims. p99.99 recalibration uses 100 stories; evaluation uses 50 disjoint held-out stories. The 40-configuration historical dev sweep is not claimed as rerun.
   [gpt_quality_single_scale](verification/gpt_quality_single_scale.json), [gpt_quality_p9999](verification/gpt_quality_p9999.json).

26. **Slides 13: 11922 -> 5715 from G3-G5; attention/RoPE historical breakdown.** Evidence: historical intermediate architectures. Fresh final G3-G5 configuration should reproduce 5715 per pass. Intermediate individual G3/G4/G5 designs are not reconstructed by toggling unrelated modern parameters.
   [gpt_matvec_l4_r1_b1](synthesis/gpt_matvec_l4_r1_b1/result.json), [gpt_matvec_l64_r1_b1](synthesis/gpt_matvec_l64_r1_b1/result.json), [gpt_attention_ctx24](synthesis/gpt_attention_ctx24/result.json), [gpt_r1_opc1_24passes](verification/gpt_r1_opc1_24passes.json).

27. **Slides 13: G8: 5715 -> 5099 cycles, 10.8%, +1.6K LUT.** Evidence: fresh simulation and matched OPC synthesis. Fresh Vivado area difference supersedes the historical Yosys +1.6K for this tool/constraint set.
   [gpt_rms_opc1](synthesis/gpt_rms_opc1/result.json), [gpt_rms_opc8](synthesis/gpt_rms_opc8/result.json), [gpt_r1_opc1_24passes](verification/gpt_r1_opc1_24passes.json), [gpt_r1_opc8_24passes](verification/gpt_r1_opc8_24passes.json).

28. **Slides 14: Rows 1/2/4: 5099/3023/1985 cycles; +12.5K LUT/+213 DSP.** Evidence: fresh simulation and module synthesis. 
   [gpt_matvec_l64_r1_b1](synthesis/gpt_matvec_l64_r1_b1/result.json), [gpt_matvec_l64_r2_b1](synthesis/gpt_matvec_l64_r2_b1/result.json), [gpt_matvec_l64_r4_b1](synthesis/gpt_matvec_l64_r4_b1/result.json), [gpt_r1_opc8_24passes](verification/gpt_r1_opc8_24passes.json), [gpt_r2_opc8_24passes](verification/gpt_r2_opc8_24passes.json), [gpt_r4_opc8_24passes](verification/gpt_r4_opc8_24passes.json).

29. **Slides 14: 32 lanes x 2 rows equals 64 lanes x 1 row.** Evidence: synthesis / historical cycle equivalence. No assertion that equal multiplier count implies equal Vivado area or timing.
   [gpt_matvec_l32_r2_b1](synthesis/gpt_matvec_l32_r2_b1/result.json), [gpt_matvec_l64_r1_b1](synthesis/gpt_matvec_l64_r1_b1/result.json).

30. **Slides 14: Attention 12720/47640=27%; operation profile.** Evidence: fresh profiled behavioral simulation. 
   [gpt_attention_ctx24](synthesis/gpt_attention_ctx24/result.json), [gpt_r4_opc8_24passes](verification/gpt_r4_opc8_24passes.json).

31. **Slides 14: Four rows is the maximum and memory stays the same.** Evidence: layout contract / synthesis. Four rows is the current unpadded output-layout limit. Rebanking preserves logical bytes, not necessarily physical BRAM count.
   [gpt_matvec_l64_r1_b1](synthesis/gpt_matvec_l64_r1_b1/result.json), [gpt_matvec_l64_r4_b1](synthesis/gpt_matvec_l64_r4_b1/result.json).

32. **Slides 15: On-chip loop: five cycles/core start plus two.** Evidence: fresh generation simulation + controller synthesis. Control overhead, not measured host/PCIe wall-time savings.
   [gpt_controller_ctx24_b1](synthesis/gpt_controller_ctx24_b1/result.json), [gpt_generate_b1_prompt5](verification/gpt_generate_b1_prompt5.json).

33. **Slides 15: Prompt head skipping saves 540 cycles.** Evidence: fresh four-row generation simulation. 540 applies to the historical one-row configuration; four rows save 156 per earlier prompt head.
   [gpt_generate_b1_prompt5](verification/gpt_generate_b1_prompt5.json).

34. **Slides 15: 5-token batching: 47016 -> 42200; 40-token: 134616 -> 90068.** Evidence: fresh batching simulation + matched module synthesis. 42200 uses BATCH=5; 90068 uses BATCH=16. The 40-token fresh prompt repeats the five-token prompt; cycle work is fixed by lengths. 66K LUT/1137 DSP described matvec BATCH=4 only.
   [gpt_matvec_l64_r4_b4](synthesis/gpt_matvec_l64_r4_b4/result.json), [gpt_matvec_l64_r4_b5](synthesis/gpt_matvec_l64_r4_b5/result.json), [gpt_matvec_l64_r4_b16](synthesis/gpt_matvec_l64_r4_b16/result.json), [gpt_controller_ctx24_b5](synthesis/gpt_controller_ctx24_b5/result.json), [gpt_controller_ctx64_b16](synthesis/gpt_controller_ctx64_b16/result.json), [gpt_generate_b4_prompt5](verification/gpt_generate_b4_prompt5.json), [gpt_generate_b5_prompt5](verification/gpt_generate_b5_prompt5.json), [gpt_generate_b16_prompt40](verification/gpt_generate_b16_prompt40.json).

35. **Slides 16: GPT module table and 90K LUT / 844 DSP whole-core estimate.** Evidence: fresh module and whole-core attempts. Do not substitute the sum for a successful whole-core synthesis. Historical table mixed OPC=1/context16 with OPC=8/24-pass performance.
   [gpt_matvec_l64_r4_b1](synthesis/gpt_matvec_l64_r4_b1/result.json), [gpt_rms_opc8](synthesis/gpt_rms_opc8/result.json), [gpt_attention_ctx24](synthesis/gpt_attention_ctx24/result.json), [gpt_argmax_w4](synthesis/gpt_argmax_w4/result.json), [gpt_sequencer](synthesis/gpt_sequencer/result.json), [gpt_full_ctx24_l64_r4](synthesis/gpt_full_ctx24_l64_r4/result.json).

36. **Slides 16: 200 MHz; routed MLP meets 8 ns but not 6 ns.** Evidence: fresh 5 ns synthesis timing; historical route claim. No new routing was performed. A post-synthesis slack is not a routed clock guarantee.
   [mlp_ram](synthesis/mlp_ram/result.json), [lenet5_ram](synthesis/lenet5_ram/result.json), [alexnet_ram](synthesis/alexnet_ram/result.json).

37. **Slides 16: Feature-buffer multiport limitations and KV scaling.** Evidence: full-model attempts + context-size module synthesis. 
   [mlp_optimized](synthesis/mlp_optimized/result.json), [lenet5_optimized](synthesis/lenet5_optimized/result.json), [alexnet_optimized](synthesis/alexnet_optimized/result.json), [gpt_attention_ctx16](synthesis/gpt_attention_ctx16/result.json), [gpt_attention_ctx24](synthesis/gpt_attention_ctx24/result.json), [gpt_attention_ctx64](synthesis/gpt_attention_ctx64/result.json), [gpt_full_ctx24_l64_r4](synthesis/gpt_full_ctx24_l64_r4/result.json).

38. **Slides 16: stories15M 63.3%, perplexity 6.53 vs 2.61.** Evidence: historical reference-only result. No stories15M checkpoint is present in the current workspace. It was never an RTL synthesis claim; no replacement model is substituted.

39. **Slides 17: 600 image and 200 random-layer checks.** Evidence: fresh behavioral regressions. 
   [mlp_regression200](verification/mlp_regression200.json), [lenet5_regression200](verification/lenet5_regression200.json), [alexnet_regression200](verification/alexnet_regression200.json), [random_layers200](verification/random_layers200.json).

40. **Slides 17: 70 Python tests; bit-exact transformer checks.** Evidence: fresh suite and integer reference comparison. Current suite has 75 tests. See python_tests.log; independent PyTorch comparison checks all 12288 logits and 3072 final residual values in the 24-pass run.
   [gpt_independent_torch](verification/gpt_independent_torch.json).

41. **Slides 17: Injected faults all caught except equivalent mutant.** Evidence: historical mutation campaign. Current functional suite was rerun; historical mutation injection campaign was not recreated. Synthesis does not verify fault detection coverage.

42. **Slides 18: Contributions and team fields.** Evidence: presentation metadata. No synthesis evidence applies. Team metadata from the new deck was preserved.

**Feature-memory inference**

All eight feature replicas per model map to LUTRAM and zero BRAM, despite the block-RAM hint: MLP 2,560 LUTRAMs; LeNet-5 11,840; AlexNet 163,840. BRAM totals in the whole-model table belong elsewhere in the core. [Extracted hierarchy totals](feature_memory_mapping.json). LeNet/AlexNet worst setup paths run from descriptor registers to the pool output-address register, with 56 logic levels; see their native timing reports.

**Vectorless post-synthesis power estimates**

At the assumed 5 ns clock, default tool activity and 25 C ambient. Both designs have negative timing slack. No simulation activity file was supplied, the designs are unrouted, and Vivado assigns Medium confidence. These are chip estimates, not board measurements or established energy per inference.

| Profile | Dynamic W | Total chip W | Native report |
|---|---:|---:|---|
| MLP RAM | 0.147 | 3.095 | [power](vectorless_power/mlp_ram/power.rpt) |
| LeNet RAM | 0.457 | 3.409 | [power](vectorless_power/lenet5_ram/power.rpt) |

**Scope limits**

Historical mutation campaigns, software-only pruning/low-bit/sparsity experiments, research attributions and team contributions cannot be established by synthesizing the current dense INT8 RTL. The 256-image low-bit and sparsity software screen was rerun; pruning and historical mutation campaigns were not. They are explicitly identified rather than assigned invented post-synthesis reports. The four-model accuracy/cycle checks are separate from synthesis, and module sums are not a substitute for a completed whole-core result.

Re-run commands and scripts: `python/claims_report.py --prepare`, `python/claims_report.py`, `python/claims_verify.py`, `python/claims_regress.py`, `python/claims_postsim.py <completed-CNN-tag>`, and `python/claims_summarize.py`. Run from `Files` with `.venv/bin/python`. Results are resumable; preserve prior outputs when changing a configuration.
