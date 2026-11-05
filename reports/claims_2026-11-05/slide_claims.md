# Claims in slides-1.pdf

Numbering refers to the 26 original slides; pages 27–29 are new evidence appendices. Each claim is classified by what synthesis, simulation, software evaluation or historical evidence can establish.

1. **Slides 1,6,14: One engine for CNNs and GPT.** Corrected: separate CNN MAC and GPT matvec engines
   Evidence: [mac_engine.sv](source_snapshot/mac_engine.sv), [matvec_stream.sv](source_snapshot/matvec_stream.sv).

2. **Slides 2: CNN and TinyStories model dimensions and parameter counts.** Architecture descriptions retained; whole-model status is separate
   Evidence: [manifest.json](manifest.json), [model_hashes.json](model_hashes.json).

3. **Slides 3,5: Full-test CNN accuracy.** Reproduced on 10,000 test images per model
   Evidence: [mlp_test_accuracy.json](verification/mlp_test_accuracy.json), [lenet5_test_accuracy.json](verification/lenet5_test_accuracy.json), [alexnet_test_accuracy.json](verification/alexnet_test_accuracy.json).

4. **Slides 3,19,20: 24 passes with five prompt tokens.** Corrected to 20 newly generated tokens; passes = prompt + new - 1
   Evidence: [gpt_generate_b1_prompt5.json](verification/gpt_generate_b1_prompt5.json).

5. **Slides 4,7,26: AlexNet scalar and optimized cycles.** Both freshly simulated: 89,453,719 -> 88,206
   Evidence: [alexnet_A0.json](verification/alexnet_A0.json), [alexnet_final.json](verification/alexnet_final.json).

6. **Slides 4,15,17,26: GPT 72,602 -> 1,985 cycles/token.** Average cycles/forward pass over 24 passes; older baseline has different arithmetic/export
   Evidence: [gpt_historical_baseline.json](verification/gpt_historical_baseline.json), [gpt_r4_opc8_24passes.json](verification/gpt_r4_opc8_24passes.json).

7. **Slides 5: Every tensor INT8 and every layer ReLU.** Corrected CNN INT8 storage, INT32 accumulation, wide requantisation and conditional ReLU
   Evidence: [requant_relu.sv](source_snapshot/requant_relu.sv), [mac_engine.sv](source_snapshot/mac_engine.sv).

8. **Slides 5: Requantiser requires four DSPs.** Fresh Vivado confirms 4 DSP; old 16-DSP counterfactual not freshly synthesized
   Evidence: [requant_int32](synthesis/requant_int32/result.json).

9. **Slides 6,11: Eyeriss output-stationary.** Corrected to row-stationary; our CNN retains local output sums
   Evidence: [102369](https://hdl.handle.net/1721.1/102369).

10. **Slides 7: Each ablation adds one idea.** A0 to A1 changes both MAC lanes and pooling lanes
   Evidence: [alexnet_A0.json](verification/alexnet_A0.json), [alexnet_A1.json](verification/alexnet_A1.json), [alexnet_A2.json](verification/alexnet_A2.json), [alexnet_A3.json](verification/alexnet_A3.json), [alexnet_final.json](verification/alexnet_final.json).

11. **Slides 8,9,26: 98.8% and 93.6% utilisation/busy.** Relabeled dense-equivalent MAC efficiency, including padded/eliminated terms
   Evidence: [alexnet_final.json](verification/alexnet_final.json), [alexnet_l128_p32.json](verification/alexnet_l128_p32.json).

12. **Slides 8,12: 65,536 to 14,400 byte buffer.** Per bank; two-bank totals 131,072 -> 28,800 bytes
   Evidence: [manifest.json](manifest.json), [slides_audit.md](../slides_audit.md).

13. **Slides 8,12: 121 removed runtime dividers.** Historical before/after count; current source has compiler-generated tap tables
   Evidence: [mac_engine.sv](source_snapshot/mac_engine.sv), [slides_audit.md](../slides_audit.md).

14. **Slides 9: 64x16 versus 32x32 and 512 BRAM36.** 90,126 versus 88,206 cycles reproduced; BRAM figure remains replication estimate
   Evidence: [alexnet_l64_p16.json](verification/alexnet_l64_p16.json), [alexnet_final.json](verification/alexnet_final.json), [cnn_mac_l64_p16_pack1](synthesis/cnn_mac_l64_p16_pack1/result.json), [cnn_mac_l32_p32_pack1](synthesis/cnn_mac_l32_p32_pack1/result.json).

15. **Slides 10,11: DSP packing saves 44% DSPs.** Yosys-only historical comparison; Vivado 128 -> 640 DSP, LUT 109,541 -> 50,313
   Evidence: [cnn_mac_l32_p32_pack0](synthesis/cnn_mac_l32_p32_pack0/result.json), [cnn_mac_l32_p32_pack1](synthesis/cnn_mac_l32_p32_pack1/result.json).

16. **Slides 10,25: Exhaustive signed INT8 RTL coverage.** Not established: 26-bit packed operand fails wb=-128, wa<0; exported weights exclude -128
   Evidence: [slides_audit.md](../slides_audit.md), [mac_engine.sv](source_snapshot/mac_engine.sv), [packing_edge.json](verification/packing_edge.json), [random_layers200.json](verification/random_layers200.json).

17. **Slides 12,17: G3/G4/G5 isolated savings.** Historical ablations; current combined 5,715 cycles/pass reproduced
   Evidence: [gpt_r1_opc1_24passes.json](verification/gpt_r1_opc1_24passes.json).

18. **Slides 13: Network Slimming: -15.95% MACs, 89.78 -> 86.94%.** Historical FP32 pruning screen; no sparse/pruned RTL implementation
   Evidence: [slides_audit.md](../slides_audit.md).

19. **Slides 13: W8/W6/W4 accuracy: 89.45/90.62/87.11%.** Reproduced on 256 validation images, seed 861; not full-test or hardware accuracy
   Evidence: [alexnet_lowbit_sparse_seed861.json](verification/alexnet_lowbit_sparse_seed861.json).

20. **Slides 13: 43.3% sparse MAC pairs skippable.** Fresh estimate 43.26%, assumes independent activation and weight zeros; no measured speedup
   Evidence: [alexnet_lowbit_sparse_seed861.json](verification/alexnet_lowbit_sparse_seed861.json).

21. **Slides 13: Channel-last reads reduce memory reads.** Software address-layout profile; no changed hardware or post-synthesis area claim
   Evidence: [alexnet_lowbit_sparse_seed861.json](verification/alexnet_lowbit_sparse_seed861.json).

22. **Slides 14: Sequencer 25 LUT.** Historical Yosys value; fresh Vivado result in linked report
   Evidence: [gpt_sequencer](synthesis/gpt_sequencer/result.json).

23. **Slides 15: INT8 export 75.1% smaller.** Corrected to 75.5% relative to stated 1,056,540-byte checkpoint file
   Evidence: [model_hashes.json](model_hashes.json), [slides_audit.md](../slides_audit.md).

24. **Slides 15: Lane sweep and full 512-token KV capacity.** Historical lane sweep; four-lane baseline rerun. Current shared KV at 512 positions is 163840 B INT8 / 81920 B INT4. Old larger values counted per-query copies; neither is inferred BRAM
   Evidence: [gpt_historical_baseline.json](verification/gpt_historical_baseline.json), [kv_capacity.json](kv_capacity.json), [gpt_attention_ctx16](synthesis/gpt_attention_ctx16/result.json), [gpt_attention_ctx24](synthesis/gpt_attention_ctx24/result.json), [gpt_attention_ctx64](synthesis/gpt_attention_ctx64/result.json).

25. **Slides 16: Single-scale, p99.99 and tuned GPT quality.** Fresh 6,400-position results: 1.375/81.0/89.78125% agreement; PPL 112.3025/4.31988/3.66575
   Evidence: [gpt_quality_single_scale.json](verification/gpt_quality_single_scale.json), [gpt_quality_p9999.json](verification/gpt_quality_p9999.json), [gpt_quality_6400positions.json](verification/gpt_quality_6400positions.json).

26. **Slides 17: G8: 10.8% cycles for 1.6K LUT.** Cycles reproduced; matched fresh Vivado OPC1 -> OPC8 adds 4,176 LUT, DSP unchanged at 13
   Evidence: [gpt_r1_opc1_24passes.json](verification/gpt_r1_opc1_24passes.json), [gpt_r1_opc8_24passes.json](verification/gpt_r1_opc8_24passes.json), [gpt_rms_opc1](synthesis/gpt_rms_opc1/result.json), [gpt_rms_opc8](synthesis/gpt_rms_opc8/result.json).

27. **Slides 18: R1/R2/R4 cycles and operation profile.** 5,099/3,023/1,985 averages reproduced; 47,640-cycle profile reproduced
   Evidence: [gpt_r1_opc8_24passes.json](verification/gpt_r1_opc8_24passes.json), [gpt_r2_opc8_24passes.json](verification/gpt_r2_opc8_24passes.json), [gpt_r4_opc8_24passes.json](verification/gpt_r4_opc8_24passes.json).

28. **Slides 18: R4 costs 12.5K LUT and 213 DSP; four-row cap.** Corrected fresh Vivado delta +22,806 LUT/+21 DSP; cap belongs to current layout
   Evidence: [gpt_matvec_l64_r1_b1](synthesis/gpt_matvec_l64_r1_b1/result.json), [gpt_matvec_l64_r4_b1](synthesis/gpt_matvec_l64_r4_b1/result.json).

29. **Slides 19,20: Prompt skip saves 540 cycles.** Corrected to 156 at R4 for each earlier prompt token; includes final norm/classifier/argmax
   Evidence: [gpt_generate_b1_prompt5.json](verification/gpt_generate_b1_prompt5.json).

30. **Slides 19,20: Batching saves 10% / 33% for 66K LUT and 1,137 DSP.** Separate B4/B5/B16 profiles. B4 43,404; B5 42,200; B16 90,068 cycles. Old area was B4 Yosys module only.
   Evidence: [gpt_generate_b4_prompt5.json](verification/gpt_generate_b4_prompt5.json), [gpt_generate_b5_prompt5.json](verification/gpt_generate_b5_prompt5.json), [gpt_generate_b16_prompt40.json](verification/gpt_generate_b16_prompt40.json), [gpt_matvec_l64_r4_b4](synthesis/gpt_matvec_l64_r4_b4/result.json), [gpt_matvec_l64_r4_b5](synthesis/gpt_matvec_l64_r4_b5/result.json), [gpt_matvec_l64_r4_b16](synthesis/gpt_matvec_l64_r4_b16/result.json).

31. **Slides 19: 40-token skip-only baseline 134,616.** Derived from measured 140,700 no-skip cycles minus 39*156; B16 90,068 directly measured
   Evidence: [gpt_generate_b16_prompt40.json](verification/gpt_generate_b16_prompt40.json).

32. **Slides 20: Controller overhead and early termination.** 5 cycles/core start + 2; fresh R4 early stops 9,002 / 12,742 cycles, no skip
   Evidence: [gpt_generate_b1_prompt5.json](verification/gpt_generate_b1_prompt5.json), [gpt_generate_b5_prompt5.json](verification/gpt_generate_b5_prompt5.json), [gpt_generate_b16_prompt40.json](verification/gpt_generate_b16_prompt40.json).

33. **Slides 20,25: Mutation campaigns and all fault coverage.** Historical, not freshly rerun; current 15-case request benches and 75 Python tests pass
   Evidence: [python_tests.log](python_tests.log), [gpt_generate_b1_prompt5.json](verification/gpt_generate_b1_prompt5.json), [gpt_generate_b4_prompt5.json](verification/gpt_generate_b4_prompt5.json), [gpt_generate_b5_prompt5.json](verification/gpt_generate_b5_prompt5.json), [gpt_generate_b16_prompt40.json](verification/gpt_generate_b16_prompt40.json).

34. **Slides 21: Whole CNN synthesis and post-synthesis simulation.** See per-model completion/failure status; optimized and RAM profiles are separate
   Evidence: [mlp_optimized](synthesis/mlp_optimized/result.json), [mlp_ram](synthesis/mlp_ram/result.json), [lenet5_optimized](synthesis/lenet5_optimized/result.json), [lenet5_ram](synthesis/lenet5_ram/result.json), [alexnet_optimized](synthesis/alexnet_optimized/result.json), [alexnet_ram](synthesis/alexnet_ram/result.json), [](post_synthesis_simulation/).

35. **Slides 21: Replicated feature memories map to block RAM.** Fresh MLP hierarchy shows 2,560 LUTRAMs and zero BRAM in all eight feature replicas; BRAM elsewhere in core totals 33 tiles
   Evidence: [utilization_hierarchical.rpt](synthesis/mlp_ram/utilization_hierarchical.rpt), [console.log](synthesis/mlp_ram/console.log).

36. **Slides 21,27: 8 ns MLP route and old power/energy estimates.** Historical routes retained explicitly; no new route, board power or energy measurement
   Evidence: [slides_audit.md](../slides_audit.md), [slides-1.original.pdf](slides-1.original.pdf).

37. **Slides 21,27: Dynamic power and energy claims.** Fresh vectorless chip estimates at assumed 200 MHz: MLP 0.147 W dynamic / 3.095 W total; LeNet 0.457 W / 3.409 W. Medium confidence; no measured board power or energy.
   Evidence: [power.rpt](vectorless_power/mlp_ram/power.rpt), [power.rpt](vectorless_power/lenet5_ram/power.rpt).

38. **Slides 22: CPU/GPU comparison and 2,267 accelerator images/s.** Laptop figures historical; accelerator throughput assumes unachieved 200 MHz
   Evidence: [alexnet_final.json](verification/alexnet_final.json), [cnn_mac_l32_p32_pack1](synthesis/cnn_mac_l32_p32_pack1/result.json).

39. **Slides 23: No Vivado run for optimized CNN or GPT modules.** Outdated: fresh module reports now available; whole-model status listed independently
   Evidence: [synthesis_summary.csv](synthesis_summary.csv), [manifest.json](manifest.json).

40. **Slides 23: Whole GPT 90K LUT / 844 DSP.** Removed mixed-configuration module sum; use matched module reports and full-core attempt status
   Evidence: [gpt_full_ctx24_l64_r4](synthesis/gpt_full_ctx24_l64_r4/result.json), [gpt_matvec_l64_r4_b1](synthesis/gpt_matvec_l64_r4_b1/result.json), [gpt_rms_opc8](synthesis/gpt_rms_opc8/result.json), [gpt_attention_ctx24](synthesis/gpt_attention_ctx24/result.json).

41. **Slides 24: One command per result.** Fresh audit commands supplement original make targets; native reports and exact configs linked
   Evidence: [REPORT.md](REPORT.md), [manifest.json](manifest.json).

42. **Slides 25: 600 images, 200 random layers, all logits, 70 tests.** Fresh 600/600 and 200/200; 12,288 logits + 3,072 residual values; suite is 75 tests
   Evidence: [mlp_regression200.json](verification/mlp_regression200.json), [lenet5_regression200.json](verification/lenet5_regression200.json), [alexnet_regression200.json](verification/alexnet_regression200.json), [random_layers200.json](verification/random_layers200.json), [gpt_independent_torch.json](verification/gpt_independent_torch.json), [python_tests.log](python_tests.log).

43. **Slides 26: Contributions.** Team names, IDs and contribution assignments preserved
   Evidence: [slides-1.original.pdf](slides-1.original.pdf).

