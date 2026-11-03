# Demo guide — Vivado desktop GUI

Read [DEMO_TEST_EXPLANATIONS.md](DEMO_TEST_EXPLANATIONS.md) for why each test
is useful and the limits of its claims. This file is the practical checklist.

## After cleanup

The 24 project configurations and their required memory inputs are retained.
Old waveforms, waveform layouts, simulation caches, HDL output dumps, logs,
synthesis checkpoints, and generated reports have been removed. You will
create new ones by running the tests. The numbers below are expected results
from the previously verified runs, not a claim that fresh outputs already exist.

Keep `build/demo_gui/` and `build/gpt/stories260k/`: despite their location under
`build`, they contain the prepared demo inputs and calibrated transformer export.
`Final Submission/` is preserved separately and is not used by these projects.

## Open a project from the desktop icon

1. Double-click the **Vivado 2026.1** desktop icon.
2. Click **Open Project**, or **File → Open Project**.
3. Browse to the project listed below. Every project is named `demo.xpr`;
   the parent folder identifies the variant and input case.
4. Under **Sources → Simulation Sources**, confirm the listed testbench is
   the simulation top. Parameters and memory files are already configured.
5. Click **Flow Navigator → Simulation → Run Simulation → Run Behavioral
   Simulation**. The first run after cleanup recompiles the design.
6. The configured script automatically adds the selected signals, sets their
   radix, records the waveforms, and runs to completion.
7. Read the **Tcl Console** for PASS. No commands need to be typed there.
8. Click **Zoom Fit** in the waveform window, then zoom into the relevant event.
9. To compare another variant, close the simulation, save the waveform
   configuration if prompted, then close the project and open the next one.

The project-folder base is:

```text
/home/meesa/Desktop/Assignments/Sem5/COL861/Project/Files/build/demo_gui/
```

Append one of these paths in the Open Project file picker:

| Test | Baseline project | Optimized / request project | Testbench |
|---|---|---|---|
| 1. RMSNorm | `rms_scalar_0/project/demo.xpr` | `rms_wide_0/project/demo.xpr` | `tb_transformer_top` |
| 2. Pool fusion | `pool_unfused_0/project/demo.xpr` | `pool_fused_0/project/demo.xpr` | `tb_cnn_accel` |
| 3. Prompt/generation | — | `prompt_0/project/demo.xpr` | `tb_transformer_generate` |
| 4. Flattened reduction | `flatten_off_0/project/demo.xpr` | `flatten_on_0/project/demo.xpr` | `tb_cnn_accel` |
| 5. Integrated argmax | — | `rms_wide_0/project/demo.xpr` | `tb_transformer_top` |
| 5. Additional argmax unit test | — | `argmax_0/project/demo.xpr` | `tb_argmax_vec` |

For example, the complete first project path is:

```text
/home/meesa/Desktop/Assignments/Sem5/COL861/Project/Files/build/demo_gui/rms_scalar_0/project/demo.xpr
```

## Test 1: eight-output RMSNorm

Run `rms_scalar_0`, then `rms_wide_0`. Only `RMS_OPC=1` versus `8` changes;
keep the same input suffix on both projects.

Zoom into the first `dut.rms_start` pulse. Show `dut.rms_busy`,
`dut.rms_out_valid`, `dut.rms_out_index`, and `dut.rms_out_vec`.

- Scalar: indices 0,1,...,63, with one byte per valid cycle.
- Wide: indices 0,8,...,56, with eight bytes per valid cycle.
- Packed vectors are hexadecimal; each byte represents one signed INT8 value.

Expected console messages:

```text
PASS transformer_top forwards=8 total_cycles=19528
PASS transformer_top forwards=8 total_cycles=14600
```

`cycle_count` in the waveform is per forward pass; the console sums eight
passes. Show `logit_valid`, `logit_index`, `logit_vec`, and `next_token` to
connect the optimization to the final model outputs. The bench checks all logits.

## Test 2: CNN fused pooling

Run `pool_unfused_0`, then `pool_fused_0`. Both use LeNet and MNIST image 0
with the same 32×32 array and flattened reductions.

In the unfused run show `dut.pool_start`, `dut.pool_busy`, `dut.pool_we`,
and `layer_done`: pooling runs as separate operations. In the fused run show
`dut.fuse`, `dut.mac.out_valid`, and `dut.fuse_we`: pooled writes happen as
convolution results arrive. Compare `cycle_count` and the console results:

```text
PASS cnn_accel class=7 label=7 cycles=2982 (L=32 P=32)
PASS cnn_accel class=7 label=7 cycles=1396 (L=32 P=32)
```

Each layer prints its exact-match count. Both final logit vectors should be:

```text
-27, -22, -17, -18, -14, -47, -27, 78, -27, -2
```

Using the desktop file manager, open each variant's `reference.json` in a
text editor. Its `params` → `FM_DEPTH` is 4,704 versus 1,176 bytes per bank.
The core has two banks. This LeNet pair demonstrates fusion; border trimming
is explained separately in the companion document.

## Test 3: prompt buffer, generation loop, and skipped heads

Run `prompt_0`. This bench drives the real transformer, rather than the
mock core used by the smaller `tb_generate_ctrl` unit test.

Show the first valid request in this order:

1. `prompt_we`, `prompt_addr`, `prompt_data`: prompt loading.
2. `prompt_len`, `max_new_tokens`, `start`: one host start launches a request.
3. `dut.core_start`, `dut.core_token_id`: automatic successive core passes.
4. `gen_valid`, `gen_index`, `gen_token`, `gen_count`: generated output stream.
5. `out_rd_addr`, `out_rd_data`: output-buffer readback.
6. `dut.core_skip_head` and `logit_valid`: earlier prompt prediction heads are skipped.

For the first request, the four generated IDs at `gen_valid` are:

```text
432, 383, 286, 261
```

The bench automatically exercises skip enabled/disabled. Do not force signals.
Expected case-0 measurements:

| Setting | Core cycles | Controller total |
|---|---:|---:|
| Skip disabled | 14,600 | 14,642 |
| Skip enabled | 13,976 | 14,018 |

Look for the 624-cycle saving and final message:

```text
PASS transformer_generate runs=15 forwards=8 tokens=4 loop_overhead=42 cycles over 8 passes
```

There are 15 separate requests in the whole trace. Several intentionally
produce `error=1` to test invalid requests. The final PASS means the expected
successes and rejections were all correct.

## Test 4: flattened channel × kernel reduction

Run `flatten_off_0`, then `flatten_on_0`. Both use AlexNet/CIFAR-10, `L=32`,
`P=32`, and fusion disabled. Only reduction packing changes.

Show `dut.mac.cfg_groups`, `dut.mac.g`, `dut.mac.issuing`, `dut.mac.c_mask`,
`layer_index`, and `cycle_count`. In the third convolution (descriptor index
4 in these unfused projects), group count falls from 128 to 36. Choose an
interior pixel when explaining lane masks, because padding also masks lanes.

Expected results:

```text
PASS cnn_accel class=3 label=3 cycles=217691 (L=32 P=32)
PASS cnn_accel class=3 label=3 cycles=110423 (L=32 P=32)
```

The final logits are identical. This scheduling change is demonstrated by
behavioral simulation; synthesizing the same MAC module alone does not show it.

## Test 5: streaming vector argmax

The primary demonstration uses the `rms_wide_0` transformer project/waveform.
Show `dut.mv_out_valid`, `dut.mv_out_vec`, `dut.arg_feed`,
`dut.arg_result_valid`, `dut.arg_result_index`, and `next_token`.
Argmax consumes four classifier logits together as they arrive. The
transformer bench checks the resulting token against the integer reference.

For additional module correctness evidence, run `argmax_0` with
`tb_argmax_vec` (not the basic scalar `tb_argmax_unit`). Zoom into one test
using the `run` signal and show:

| Signals | Purpose |
|---|---|
| `start`, `in_valid`, `in_index`, `in_data` | Start and incoming groups of four signed bytes |
| `in_last` | Final group |
| `result_valid`, `result_index`, `result_value` | Hardware result |
| `best_i`, `best_v` | Bench-computed expected index/value |

Expected result:

```text
PASS argmax_vec: WIDTH=4 runs=400
```

The expected and actual maximum/index must agree. The bench exercises gaps,
ties, negative values, and extreme values. The standalone bench supplements
rather than replaces the integrated transformer demonstration.

## Prepare three input cases and save fresh waveforms

Replace `_0` in any variant folder with `_1` or `_2` and run it again.
Always compare the same suffix on baseline and optimized projects.

| Suffix | CNN image | Transformer prompt | Argmax seed |
|---|---|---|---|
| `_0` | Test image 0 | Once upon a time | `0x2468ace1` |
| `_1` | Test image 1 | A little dog | `0x13579bdf` |
| `_2` | Test image 2 | The sun was shining | `0x10203040` |

The simulation script recreates `demo.wdb` and `demo.wcfg` in each variant's
folder. After running, use **File → Open Waveform Database** to open its
`demo.wdb`; the matching `demo.wcfg` supplies the saved signal layout/radix.
These files do not exist immediately after cleanup. Opening a saved waveform
only displays a recording; open the `.xpr` to execute the test again.

Before the demo, save 2–3 different-input waveforms per listed scenario.
Prepare the printed scenario list with names/entry numbers, scenario, type,
purpose, and a blank remarks column. Behavioral simulation is required;
post-synthesis simulation is optional according to the demo instructions.

## Regenerate synthesis evidence using the GUI

Old synthesis outputs were deleted. Generate new module reports as follows:

1. Close the current project or open a fresh Vivado window from the desktop icon.
2. Choose **Tools → Run Tcl Script**.
3. Select this file and click Run/OK:

```text
/home/meesa/Desktop/Assignments/Sem5/COL861/Project/Files/scripts/vivado_selected_modules.tcl
```

4. Wait for all four module variants to finish. The script recreates
   `build/demo_modules/`, containing `rms_scalar`, `rms_wide`, `argmax_scalar`,
   and `argmax_vector` folders.
5. Choose **File → Checkpoint → Open** and select the desired folder's
   `synthesized.dcp`. For example, after synthesis:

```text
/home/meesa/Desktop/Assignments/Sem5/COL861/Project/Files/build/demo_modules/rms_wide/synthesized.dcp
```

6. Use **Reports → Report Utilization** and **Reports → Timing → Report
   Timing Summary**. Inspect the synthesized hierarchy/Schematic if useful.
7. Compare against the scalar checkpoint. Alternatively, open the regenerated
   `utilization.rpt` and `timing.rpt` with a graphical text editor.

The script synthesizes RTL modules, not testbenches. Historical resource and
negative RMSNorm timing results are explained in the companion document.

## Show output matches without a terminal

Read the live simulation PASS messages in Vivado's Tcl Console. To display
actual values, use the desktop file manager and a graphical text editor.

For CNNs, open `reference.json` in the variant folder and locate `logits` and
`penultimate`. After simulation, compare these with the newly written files
under that variant's:

```text
project/demo.sim/sim_1/behav/xsim/hw_logits.txt
project/demo.sim/sim_1/behav/xsim/hw_penultimate.txt
project/demo.sim/sim_1/behav/xsim/simulate.log
```

For RMSNorm transformer runs, new `hw_layers.txt` and `hw_tokens.txt` are
written directly in the variant folder. Compare scalar/wide outputs;
`hw_tokens.txt` includes a cycle column that intentionally differs. The bench
checks every streamed logit against the reference memory images.

For the prompt controller, compare `gen_token` with the expected sequence
above, and show the integrated bench's PASS. For the standalone argmax bench,
show the actual and expected index/value signals together.

No stored HDL output dumps or comparison logs remain after cleanup. These
steps show freshly simulated HDL against prepared Python reference values;
Vivado does not launch a new PyTorch execution. CNN references use PyTorch
integer arithmetic, while transformer exact references use NumPy integer
arithmetic. FP32 PyTorch outputs need not match INT8 bit for bit.

## If a project configuration needs recreating

The existing `.xpr` files are retained, so this is normally unnecessary.
In a fresh Vivado GUI, use **Tools → Run Tcl Script** and select the variant's
`create_project.tcl`, for example:

```text
/home/meesa/Desktop/Assignments/Sem5/COL861/Project/Files/build/demo_gui/rms_scalar_0/create_project.tcl
```

This recreates its project using the retained source and memory files. Then
click Run Behavioral Simulation. No terminal or typed Tcl command is needed.

If the waveform looks like a solid block, zoom into a start/valid event.
If a run is paused without PASS, inspect the console for errors and use the
simulation toolbar's Run All control. Check the variant folder and input
suffix first if the count differs from the expected result.
