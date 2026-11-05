# Demo guide — Vivado desktop GUI

Read [DEMO_TEST_EXPLANATIONS.md](DEMO_TEST_EXPLANATIONS.md) for why each test
is useful and the limits of its claims. This file is the practical checklist.

## Run the matching PyTorch demo

From a terminal in `Files`, run the single entry point:

```bash
.venv/bin/python demo_pytorch.py
```

Enter **1, 2, 3, 4, or 5** when the menu appears. It checks all three input
cases for that demo. You can also give the number directly:

| Number | Demo | PyTorch checks against actual HDL outputs |
|---|---|---|
| 1 | Transformer RMSNorm | Final two residual layers and all 512 logits on every forward; generated token IDs |
| 2 | LeNet fused pooling | Penultimate layer, all final logits, predicted class |
| 3 | Transformer prompt generation | Final two residual layers, every emitted logit vector, generated tokens and output-buffer readback; all 15 requests per prompt |
| 4 | AlexNet flattened reduction | Penultimate layer, all final logits, predicted class |
| 5 | Streaming vector argmax | Same seeded inputs as the waveform; maximum and index for all 400 trials per case |

For example, to match the waveform ending in `case1` for demo 4:

```bash
.venv/bin/python demo_pytorch.py 4 --case 1
```

The case number is **0, 1, or 2**, matching the waveform filename exactly.
Omitting `--case` runs all three. To print every value in the displayed final
vectors, including all 512 transformer logits:

```bash
.venv/bin/python demo_pytorch.py 1 --case 0 --full
```

During the demo, open the corresponding `.wdb` in Vivado and run this Python
command beside it. The terminal shows paired `PyTorch` and `HDL` values and
an exact-match result. The normal command runs fresh PyTorch inference and
reads the saved actual HDL outputs; it does not launch a new simulation.
For transformer logits, match the step number in the comparison to the
corresponding core pass in the waveform, and use `logit_index` to locate a value.
For argmax, match `trial` to the waveform's `run` signal and read the result
when `result_valid` is high.

Demo 5 prints **every run**, from 0 through 399, using these waveform names:

```text
 run  result_index  best_i  result_value  best_v  match
 384            37      37           124     124   PASS
```

`result_index` and `result_value` come from the actual HDL dump. The runner
computes `best_i` and `best_v` independently using PyTorch; these correspond
to the expected index and value shown by the testbench. Each case also saves
this complete table to `argmax_results.csv` beside `comparison.log`.
Run `.venv/bin/python demo_pytorch.py 5 --case 0` to print all 400 case-0 rows,
or omit `--case` to print all three cases.

To display a specific argmax trial, including its four-lane input groups:

```bash
.venv/bin/python demo_pytorch.py 5 --case 0 --trial 384
```

The runner prints all 400 result rows and additionally displays trial 384's inputs in detail.
In the case-0 waveform, find `run=384`, `in_valid=1`, and `in_index=36`:
the lanes are `[44, 124, -48, 79]`. Lane 1 contains the maximum, so the
winning index is `36 + 1 = 37`. The next group at `in_index=40` is
`[122, -9, 36, -119]`; the stored maximum remains 124. At `result_valid=1`,
show `result_index=37` and `result_value=124`, matching row 384 of the terminal
table. `best_i`/`best_v` are the testbench's
expected answer for the full trial, not a maximum of the current four lanes.

Each run saves these files under
`build/pytorch_demo/results/<simulation_set>/`:

- `comparison.log`: the terminal explanation and paired values.
- `comparison.csv`: **every** compared value, with its layer/request/step,
  element index, PyTorch value, HDL value, and match flag.
- `summary.json`: pass/fail status and comparison counts.

The comparison uses the trained model's **quantized integer arithmetic**.
The new transformer implementation performs the forward pass in PyTorch,
reading weights and lookup tables from the same input memories as Vivado.
It does not obtain its answers from `logits_all.mem` or the NumPy reference.
The CNN implementation uses the existing PyTorch quantized reference and
checks that its weights match the packed HDL weights. These exact comparisons
are against the INT8 design, rather than the separate floating-point network.

The prepared HDL evidence is in `build/pytorch_demo/evidence/`. It contains
actual simulator dumps and fingerprints tying them to their waveforms,
input memories, and HDL sources. Keep this directory for the saved demos.
If you rerun a case in the **combined Vivado project**, wait for its final PASS,
then capture the new output with the same entry point:

```bash
.venv/bin/python demo_pytorch.py 3 --case 0 --capture-hdl
```

Alternatively, the runner can rerun the selected Vivado simulation and capture
its outputs automatically, using the installed Vivado settings file:

```bash
.venv/bin/python demo_pytorch.py 3 --case 0 --refresh-hdl
```

Both commands finish by running the PyTorch comparison. A missing dump,
changed waveform/input, or numerical mismatch produces a failure and a
nonzero exit code. To check the complete prepared set in one command, use
`.venv/bin/python demo_pytorch.py --all`.

## Open the single project and choose a simulation set

1. Launch **Vivado 2026.1** from its desktop icon.
2. Choose **File → Open Project** and open:

```text
/home/meesa/Desktop/Assignments/Sem5/COL861/Project/Files/build/vivado_demos/optimization_demos.xpr
```

3. In **Sources → Simulation Sources**, right-click the desired simulation
   set below and select **Make Active**. The default is
   `transformer_rmsnorm_8wide_case0`.
4. Click **Run Simulation → Run Behavioral Simulation**. The selected set
   supplies its testbench, parameters, input memories, and waveform script.
5. Signals are added automatically and the simulation runs to completion.
   Read the Tcl Console for **PASS**, then use **Zoom Fit** and zoom into events.
6. To switch demonstrations, **close the simulation**, make another set active,
   and launch Behavioral Simulation again. Keep the same project open.

| Optimized demo | Simulation set |
|---|---|
| RMSNorm and integrated argmax | `transformer_rmsnorm_8wide_case0` |
| LeNet pooling | `lenet_pooling_fused_case0` |
| Prompt generation | `transformer_prompt_generation_case0` |
| AlexNet flattened reduction | `alexnet_reduction_flattened_case0` |
| Standalone vector argmax | `streaming_vector_argmax_case0` |

Replace `case0` with `case1` or `case2` for another input. The unified project
contains only **15 optimized simulation sets**. No baseline sets are included.
No manual parameter changes are needed.

The shorter names used below identify input folders under `build/demo_gui/`:
`rms_wide_0`, `pool_fused_0`, `prompt_0`, `flatten_on_0`, and `argmax_0`
correspond to the optimized sets above. Selecting a simulation set selects
its input folder automatically. The old single-case and module projects have been removed. Use this combined
project or one of the four complete-model projects listed below.

Keep `build/demo_gui/`, `build/gpt/stories260k/`, and `build/vivado_demos/`.
They contain the prepared inputs, transformer export, and unified project.
`Final Submission/` is preserved separately. Expected measurements below
are reference results; launch simulation to produce your own fresh outputs.

## Test 1: eight-output RMSNorm

Run `transformer_rmsnorm_8wide_case0` (`RMS_OPC=8`). Scalar results below are historical comparisons; no baseline run is required.

Zoom into the first `dut.rms_start` pulse. Show `dut.rms_busy`,
`dut.rms_out_valid`, `dut.rms_out_index`, and `dut.rms_out_vec`.

- Scalar: indices 0,1,...,63, with one byte per valid cycle.
- Wide: indices 0,8,...,56, with eight bytes per valid cycle.
- Packed arithmetic vectors appear as groups of signed-decimal INT8 lanes. Expand the group to see each byte; lane 0 is bits `[7:0]`.

Expected console messages:

```text
PASS transformer_top forwards=8 total_cycles=19528
PASS transformer_top forwards=8 total_cycles=14600
```

`cycle_count` in the waveform is per forward pass; the console sums eight
passes. Show `logit_valid`, `logit_index`, `logit_vec`, and `next_token` to
connect the optimization to the final model outputs. The bench checks all logits.

## Test 2: CNN fused pooling

Run `lenet_pooling_fused_case0`: LeNet/MNIST image 0, a 32×32 array, flattened reductions, and fused pooling. Unfused measurements below are historical references.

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

Run `alexnet_reduction_flattened_case0`. This targeted demo uses AlexNet/CIFAR-10, `L=32`, `P=32`, and fusion disabled to show flattened reduction. The separate `alexnet_full` project enables both flattening and fusion. Unflattened measurements below are historical references.

Show `dut.mac.cfg_groups`, `dut.mac.g`, `dut.mac.issuing`, `dut.mac.c_mask`,
`layer_index`, and `cycle_count`. In the third convolution (descriptor index
4 in these fusion-disabled configurations), group count falls from 128 to 36. Choose an
interior pixel when explaining lane masks, because padding also masks lanes.

Expected results:

```text
PASS cnn_accel class=3 label=3 cycles=217691 (L=32 P=32)
PASS cnn_accel class=3 label=3 cycles=110423 (L=32 P=32)
```

The final logits are identical. This scheduling change is demonstrated by
behavioral simulation; synthesizing the same MAC module alone does not show it.

## Test 5: streaming vector argmax

The primary demonstration uses the `transformer_rmsnorm_8wide_case0` simulation set/waveform.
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

Select the corresponding `case1` or `case2` simulation set and run it again.
Always compare the same case suffix on baseline and optimized simulation sets.

| Suffix | CNN image | Transformer prompt | Argmax seed |
|---|---|---|---|
| `_0` | Test image 0 | Once upon a time | `0x2468ace1` |
| `_1` | Test image 1 | A little dog | `0x13579bdf` |
| `_2` | Test image 2 | The sun was shining | `0x10203040` |

The suffix selects the input case, not a different testbench source. Within a
variant, the RTL and trained weights are unchanged. CNN cases use different
images and expected outputs. Transformer cases use 5, 6, and 9 prompt tokens
(including the start token), with `N_FORWARD=8`, `9`, and `12` respectively;
each requests four generated tokens. Argmax cases use the same bench with a
different `SEED` and 400 randomized trials each. Always compare matching case
suffixes when comparing optimization variants.

All 15 demo recordings are saved in:

```text
/home/meesa/Desktop/Assignments/Sem5/COL861/Project/Files/test waveform outputs/
```

Each case has a matching `<simulation_set>.wdb` recording and
`<simulation_set>.wcfg` layout, for example
`transformer_rmsnorm_8wide_case0.wdb` and
`transformer_rmsnorm_8wide_case0.wcfg`. Open the WDB using
**File → Open Waveform Database**, then load the matching WCFG if it does not
open automatically. A saved recording displays a completed run; select the
simulation set in the project to execute it again.

Arithmetic outputs are **signed decimal**. Packed output vectors are grouped
into individual signed 8-bit lanes, rather than displayed as one large packed
integer. Expand the group to see lane values; lane 0 is bits `[7:0]`. Counters,
indices, token IDs, and class IDs remain unsigned. Masks retain hexadecimal.
The capture uses exact scopes so child-module clocks and starts are not added
as duplicate-looking signals. Read arithmetic lane values when their valid signal or corresponding write-enable is active.
Signed-decimal radix and virtual buses use Vivado's [waveform display settings](https://docs.amd.com/r/en-US/ug900-vivado-logic-simulation/Changing-the-Radix-on-Individual-Objects).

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

4. Wait for both optimized module variants to finish. The script recreates
   `build/demo_modules/`, containing `rms_wide` and `argmax_vector` folders.
5. Choose **File → Checkpoint → Open** and select the desired folder's
   `synthesized.dcp`. For example, after synthesis:

```text
/home/meesa/Desktop/Assignments/Sem5/COL861/Project/Files/build/demo_modules/rms_wide/synthesized.dcp
```

6. Use **Reports → Report Utilization** and **Reports → Timing → Report
   Timing Summary**. Inspect the synthesized hierarchy/Schematic if useful.
7. Inspect the optimized resources. Alternatively, open the regenerated
   `utilization.rpt` and `timing.rpt` with a graphical text editor.

The script synthesizes RTL modules, not testbenches. Historical resource and
negative RMSNorm timing results are explained in the companion document.

## Show output matches without a terminal

Read the live simulation PASS messages in Vivado's Tcl Console. To display
actual values, use the desktop file manager and a graphical text editor.

For CNNs, open `reference.json` in the variant folder and locate `logits` and
`penultimate`. After simulation, compare these with the newly written files
under the unified project's simulation-set directory:

```text
build/vivado_demos/optimization_demos.sim/<simulation_set>/behav/xsim/hw_logits.txt
build/vivado_demos/optimization_demos.sim/<simulation_set>/behav/xsim/hw_penultimate.txt
build/vivado_demos/optimization_demos.sim/<simulation_set>/behav/xsim/simulate.log
```

For example, `<simulation_set>` is `lenet_pooling_fused_case0`.

For RMSNorm transformer runs, new `hw_layers.txt` and `hw_tokens.txt` are
written directly in the variant folder. Compare scalar/wide outputs;
`hw_tokens.txt` includes a cycle column that intentionally differs. The bench
checks every streamed logit against the reference memory images.

For the prompt controller, compare `gen_token` with the expected sequence
above, and show the integrated bench's PASS. For the standalone argmax bench,
show the actual and expected index/value signals together.

These steps show freshly simulated HDL against prepared Python reference values;
Vivado does not launch a new PyTorch execution. CNN references use PyTorch
integer arithmetic, while transformer exact references use NumPy integer
arithmetic. FP32 PyTorch outputs need not match INT8 bit for bit.

## If the unified project needs recreating

Close the project. In Vivado choose **Tools → Run Tcl Script** and select:

```text
/home/meesa/Desktop/Assignments/Sem5/COL861/Project/Files/scripts/create_vivado_demo_suite.tcl
```

The script rebuilds the project and all 15 optimized simulation sets from the retained
`build/demo_gui/*/config.tcl` files and memories. No terminal is needed.

If the waveform looks like a solid block, zoom into a start/valid event.
If a run is paused without PASS, inspect the console for errors and use
**Run All**. Check the active simulation set and input case if counts differ.

## Separate complete-model projects

Open these projects from **File → Open Project**. All paths are under:

```text
/home/meesa/Desktop/Assignments/Sem5/COL861/Project/Files/build/vivado_projects/
```

| Model | Project | Simulation sets |
|---|---|---|
| Transformer | `transformer_full/transformer_full.xpr` | `transformer_prompt_generation_case0/1/2`, `transformer_rmsnorm_8wide_case0/1/2` |
| MLP | `mlp_full/mlp_full.xpr` | `mlp_optimized_case0/1/2` |
| LeNet | `lenet_full/lenet_full.xpr` | `lenet_pooling_fused_case0/1/2` |
| AlexNet | `alexnet_full/alexnet_full.xpr` | `alexnet_optimized_case0/1/2` |

The transformer runs the complete exported TinyStories260K network, with
attention, KV cache, residual layers, classifier, and automatic generation.
MLP and LeNet use MNIST; AlexNet uses CIFAR-10. The three CNN-accelerator
workloads share RTL but have different weights, descriptors, and inputs.
MLP is a fully connected network, not a convolutional model.
The full CNN projects enable flattened reductions and fusion where applicable.

Expected case-0 CNN console results (all layer values must match):

| Full-model project | Class | Expected cycles |
|---|---:|---:|
| `mlp_full` | 7 | 137 |
| `lenet_full` | 7 | 1396 |
| `alexnet_full` | 3 | 88206 |

The AlexNet full-model cycle count differs from the 110423-cycle flattened-only
demo because the full project also enables pooling fusion.

In each project, select a simulation set with **Make Active**, then **Run
Behavioral Simulation**. The first set is already active. Waveforms and Run All
are automatic. Output logs are in `<project>/<project>.sim/<set>/behav/xsim/`;
waveform files go under `test waveform outputs/<project_name>/`. CNN reference memories
remain in `build/demo_gui/<variant>_<case>/`.

## Recreate the four model projects

Close the open project, then choose **Tools → Run Tcl Script** and select:

```text
/home/meesa/Desktop/Assignments/Sem5/COL861/Project/Files/scripts/create_vivado_project_catalog.tcl
```

The retained `build/vivado_projects/create_projects.tcl` and model memory
inputs are required. The generator `python/vivado_project_catalog.py` rebuilds
those configurations and inputs if needed. The combined project's separate
recreation script is listed above.

Only five `.xpr` projects are retained: the four complete models and the
combined demo project. No separate module or per-input projects are needed.
