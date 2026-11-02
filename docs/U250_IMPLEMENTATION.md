# Boardless U250 synthesis and simulation flow

The RTL targets `xcu250-figd2104-2L-E`. The current boardless flow runs the
stream interface behaviorally, synthesizes the complete accelerator, runs a
post-synthesis functional simulation, and estimates power from that simulation's
SAIF activity. It does not run placement, routing, bitstream generation, or
hardware programming.

## Run it

The default example uses the smaller L32/P8 AlexNet array profile to keep
synthesis resource use lower than the original P32 build:

```bash
python3 python/compile.py --model alexnet --index 0 --lanes 32 --par 8
source /home/meesa/Vivado/2026.1/Vivado/settings64.sh
make vivado-post-synth PERIOD=4.0
```

The 4.0 ns clock target is an analysis assumption. It is not a measured U250
clock. Change `PERIOD` to explore another synthesis timing target. Reports,
SAIF activity, and the synthesized checkpoint are saved under
`build/vivado_post_synth/`.

The report set contains synthesized utilization, synthesis timing, SAIF import
coverage, and a post-synthesis Vivado power estimate. That power number uses
one compiled image and functional post-synthesis toggles. It is not a routed
estimate or a measurement of U250 board power. Check `saif_unmatched.rpt` for
signals that did not map into the synthesized design.

To rerun the post-synthesis activity and power estimate without synthesizing
again, use `make vivado-power`.

## Host-data boundary

`rtl/cnn_accel_stream_top.sv` accepts one signed 8-bit INT8 image in CHW order
on `s_axis_*`, starts inference after exactly `IMAGE_BYTES` accepted bytes, and
returns a 16-bit class index on `m_axis_*`. It accepts another image after the
previous result is consumed. The self-checking workload compares the returned
class with the compiler's expected class in both behavioral and post-synthesis
simulation.

This is the user-logic stream boundary, not a PCIe endpoint. A deployable U250
card design still needs an XDMA/PCIe shell, stream-width adaptation, host-side
runtime/application, and the card's shell clocks/resets. These components are
not in the current project.

## Tiny GPT host boundary

`rtl/transformer_generate_top.sv` is the user-logic boundary for the Tiny GPT. It wraps
`transformer_top` with `rtl/generate_ctrl.sv`, which runs the token loop on chip, so a
host (or an AXI-Lite register file in the shell) does this per request:

1. write the prompt token ids to `prompt_we` / `prompt_addr` / `prompt_data` (ignored while busy);
2. present `prompt_len`, `max_new_tokens`, and optionally `eos_enable` / `eos_token` and
   `skip_prompt_logits` (prompt passes before the last skip the final norm / classifier /
   argmax: 540 cycles saved per skipped pass at 64 lanes, but no prompt-position logits);
3. pulse `start` once (a start while busy is ignored; every start is a fresh sequence);
4. wait for `done` (one-cycle pulse; `error` is set with it for a rejected request);
5. read `gen_count` and the tokens from the output buffer (`out_rd_addr` / `out_rd_data`,
   one-cycle read latency), or capture them from the `gen_valid` / `gen_index` / `gen_token` stream.

`transformer_generate_top` has a `ROWS` parameter (output rows per matvec cycle; the weight
banks must be packed with the same value, `pack_transformer.py --rows`). With `ROWS` > 1 the
`logit_valid` debug port carries `ROWS` logits per cycle in `logit_vec`; the host-visible request
interface above does not change. `BATCH` > 1 (prompt batching, needs `ROWS` >= 2) also leaves the
interface unchanged: with `skip_prompt_logits` set the controller feeds the prompt to the core in chunks, and
the debug logit port then only carries the last prompt token's and the generated tokens' logits.

Tokenising and detokenising stay on the host. The loop costs 5 cycles per forward pass
+ 2 on top of the core's own cycles (simulated, see `docs/EFFICIENCY_GAINS.md` G9).
This is a user-logic interface, not a PCIe endpoint: the XDMA shell, the register
window that drives these ports, the host runtime, pins and clocks are still not in
the project, and `scripts/vivado_transformer_synth.tcl` (which can now take
`transformer_generate_top` as its top module) has not been run because Vivado is
not available here. The controller has no watchdog: if the core never answers,
`busy` stays high until `rst_n`.

## Constraints and board files

`constraints/u250/core_virtual_io.xdc` specifies a virtual clock and 0.5 ns
input/output budgets so synthesis timing reports can be generated without the
board. These are explicit assumptions, not U250 package-pin assignments. The
accelerator stream connects inside the PCIe shell, so the shell's actual pins
and clocks are not top-level ports here.

AMD lists the board ZIP and XDC on the [U250 support and downloads
page](https://www.amd.com/en/support/downloads/alveo-downloads.html/accelerators/alveo/u250.html).
The current filenames are `au250_board_files_20200616.zip` and
`alveo-u250-xdc_20210909.zip`. For board-aware projects, UG1289 places the
board ZIP under
`$XILINX_VIVADO/data/xhub/boards/XilinxBoardStore/boards/Xilinx/`; see the
[UG1289 installation instructions](https://docs.amd.com/r/en-US/ug1289-u200-u250-reconfig-accel/Vivado-Board-Support-and-XDC-Files-Installation).
The current RTL-only synthesis flow needs the U250 part installed in Vivado,
not the board-store files.

## What these runs establish

Behavioral and post-synthesis functional simulation show whether the compiled
input still produces its expected class after synthesis optimization. The
synthesis reports give device-mapped resource estimates and pre-route timing
estimates. They do not prove shell integration, post-route timing, clock
behavior under sustained load, or actual board power; those need the completed
Alveo shell and, for measured power, a physical card.
