# Vivado validation evidence (2026-11-02)

This folder contains the text reports and SAIF activity files retained from
the boardless Vivado runs. Full Vivado projects, checkpoints, logs, and build
products remain under the ignored `build/` directory; they are not needed to
read these reports.

## Routed MLP timing retries

All three implementation runs use `XCU250-FIGD2104-2L-E`, the MLP `L=8, P=1`
memory profile, and virtual clock/IO constraints. These results are not U250
card measurements.

| Virtual clock | Routed WNS | Setup endpoints failing | Outcome |
|---:|---:|---:|---|
| 4 ns | -1.439 ns | 47 | Failed timing |
| 6 ns | -0.171 ns | 2 | Failed timing |
| 8 ns | +0.480 ns | 0 | Met this virtual target |

The 6 ns and 8 ns routed timing and utilization reports are in `mlp_route_6ns/`
and `mlp_route_8ns/`. The 4 ns report is retained in the earlier project
validation results; this turn did not rerun it.

Vivado's routed vectorless report estimates 3.044 W total for the 8 ns MLP
profile (0.098 W dynamic, 2.946 W device static), with **Low** confidence.
This has no SAIF activity from the routed run and is not measured board power.
The reports are retained for traceability, not as an energy result.

The 8 ns retry used:

```bash
source /home/meesa/Vivado/2026.1/Vivado/settings64.sh
vivado -mode batch -source scripts/vivado_post_synth.tcl \
  -tclargs 8.0 build/bram_mlp build/vivado_mlp_8ns synth-only
vivado -mode batch -source build/route_mlp_8ns.tcl
```

## CNN synthesis and activity reports

`mlp_synth/` and `lenet5_synth/` contain utilization, timing, power, and SAIF
files from their completed post-synthesis stream checks. `alexnet_synth/`
contains the completed full-core synthesis utilization/timing reports; its
first post-synthesis simulation did not produce usable SAIF activity.

`alexnet_l16_p1_synth/` contains a new AlexNet synthesis report for `L=16`,
`P=1`, 16 replicated feature memories, no fusion, and serial pooling. It
completed in Vivado with 442,589 LUTs total (327,680 LUTRAM), 1,379 FFs,
386 RAMB36, 2 RAMB18, and 8 DSPs. Synthesis WNS is -11.071 ns under the
virtual 4 ns constraint. Its behavioral stream simulation passed, but the
post-synthesis stream simulation was stopped after 16:27 without a PASS marker.
XSim wrote a partial 66 MB SAIF file; it is not valid activity evidence and no
power report was generated.

The L=16 synthesis inputs can be regenerated with:

```bash
python python/compile.py --model alexnet --index 0 --lanes 16 --par 1 \
  --pool-lanes 1 --fm-replicas 16 --no-fuse \
  --output build/bram_alexnet_l16_p1
source /home/meesa/Vivado/2026.1/Vivado/settings64.sh
vivado -mode batch -source scripts/vivado_post_synth.tcl \
  -tclargs 4.0 build/bram_alexnet_l16_p1 build/vivado_alexnet_l16_p1 synth-only
```

The first reduced-cycle attempt used `L=8, P=8`. The replicated-memory
compiler mode rejects `P>1`, so that variant was retried using the legacy
multiport memories; behavioral simulation passed, but Vivado synthesis made
no report progress during a 15-minute attempt and was stopped. The `L=16, P=1`
run above uses the legal replicated-memory mode.

[`device_benchmark_alexnet.json`](../device_benchmark_alexnet.json)
records the separate FP32 PyTorch/OpenVINO batch benchmark, including CPU,
CUDA RTX 4060, Intel iGPU, and OpenVINO RTX 4060 timings. It contains latency
and class-agreement data, not power or energy measurements.

## Transformer synthesis retry

The TinyStories-260K Vivado synthesis was attempted with a 16-token cache
context and retried with a two-token context. Neither run produced a completed
synthesis report or checkpoint. The run logs stopped in early synthesis/mapping
without a final Vivado error report, so no transformer resource or timing
numbers are available. The ignored build directories contain the partial logs.

See [`../validation_status.md`](../validation_status.md) for the overall list
of completed and still-open checks.
