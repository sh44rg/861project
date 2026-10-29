# Out-of-context Vivado synthesis of each accelerator module (per-module resource
# numbers for the report, slide 12: synthesise submodules, then extrapolate).
#
#   vivado -mode batch -source scripts/vivado_synth.tcl
#   vivado -mode batch -source scripts/vivado_synth.tcl -tclargs 4.0     ;# clock period in ns
#
# Reports land in build/vivado_synth/<module>_<params>/{utilization,timing}.rpt and
# a one-line summary per run is appended to build/vivado_synth/summary.csv.
# Memories are outside the engines; size them with python/resources.py.

set period [lindex $argv 0]
if {$period eq ""} { set period 4.0 }
set root [file normalize [file join [file dirname [info script]] ".."]]
set out [file join $root build vivado_synth]
file mkdir $out
set part xcu250-figd2104-2L-e

set runs {
    {requant_relu {} {requant_relu.sv}}
    {pool_engine {LANES=9} {pool_engine.sv}}
    {pool_fuse {P=16} {pool_fuse.sv}}
    {pool_fuse {P=32} {pool_fuse.sv}}
    {mac_engine {L=16 P=8} {requant_relu.sv mac_engine.sv}}
    {mac_engine {L=32 P=16} {requant_relu.sv mac_engine.sv}}
    {mac_engine {L=32 P=32} {requant_relu.sv mac_engine.sv}}
    {mac_engine {L=64 P=16} {requant_relu.sv mac_engine.sv}}
}

set summary [open [file join $out summary.csv] a]
puts $summary "module,params,period_ns,LUT,FF,DSP,BRAM36,WNS_ns"
foreach run $runs {
    lassign $run top generics files
    set tag "${top}_[string map {= "" " " _} $generics]"
    set dir [file join $out $tag]
    file mkdir $dir
    create_project -in_memory -part $part
    foreach f $files { read_verilog -sv [file join $root rtl $f] }
    set opts [list -top $top -part $part -mode out_of_context -flatten_hierarchy rebuilt]
    foreach g $generics { lappend opts -generic $g }
    synth_design {*}$opts
    if {[llength [get_ports -quiet clk]]} {
        create_clock -period $period -name clk [get_ports clk]
    }
    report_utilization -file [file join $dir utilization.rpt]
    report_timing_summary -file [file join $dir timing.rpt]
    set lut [llength [get_cells -hier -filter {PRIMITIVE_GROUP == CLB && PRIMITIVE_SUBGROUP == LUT}]]
    set ff [llength [get_cells -hier -filter {PRIMITIVE_GROUP == REGISTER}]]
    set dsp [llength [get_cells -hier -filter {PRIMITIVE_GROUP == ARITHMETIC && PRIMITIVE_SUBGROUP == DSP}]]
    set bram [llength [get_cells -hier -filter {PRIMITIVE_GROUP == BLOCKRAM}]]
    set wns "n/a"
    if {[llength [get_clocks -quiet clk]]} {
        set wns [get_property SLACK [get_timing_paths -max_paths 1 -nworst 1 -setup]]
    }
    puts $summary "$top,\"$generics\",$period,$lut,$ff,$dsp,$bram,$wns"
    flush $summary
    close_project
}
close $summary
puts "Wrote [file join $out summary.csv]"
