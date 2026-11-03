# Module-only resource comparisons for the selected demos. No testbench is synthesized.
# vivado -mode batch -source scripts/vivado_selected_modules.tcl
set root [file normalize [file join [file dirname [info script]] ..]]
set out [file join $root build demo_modules]
file mkdir $out
set part xcu250-figd2104-2L-e
set runs {
    {rms_scalar rmsnorm_unit {DIM=64 EXTERNAL_X=1 OPC=1}}
    {rms_wide rmsnorm_unit {DIM=64 EXTERNAL_X=1 OPC=8}}
    {argmax_scalar argmax_unit {INDEX_WIDTH=16 WIDTH=1}}
    {argmax_vector argmax_unit {INDEX_WIDTH=16 WIDTH=4}}
}
set summary [open [file join $out summary.csv] w]
puts $summary "variant,top,LUT,FF,DSP48E2,BRAM36,internal_WNS_ns"
foreach run $runs {
    lassign $run tag top generics
    set dir [file join $out $tag]
    file mkdir $dir
    create_project -in_memory -part $part
    read_verilog -sv [file join $root rtl ${top}.sv]
    set command [list synth_design -top $top -part $part -mode out_of_context -flatten_hierarchy rebuilt]
    foreach generic $generics { lappend command -generic $generic }
    {*}$command
    create_clock -period 10.0 -name demo_clk [get_ports clk]
    report_utilization -hierarchical -file [file join $dir utilization.rpt]
    report_timing_summary -file [file join $dir timing.rpt]
    write_checkpoint -force [file join $dir synthesized.dcp]
    set stream [open [file join $dir utilization.rpt] r]
    set lut -1
    set ff -1
    set dsp -1
    set bram -1
    while {[gets $stream line] >= 0} {
        if {[regexp [format {^\|\s*%s\s*\|\s*\(top\)\s*\|} $top] $line]} {
            set columns [split $line |]
            set lut [string trim [lindex $columns 3]]
            set ff [string trim [lindex $columns 7]]
            set bram [string trim [lindex $columns 8]]
            set dsp [string trim [lindex $columns 11]]
        }
    }
    close $stream
    if {$lut < 0 || $ff < 0 || $dsp < 0 || $bram < 0} { error "Cannot parse $tag resource totals" }
    set wns "n/a"
    set paths [get_timing_paths -quiet -max_paths 1 -nworst 1 -setup]
    if {[llength $paths]} { set wns [get_property SLACK $paths] }
    puts $summary "$tag,$top,$lut,$ff,$dsp,$bram,$wns"
    flush $summary
    puts "MODULE_RESULT $tag LUT=$lut FF=$ff DSP=$dsp BRAM=$bram internal_WNS=$wns"
    close_project
}
close $summary
puts "Saved module reports and checkpoints in $out. Timing uses an internal virtual 10 ns clock; no routing or external I/O constraints."
