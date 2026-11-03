# Run from Vivado's Tcl Console with:
#   source scripts/vivado_optimization_demo.tcl
#
# Out-of-context synthesis comparison for the INT8 MAC engine. The first row
# is the serial reference, and the final two rows isolate DSP packing at the
# same L/P parallelism. Full utilization and timing reports are saved under
# build/demo_vivado/.

set script_file [file normalize [info script]]
set root [file normalize [file join [file dirname $script_file] ".."]]
set out [file join $root build demo_vivado]
file mkdir $out
set part xcu250-figd2104-2L-e
set period 10.0

set runs {
    {serial_L1_P1_PACK1 1 1 1}
    {parallel_L32_P32_PACK0 32 32 0}
    {parallel_L32_P32_PACK1 32 32 1}
}

set summary [open [file join $out summary.csv] w]
puts $summary "variant,L,P,PACK,period_ns,LUT,FF,DSP48E2,BRAM36,WNS_ns"
puts "Vivado INT8 MAC optimization comparison; target $part; period ${period} ns"

foreach run $runs {
    lassign $run tag lanes parallel pack
    set dir [file join $out $tag]
    file mkdir $dir

    create_project -in_memory -part $part
    read_verilog -sv [file join $root rtl requant_relu.sv]
    read_verilog -sv [file join $root rtl mac_engine.sv]
    synth_design -top mac_engine -part $part -mode out_of_context \
        -flatten_hierarchy rebuilt \
        -generic "L=$lanes" -generic "P=$parallel" -generic "PACK=$pack"
    create_clock -period $period -name demo_clk [get_ports clk]

    set utilization_file [file join $dir utilization.rpt]
    report_utilization -hierarchical -file $utilization_file
    report_timing_summary -file [file join $dir timing.rpt]
    # Also print the report into the Vivado Tcl Console during the demo.
    report_utilization -hierarchical

    # Read the top-level resource totals from Vivado's report. Counting cells
    # by PRIMITIVE_GROUP also counts the internal cells of a DSP primitive.
    set lut -1
    set ff -1
    set bram36 -1
    set dsp -1
    set report [open $utilization_file r]
    while {[gets $report line] >= 0} {
        if {[regexp {^\|\s*mac_engine\s*\|\s*\(top\)\s*\|} $line]} {
            set columns [split $line "|"]
            set lut [string trim [lindex $columns 3]]
            set ff [string trim [lindex $columns 7]]
            set bram36 [string trim [lindex $columns 8]]
            set dsp [string trim [lindex $columns 11]]
        }
    }
    close $report
    set wns "n/a"
    set paths [get_timing_paths -quiet -max_paths 1 -nworst 1 -setup]
    if {[llength $paths]} { set wns [get_property SLACK $paths] }

    puts $summary "$tag,$lanes,$parallel,$pack,$period,$lut,$ff,$dsp,$bram36,$wns"
    flush $summary
    puts "DEMO_RESULT $tag total_LUT=$lut FF=$ff DSP48E2=$dsp BRAM36=$bram36 WNS_ns=$wns"
    close_project
}

close $summary
puts "Saved Vivado comparison and reports under $out"
