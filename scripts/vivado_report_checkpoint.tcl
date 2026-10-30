# Report resources/timing from an already synthesized checkpoint.
#   vivado -mode batch -source scripts/vivado_report_checkpoint.tcl \
#     -tclargs design.dcp constraints.xdc output_directory

set dcp [file normalize [lindex $argv 0]]
set xdc [file normalize [lindex $argv 1]]
set out [file normalize [lindex $argv 2]]
if {![file exists $dcp] || ![file exists $xdc]} {
    error "Checkpoint or constraints file is missing"
}
file mkdir $out
open_checkpoint $dcp
read_xdc $xdc
report_utilization -hierarchical -file [file join $out utilization.rpt]
report_timing_summary -file [file join $out timing.rpt]
close_design
puts "Wrote checkpoint reports to $out"
