# Boardless full-core flow: behavioral simulation, synthesis, then a
# post-synthesis functional simulation with SAIF activity for power estimation.
# No placement, routing, bitstream generation, or hardware programming.
#
#   python3 python/compile.py --model alexnet --index 0 --lanes 32 --par 8
#   vivado -mode batch -source scripts/vivado_post_synth.tcl -tclargs 4.0

set period [lindex $argv 0]
if {$period eq ""} { set period 4.0 }
set run_rel [lindex $argv 1]
if {$run_rel eq ""} { set run_rel "build/run" }
set out_rel [lindex $argv 2]
if {$out_rel eq ""} { set out_rel "build/vivado_post_synth" }
set flow [lindex $argv 3]
set root [file normalize [file join [file dirname [info script]] ".."]]
set mem_dir [file normalize [file join $root $run_rel]]
set params_file [file join $mem_dir params.tcl]
set image_file [file join $mem_dir image.mem]
if {![file exists $params_file] || ![file exists $image_file]} {
    error "Missing build/run inputs. Run python/compile.py first."
}
source $params_file

set image_bytes 0
set image_fd [open $image_file r]
while {[gets $image_fd line] >= 0} {
    if {[string trim $line] ne ""} { incr image_bytes }
}
close $image_fd
if {$image_bytes < 1} { error "build/run/image.mem is empty" }

set out [file normalize [file join $root $out_rel]]
file mkdir $out

proc assert_stream_pass {log_path stage} {
    if {![file exists $log_path]} { error "$stage simulation log missing: $log_path" }
    set fd [open $log_path r]
    set contents [read $fd]
    close $fd
    if {![regexp {PASS stream inference} $contents]} {
        error "$stage stream simulation failed; inspect $log_path"
    }
}
set project_dir [file join $out vivado_project]
set saif_file [file join $out cnn_activity_post_synth.saif]
set xdc_template [file join $root constraints/u250/core_virtual_io.xdc]
set xdc_fd [open $xdc_template r]
set xdc_text [read $xdc_fd]
close $xdc_fd
set xdc_text [string map [list "4.000" $period] $xdc_text]
set timing_xdc [file join $out core_virtual_io.xdc]
set xdc_fd [open $timing_xdc w]
puts -nonewline $xdc_fd $xdc_text
close $xdc_fd

set part xcu250-figd2104-2L-e
set rtl_files {
    requant_relu.sv mac_engine.sv pool_fuse.sv pool_engine.sv feature_ram_replica.sv cnn_accel.sv
    cnn_accel_stream_top.sv
}
set generics [concat $accel_generics \
    [list "IMAGE_BYTES=$image_bytes" "MEM_DIR=\"$mem_dir/\""]]

create_project -force cnn_accel_u250_post_synth $project_dir -part $part
set source_files {}
foreach name $rtl_files { lappend source_files [file join $root rtl $name] }
add_files -norecurse $source_files
add_files -fileset sim_1 -norecurse [file join $root tb tb_cnn_accel_stream_power.sv]
add_files -fileset constrs_1 -norecurse $timing_xdc
set_property top cnn_accel_stream_top [get_filesets sources_1]
set_property generic $generics [get_filesets sources_1]
set sim_fs [get_filesets sim_1]
set_property top tb_cnn_accel_stream_power $sim_fs
set_property generic $generics $sim_fs
set_property -dict [list xsim.elaborate.xelab.more_options {-debug typical}] $sim_fs
set_property xsim.simulate.runtime all $sim_fs

# First exercise the behavioral RTL through the stream interface.
launch_simulation -mode behavioral
close_sim
set behav_log [file join $project_dir cnn_accel_u250_post_synth.sim sim_1 behav xsim simulate.log]
assert_stream_pass $behav_log "Behavioral"

# Full-core synthesis and reports. The virtual XDC supplies an assumed clock
# and virtual I/O budgets. We stop after synthesis on purpose (no place/route).
set_property STEPS.SYNTH_DESIGN.ARGS.FLATTEN_HIERARCHY rebuilt [get_runs synth_1]
launch_runs synth_1 -jobs 1
wait_on_run synth_1
set synth_status [get_property STATUS [get_runs synth_1]]
if {$synth_status ne "synth_design Complete!"} {
    error "Vivado synthesis did not complete: $synth_status"
}

# The optional synth-only mode is useful for quick RAM-inference experiments:
# it keeps behavioral checking and full-core synthesis, but skips the slower
# gate-level simulation and SAIF/power stage.
if {$flow eq "synth-only"} {
    open_run synth_1
    report_utilization -hierarchical -file [file join $out utilization_post_synth.rpt]
    report_timing_summary -file [file join $out timing_post_synth.rpt]
    write_checkpoint -force [file join $out cnn_accel_u250_synth.dcp]
    close_project
    puts "Behavioral and synthesis runs complete. Reports: $out"
    exit
}

# Check the optimized netlist with a functional post-synthesis simulation and
# collect activity at the testbench top for the power report.
set_property xsim.simulate.saif $saif_file $sim_fs
set_property xsim.simulate.saif_scope dut $sim_fs
set_property xsim.simulate.saif_all_signals true $sim_fs
launch_simulation -mode post-synthesis -type functional
close_sim
set post_log [file join $project_dir cnn_accel_u250_post_synth.sim sim_1 synth func xsim simulate.log]
assert_stream_pass $post_log "Post-synthesis"
if {![file exists $saif_file] || [file size $saif_file] <= 250} {
    error "Post-synthesis XSim SAIF is empty; inspect the simulation log and SAIF scope"
}

# XSim embeds all overridden top-level generics in the root SAIF INSTANCE
# name, including escaped commas and parentheses. Vivado's read_saif parser
# rejects that legal escaped identifier, so normalize only the root scope.
set saif_fd [open $saif_file r]
set saif_text [read $saif_fd]
close $saif_fd
set saif_lines [split $saif_text "\n"]
set root_seen 0
for {set i 0} {$i < [llength $saif_lines]} {incr i} {
    set line [lindex $saif_lines $i]
    if {!$root_seen && [regexp {^\s*\(INSTANCE\s+tb_cnn_accel_stream_power\\\(} $line]} {
        set indent [string range $line 0 [expr {[string first "(" $line] - 1}]]
        lset saif_lines $i "${indent}(INSTANCE tb_cnn_accel_stream_power"
        set root_seen 1
    }
}
if {!$root_seen} { error "Could not normalize the XSim SAIF root INSTANCE" }
set saif_fd [open $saif_file w]
puts -nonewline $saif_fd [join $saif_lines "\n"]
close $saif_fd

open_run synth_1
report_utilization -hierarchical -file [file join $out utilization_post_synth.rpt]
report_timing_summary -file [file join $out timing_post_synth.rpt]
read_saif -strip_path tb_cnn_accel_stream_power/dut \
    -out_file [file join $out saif_unmatched.rpt] $saif_file
report_power -file [file join $out power_post_synth.rpt]
write_checkpoint -force [file join $out cnn_accel_u250_synth.dcp]
close_project
puts "Behavioral and post-synthesis runs complete. Reports: $out"
puts "Target period: $period ns; virtual I/O budgets are estimates, not card constraints."
