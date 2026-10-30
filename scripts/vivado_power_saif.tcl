# Regenerate post-synthesis SAIF activity and power without repeating synthesis.
set root [file normalize [file join [file dirname [info script]] ".."]]
set out [file join $root build vivado_post_synth]
set project_file [file join $out vivado_project cnn_accel_u250_post_synth.xpr]
set saif_file [file join $out cnn_activity_post_synth.saif]
if {![file exists $project_file]} { error "Run scripts/vivado_post_synth.tcl first" }

open_project $project_file
set sim_fs [get_filesets sim_1]
set_property xsim.simulate.runtime all $sim_fs
set_property xsim.simulate.saif $saif_file $sim_fs
set_property xsim.simulate.saif_scope dut $sim_fs
set_property xsim.simulate.saif_all_signals true $sim_fs
launch_simulation -mode post-synthesis -type functional
close_sim
if {![file exists $saif_file] || [file size $saif_file] <= 250} {
    error "Post-synthesis XSim SAIF is empty; inspect the simulation log and SAIF scope"
}
set sim_log [file join $out vivado_project cnn_accel_u250_post_synth.sim sim_1 synth func xsim simulate.log]
set sim_fd [open $sim_log r]
set sim_text [read $sim_fd]
close $sim_fd
if {![regexp {PASS stream inference} $sim_text]} {
    error "Post-synthesis stream simulation failed; inspect $sim_log"
}

set saif_fd [open $saif_file r]
set saif_lines [split [read $saif_fd] "\n"]
close $saif_fd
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
read_saif -strip_path tb_cnn_accel_stream_power/dut \
    -out_file [file join $out saif_unmatched.rpt] $saif_file
report_power -file [file join $out power_post_synth.rpt]
close_project
puts "Post-synthesis SAIF power report: [file join $out power_post_synth.rpt]"
