# Optional batch validation of selected sets in the same project used by the GUI.
set root [file normalize [file join [file dirname [info script]] ..]]
open_project [file join $root build vivado_demos optimization_demos.xpr]
if {![llength $argv]} { error "Specify simulation set names to validate" }
foreach name $argv {
    set fs [get_filesets $name]
    if {[llength $fs] != 1} { error "Unknown simulation set: $name" }
    current_fileset -simset $fs
    launch_simulation -simset $name -mode behavioral
    close_sim -force
    set log_file [file join $root build vivado_demos optimization_demos.sim $name behav xsim simulate.log]
    set stream [open $log_file r]
    set log [read $stream]
    close $stream
    if {![regexp -line {^PASS } $log] || [regexp {\m(FAIL|FATAL|ERROR)\M} $log]} {
        error "Simulation failed: $name; inspect $log_file"
    }
    puts "SUITE_PASS $name"
}
current_fileset -simset [get_filesets transformer_rmsnorm_8wide_case0]
close_project
