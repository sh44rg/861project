# Usage:
#   vivado -mode batch -source scripts/create_vivado_project.tcl \
#          -tclargs build/vivado tb_attention_unit

set project_dir [lindex $argv 0]
set sim_top [lindex $argv 1]
if {$project_dir eq ""} {
    set project_dir "build/vivado"
}
if {$sim_top eq ""} {
    set sim_top "tb_matvec_engine"
}

set root [file normalize [file join [file dirname [info script]] ".."]]
create_project -force tiny_gpt_u250 [file join $root $project_dir] \
    -part xcu250-figd2104-2L-e

add_files -norecurse [glob -directory [file join $root rtl] *.sv]
add_files -fileset sim_1 -norecurse \
    [glob -directory [file join $root tb] *.sv]
add_files -fileset sim_1 -norecurse \
    [glob -directory [file join $root build vectors] *.mem]
if {[file exists [file join $root build cnn]]} {
    add_files -fileset sim_1 -norecurse \
        [glob -directory [file join $root build cnn] *.mem]
}
if {[file exists [file join $root build alexnet]]} {
    add_files -fileset sim_1 -norecurse \
        [glob -directory [file join $root build alexnet] *.mem]
}

set_property top $sim_top [get_filesets sim_1]
set_property xsim.simulate.runtime all [get_filesets sim_1]
set_property target_language Verilog [current_project]
update_compile_order -fileset sources_1
update_compile_order -fileset sim_1

puts "Created [current_project] for part [get_property PART [current_project]]"
puts "Simulation top: $sim_top"
puts "Run: launch_simulation"
