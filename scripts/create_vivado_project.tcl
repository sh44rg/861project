# Vivado project for the behavioural demo of cnn_accel.
#
# 1. Prepare the input first (from the repository root):
#      python3 python/demo.py --model alexnet --index 1234
#    or only compile it:
#      python3 python/compile.py --model alexnet --index 1234
# 2. Create the project:
#      vivado -mode batch -source scripts/create_vivado_project.tcl -tclargs build/vivado
# 3. Open build/vivado/cnn_accel_u250.xpr, Run Simulation > Run Behavioral Simulation.
#
# The bench reads build/run/*.mem. Vivado copies simulation .mem files into the
# xsim run directory, so the FLAT_MEM define makes the RTL use bare file names.
# After compiling another image, just relaunch the simulation: the .mem files
# are copied again. Default generics (L=32, P=32) match python/demo.py.

set project_dir [lindex $argv 0]
set sim_top [lindex $argv 1]
if {$project_dir eq ""} { set project_dir "build/vivado" }
if {$sim_top eq ""} { set sim_top "tb_cnn_accel" }

set root [file normalize [file join [file dirname [info script]] ".."]]
create_project -force cnn_accel_u250 [file join $root $project_dir] -part xcu250-figd2104-2L-e

set accel_rtl {requant_relu.sv mac_engine.sv pool_fuse.sv pool_engine.sv feature_ram_replica.sv cnn_accel.sv}
foreach name $accel_rtl {
    add_files -norecurse [file join $root rtl $name]
}
add_files -fileset sim_1 -norecurse [file join $root tb tb_cnn_accel.sv]
add_files -fileset sim_1 -norecurse [file join $root tb tb_pool_engine.sv]
add_files -fileset sim_1 -norecurse [file join $root tb tb_pool_k3.sv]

set mem_dir [file join $root build run]
set params_file [file join $mem_dir params.tcl]
if {![file exists $params_file]} {
    error "Missing build/run/params.tcl; run python/compile.py first"
}
source $params_file
if {[file exists [file join $mem_dir desc.mem]]} {
    add_files -fileset sim_1 -norecurse [glob -directory $mem_dir *.mem]
} else {
    puts "WARNING: build/run is empty; run python/compile.py or python/demo.py first"
}

set_property top cnn_accel [get_filesets sources_1]
# Elaboration/synthesis of the design sources reads the ROM images by absolute path.
set_property generic [concat $accel_generics [list "MEM_DIR=\"$mem_dir/\""]] [get_filesets sources_1]
set_property top $sim_top [get_filesets sim_1]
if {$sim_top eq "tb_cnn_accel"} {
    set_property generic $accel_generics [get_filesets sim_1]
}
set_property verilog_define {FLAT_MEM} [get_filesets sim_1]
set_property xsim.simulate.runtime all [get_filesets sim_1]
update_compile_order -fileset sources_1
update_compile_order -fileset sim_1

puts "Created [current_project] for part [get_property PART [current_project]]"
puts "Simulation top: $sim_top (reads build/run/*.mem)"
puts "Syntax check: Flow Navigator > RTL Analysis > Open Elaborated Design"
