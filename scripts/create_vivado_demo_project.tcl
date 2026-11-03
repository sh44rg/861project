# Sourced by the generated build/demo_gui/<demo>_<case>/create_project.tcl.
# The generated file supplies paths, parameters, source lists and PASS marker.
create_project -force demo [file join $demo_out project] -part xcu250-figd2104-2L-e
add_files -norecurse $demo_rtl
add_files -fileset sim_1 -norecurse $demo_bench
set memories [glob -nocomplain -directory $demo_out *.mem]
if {[llength $memories]} { add_files -fileset sim_1 -norecurse $memories }
set_property top $demo_design_top [get_filesets sources_1]
set_property generic $demo_design_generics [get_filesets sources_1]
set_property top $demo_top [get_filesets sim_1]
set_property generic $demo_generics [get_filesets sim_1]
set_property verilog_define $demo_defines [get_filesets sim_1]
set_property xsim.elaborate.debug_level typical [get_filesets sim_1]
set_property xsim.elaborate.load_glbl false [get_filesets sim_1]
set_property xsim.simulate.custom_tcl [file join $demo_out waves.tcl] [get_filesets sim_1]
set_property xsim.simulate.wdb [file join $demo_out demo.wdb] [get_filesets sim_1]
set_property xsim.simulate.log_all_signals false [get_filesets sim_1]
update_compile_order -fileset sources_1
update_compile_order -fileset sim_1
puts "DEMO_PROJECT [file join $demo_out project demo.xpr] top=$demo_top"
puts "Run Simulation > Run Behavioral Simulation; focused waves and run-all are automatic."
