# One GUI project; each simulation set owns its parameters and input memories.
set root [file normalize [file join [file dirname [info script]] ..]]
set suite_dir [file join $root build vivado_demos]
set wave_dir [file join $root "test waveform outputs"]
file mkdir $wave_dir
source [file join $root scripts vivado_wave_helpers.tcl]
set configurations {}
foreach variant {rms_wide pool_fused prompt flatten_on argmax} {
    foreach case {0 1 2} {
        set configuration [file join $root build demo_gui ${variant}_${case} config.tcl]
        if {![file exists $configuration]} { error "Missing $configuration; prepare inputs with python/vivado_demo.py first" }
        lappend configurations $configuration
    }
}
create_project -force optimization_demos $suite_dir -part xcu250-figd2104-2L-e
set all_rtl {}
foreach configuration $configurations {
    source $configuration
    foreach rtl $demo_rtl { lappend all_rtl $rtl }
}
add_files -norecurse [lsort -unique $all_rtl]
set_property top transformer_top [get_filesets sources_1]
foreach configuration $configurations {
    source $configuration
    create_fileset -simset $demo_name
    set fs [get_filesets $demo_name]
    set_property source_set sources_1 $fs
    set_property include_all_design_sources true $fs
    add_files -fileset $demo_name -norecurse $demo_bench
    set memories [glob -nocomplain -directory $demo_out *.mem]
    if {[llength $memories]} { add_files -fileset $demo_name -norecurse $memories }
    set_property top $demo_top $fs
    set_property generic $demo_generics $fs
    set_property verilog_define $demo_defines $fs
    set_property xsim.elaborate.debug_level all $fs
    set_property xsim.elaborate.load_glbl false $fs
    set_property xsim.simulate.custom_tcl [file join $demo_out waves.tcl] $fs
    set_property xsim.simulate.wdb [demo_wave_database $root $demo_name] $fs
    set_property xsim.simulate.log_all_signals false $fs
    update_compile_order -fileset $demo_name
    puts "SIMULATION_SET $demo_name top=$demo_top"
}
current_fileset -simset [get_filesets transformer_rmsnorm_8wide_case0]
delete_fileset sim_1
puts "READY [file join $suite_dir optimization_demos.xpr]"
puts "Sources > Simulation Sources: right-click a simulation set > Make Active; Run Behavioral Simulation."
