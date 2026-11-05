# Shared builder for the generated complete-model project catalog.
source [file join $catalog_root scripts vivado_wave_helpers.tcl]
proc catalog_project {name top generics tests} {
    global catalog_root
    set dir [file join $catalog_root build vivado_projects $name]
    set wave_dir [file join $catalog_root "test waveform outputs" $name]
    file mkdir $wave_dir
    create_project -force $name $dir -part xcu250-figd2104-2L-e
    add_files -norecurse [glob -directory [file join $catalog_root rtl] *.sv]
    set_property top $top [get_filesets sources_1]
    set_property generic $generics [get_filesets sources_1]
    # These are model analysis projects, not board pinout/bitstream projects.
    set clock_file [file join $dir clock.xdc]
    set fd [open $clock_file w]
    puts $fd {if {[llength [get_ports -quiet clk]]} { create_clock -period 10.0 -name demo_clk [get_ports clk] }}
    close $fd
    add_files -fileset constrs_1 -norecurse $clock_file
    foreach test $tests {
        lassign $test set_name bench sim_top sim_generics defines memory waves
        create_fileset -simset $set_name
        set fs [get_filesets $set_name]
        set_property source_set sources_1 $fs
        set_property include_all_design_sources true $fs
        add_files -fileset $set_name -norecurse $bench
        set memories [glob -nocomplain -directory $memory *.mem]
        if {[llength $memories]} { add_files -fileset $set_name -norecurse $memories }
        set_property top $sim_top $fs
        set_property generic $sim_generics $fs
        set_property verilog_define $defines $fs
        set_property xsim.elaborate.debug_level all $fs
        set_property xsim.elaborate.load_glbl false $fs
        set_property xsim.simulate.custom_tcl $waves $fs
        set_property xsim.simulate.wdb [demo_wave_database $catalog_root $set_name $name] $fs
        set_property xsim.simulate.log_all_signals false $fs
        update_compile_order -fileset $set_name
    }
    if {[llength $tests]} {
        current_fileset -simset [get_filesets [lindex [lindex $tests 0] 0]]
        delete_fileset sim_1
    }
    update_compile_order -fileset sources_1
    puts "CATALOG_PROJECT $name top=$top simulation_sets=[llength $tests]"
    close_project
}
