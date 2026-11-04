if {![llength $argv]} { error "Pass one or more generated create_project.tcl files" }
foreach configuration $argv {
    source $configuration
    launch_simulation -mode behavioral
    close_sim -force
    set simulation_dir [file join $demo_out project ${demo_name}.sim sim_1 behav xsim]
    set log_file [file join $simulation_dir simulate.log]
    set stream [open $log_file r]
    set log [read $stream]
    close $stream
    file copy -force $log_file [file join $demo_out simulation.log]
    foreach name {hw_logits.txt hw_penultimate.txt} {
        set source_file [file join $simulation_dir $name]
        if {[file exists $source_file]} { file copy -force $source_file [file join $demo_out $name] }
    }
    if {[string first $demo_marker $log] < 0} { error "Missing $demo_marker in $log_file" }
    puts "DEMO_PASS $demo_top $demo_out"
    close_project
}
