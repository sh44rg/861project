# Display packed INT8 vectors as signed bytes, rather than one wide integer.
# XSim supports individual bit objects but not add_wave on array slices.
proc demo_wave_database {root name {model ""}} {
    set output [file join $root "test waveform outputs"]
    set aliases [file join $root build wave_paths]
    if {$model ne ""} {
        set output [file join $output $model]
        set aliases [file join $aliases $model]
    }
    file mkdir $output $aliases
    set target [file join $output ${name}.wdb]
    set alias [file join $aliases ${name}.wdb]
    # Vivado's generated XSim launch command does not quote spaces in WDB paths.
    # A leaf symlink keeps that command space-free while data lives in output.
    if {![catch {file type $alias} kind]} {
        if {$kind ne "link" || [file readlink $alias] ne $target} {
            error "Unexpected file at waveform alias: $alias"
        }
    } else {
        exec ln -s -- $target $alias
    }
    return $alias
}

proc add_int8_wave {object label lanes} {
    set group [add_wave_group $label]
    for {set lane 0} {$lane < $lanes} {incr lane} {
        set bus [add_wave_virtual_bus -into $group -radix dec [format {lane_%d [%d:%d]} $lane [expr {$lane*8+7}] [expr {$lane*8}]]]
        for {set bit [expr {$lane*8+7}]} {$bit >= $lane*8} {incr bit -1} {
            add_wave -into $bus -radix bin [format {%s[%d]} $label $bit]
        }
    }
}
