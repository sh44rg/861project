# Display packed INT8 vectors as signed bytes, rather than one wide integer.
# XSim supports individual bit objects but not add_wave on array slices.
proc add_int8_wave {object label lanes} {
    set group [add_wave_group $label]
    for {set lane 0} {$lane < $lanes} {incr lane} {
        set bus [add_wave_virtual_bus -into $group -radix dec [format {lane_%d [%d:%d]} $lane [expr {$lane*8+7}] [expr {$lane*8}]]]
        for {set bit [expr {$lane*8+7}]} {$bit >= $lane*8} {incr bit -1} {
            add_wave -into $bus -radix bin [format {%s[%d]} $object $bit]
        }
    }
}
