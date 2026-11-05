create_clock -name claim_clk -period 5.000
set claim_inputs [get_ports -filter {DIRECTION == IN && NAME != clk && NAME != rst_n}]
set claim_outputs [get_ports -filter {DIRECTION == OUT}]
if {[llength $claim_inputs]} {set_input_delay -clock claim_clk -max 0.500 $claim_inputs}
if {[llength $claim_outputs]} {set_output_delay -clock claim_clk -max 0.500 $claim_outputs}
if {[llength [get_ports -quiet rst_n]]} {set_false_path -from [get_ports rst_n]}
