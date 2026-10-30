# Boardless timing envelope for the accelerator user-logic top.
# These virtual I/O delays are explicit analysis assumptions, not U250 pin
# assignments. A PCIe/XDMA shell supplies the actual clock and I/O boundary.
create_clock -name core_clk -period 4.000 [get_ports clk]
set_input_delay  -clock core_clk -max 0.500 [get_ports {s_axis_tdata[*] s_axis_tvalid m_axis_tready}]
set_output_delay -clock core_clk -max 0.500 [get_ports {s_axis_tready m_axis_tdata[*] m_axis_tvalid busy}]
set_false_path -from [get_ports rst_n]
