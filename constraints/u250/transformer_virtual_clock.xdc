# Boardless synthesis constraint for the Transformer RTL. This is an assumed
# virtual clock only; there are no U250 board pins or host interface here.
create_clock -name core_clk -period 10.000 [get_ports clk]
