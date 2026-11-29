# Alpha 2 (sparsity, combined with Alpha 1 pipelining): 5.25 ns target clock.
# If synthesizing standalone Alpha 2 (pipe_* = 0), change CLK_PERIOD to 8.000.
set CLK_PERIOD 5.250
create_clock -name clk -period $CLK_PERIOD [get_ports clk]
derive_clock_uncertainty
