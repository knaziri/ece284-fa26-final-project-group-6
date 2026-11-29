# Alpha 1 (pipelining): 190.5 MHz clock. The vanilla design closes at 8.000 ns.
set CLK_PERIOD 5.250
create_clock -name clk -period $CLK_PERIOD [get_ports clk]
derive_clock_uncertainty
