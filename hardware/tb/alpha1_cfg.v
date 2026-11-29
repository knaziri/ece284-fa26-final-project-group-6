// Alpha 1 (pipelining): turns the pipeline stages on without touching the testbench.
// Compile it as an extra root module next to core_tb.v (see Alpha1-Pipelining.md):
//
//   iverilog -o compiled -c filelist core_tb.v tb/alpha1_cfg.v && vvp compiled
//
// Optional overrides: -DALPHA1_DUT=<path to the core instance>, and
// -DALPHA1_L0=0 / -DALPHA1_MAC=0 / -DALPHA1_OFIFO=0 to switch single stages off.
`ifndef ALPHA1_DUT
  `define ALPHA1_DUT core_tb.core_instance
`endif
`ifndef ALPHA1_L0
  `define ALPHA1_L0 1
`endif
`ifndef ALPHA1_MAC
  `define ALPHA1_MAC 1
`endif
`ifndef ALPHA1_OFIFO
  `define ALPHA1_OFIFO 1
`endif

module alpha1_cfg;
  defparam `ALPHA1_DUT.pipe_l0    = `ALPHA1_L0;
  defparam `ALPHA1_DUT.pipe_mac   = `ALPHA1_MAC;
  defparam `ALPHA1_DUT.pipe_ofifo = `ALPHA1_OFIFO;
endmodule
