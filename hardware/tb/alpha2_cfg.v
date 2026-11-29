// Alpha 2 (sparsity): turns on PE zero-operand gating on unmodified core_tb.v
// (or core_smoke_tb.v) without touching the testbench.
//
//   iverilog -g2012 -o compiled -c filelist core_tb.v tb/alpha2_cfg.v && vvp compiled
//
// Combine with Alpha 1:
//   iverilog -g2012 -o compiled -c filelist core_tb.v tb/alpha1_cfg.v tb/alpha2_cfg.v && vvp compiled
`ifndef ALPHA2_DUT
  `define ALPHA2_DUT core_tb.core_instance
`endif
`ifndef ALPHA2_ZERO_GATE
  `define ALPHA2_ZERO_GATE 1
`endif
`ifndef ALPHA2_ZERO_SKIP
  `define ALPHA2_ZERO_SKIP 0
`endif

module alpha2_cfg;
  defparam `ALPHA2_DUT.zero_gate = `ALPHA2_ZERO_GATE;
  defparam `ALPHA2_DUT.zero_skip = `ALPHA2_ZERO_SKIP;
endmodule
