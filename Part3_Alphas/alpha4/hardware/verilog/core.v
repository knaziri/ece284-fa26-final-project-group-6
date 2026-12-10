// core: corelet + activation/weight SRAM (xmem) + psum SRAM (pmem).
// Only corelet.v is mapped onto the FPGA.
module core (clk, inst, ofifo_valid, D_xmem, sfp_out, reset);

  parameter bw = 4;
  parameter psum_bw = 16;
  parameter col = 8;
  parameter row = 8;
  parameter pipe_l0    = 0;  // Alpha 1 pipeline switches, see corelet.v
  parameter pipe_mac   = 0;
  parameter pipe_ofifo = 0;
  parameter zero_gate  = 0;  // Alpha 2 sparsity switches, see corelet.v
  parameter zero_skip  = 0;

  input  clk;
  input  reset;
  input  [35:0] inst;   // [33:0] = course template map, [34] sfu_wb, [35] relu_off (see corelet.v)
  input  [bw*row-1:0] D_xmem;
  output ofifo_valid;
  output [psum_bw*col-1:0] sfp_out;

  wire [bw*row-1:0] Q_xmem;
  wire [psum_bw*col-1:0] Q_pmem;
  wire [psum_bw*col-1:0] D_pmem;

  // activation & weight SRAM
  sram_32b_w2048 xmem_instance (
      .CLK(clk),
      .D(D_xmem),
      .Q(Q_xmem),
      .CEN(inst[19]),
      .WEN(inst[18]),
      .A(inst[17:7]));

  // psum SRAM: written from OFIFO (psum movement) or SFU (acc / ReLU store-back),
  // read by the SFU
  sram_128b_w2048 pmem_instance (
      .CLK(clk),
      .D(D_pmem),
      .Q(Q_pmem),
      .CEN(inst[32]),
      .WEN(inst[31]),
      .A(inst[30:20]));

  corelet #(.bw(bw), .psum_bw(psum_bw), .col(col), .row(row),
            .pipe_l0(pipe_l0), .pipe_mac(pipe_mac), .pipe_ofifo(pipe_ofifo),
            .zero_gate(zero_gate), .zero_skip(zero_skip)) corelet_instance (
      .clk(clk),
      .reset(reset),
      .inst(inst),
      .l0_in(Q_xmem),
      .pmem_q(Q_pmem),
      .pmem_d(D_pmem),
      .ofifo_valid(ofifo_valid),
      .sfp_out(sfp_out));

endmodule
