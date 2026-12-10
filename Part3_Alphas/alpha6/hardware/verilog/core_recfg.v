// Alpha 6 core: ONE mode-switched core. WS (mode=0) = Part 1 (xmem + pmem only;
// reproduces core_tb.v bit-exact). OS (mode=1) adds a second 32b read port `wmem`
// for the north weight stream -- reported as the OS extra-port hardware cost in
// alpha6/README.md. xmem holds the (host im2col) activation stream in OS.
module core_recfg (clk, inst, mode, drain, os_en, D_xmem, D_wmem,
                   w_addr, w_cen, w_wen, ofifo_valid, sfp_out, reset);

  parameter bw = 4;
  parameter psum_bw = 16;
  parameter col = 8;
  parameter row = 8;
  parameter WAW = 13;               // OS weight SRAM address width (8192 words)

  input  clk, reset, mode, drain, os_en;
  input  [35:0] inst;
  input  [bw*row-1:0] D_xmem;
  input  [bw*col-1:0] D_wmem;       // OS weight word to load
  input  [WAW-1:0] w_addr;
  input  w_cen, w_wen;
  output ofifo_valid;
  output [psum_bw*col-1:0] sfp_out;

  wire [bw*row-1:0] Q_xmem;
  wire [bw*col-1:0] Q_wmem;
  wire [psum_bw*col-1:0] Q_pmem, D_pmem;

  sram_32b_w2048 xmem_instance (
      .CLK(clk), .D(D_xmem), .Q(Q_xmem), .CEN(inst[19]), .WEN(inst[18]), .A(inst[17:7]));

  sram_128b_w2048 pmem_instance (
      .CLK(clk), .D(D_pmem), .Q(Q_pmem), .CEN(inst[32]), .WEN(inst[31]), .A(inst[30:20]));

  // OS-only weight SRAM (second read port). Idle in WS (w_cen=1).
  sram_32b_os #(.aw(WAW)) wmem_instance (
      .CLK(clk), .D(D_wmem), .Q(Q_wmem), .CEN(w_cen), .WEN(w_wen), .A(w_addr));

  corelet_recfg #(.bw(bw), .psum_bw(psum_bw), .col(col), .row(row)) corelet_instance (
      .clk(clk), .reset(reset), .mode(mode), .inst(inst), .drain(drain), .os_en(os_en),
      .l0_in(Q_xmem), .wn_in(Q_wmem), .pmem_q(Q_pmem), .pmem_d(D_pmem),
      .ofifo_valid(ofifo_valid), .sfp_out(sfp_out));

endmodule
