// Alpha 6 corelet: WS datapath wired exactly like the vanilla hardware/verilog
// corelet (L0 -> array -> OFIFO -> SFU -> PMEM mux), but using the reconfigurable
// mac_array_recfg. mode=0 reproduces Part 1 bit-exact. (The OS path drives the
// array directly from its own testbench harness; this corelet is the WS wrapper.)
module corelet_recfg (clk, reset, mode, inst, l0_in, pmem_q, pmem_d, ofifo_valid, sfp_out);

  parameter bw = 4;
  parameter psum_bw = 16;
  parameter col = 8;
  parameter row = 8;

  input  clk;
  input  reset;
  input  mode;
  input  [35:0] inst;
  input  [row*bw-1:0] l0_in;
  input  [psum_bw*col-1:0] pmem_q;
  output [psum_bw*col-1:0] pmem_d;
  output ofifo_valid;
  output [psum_bw*col-1:0] sfp_out;

  wire relu_off  = inst[35];
  wire sfu_wb    = inst[34];
  wire acc       = inst[33];
  wire ofifo_rd  = inst[6];
  wire l0_rd     = inst[3];
  wire l0_wr     = inst[2];
  wire execute   = inst[1];
  wire load      = inst[0];

  wire [row*bw-1:0] l0_out;
  wire l0_full, l0_ready;
  wire [psum_bw*col-1:0] array_out;
  wire [bw*col-1:0]      array_out_w;   // OS weight exit (unused in WS)
  wire [col-1:0] array_valid;

  l0 #(.row(row), .bw(bw)) l0_instance (
      .clk(clk), .in(l0_in), .out(l0_out), .rd(l0_rd), .wr(l0_wr),
      .o_full(l0_full), .reset(reset), .o_ready(l0_ready));

  mac_array_recfg #(.bw(bw), .psum_bw(psum_bw), .col(col), .row(row)) mac_array_instance (
      .clk(clk), .reset(reset), .mode(mode), .drain(1'b0),
      .out_s(array_out), .out_s_w(array_out_w),
      .in_w(l0_out), .in_n({psum_bw*col{1'b0}}), .in_n_w({bw*col{1'b0}}),
      .inst_w({execute, load}), .valid(array_valid));

  wire [psum_bw*col-1:0] ofifo_out;
  wire ofifo_full, ofifo_ready;

  ofifo #(.col(col), .bw(psum_bw)) ofifo_instance (
      .clk(clk), .in(array_out), .out(ofifo_out), .rd(ofifo_rd), .wr(array_valid),
      .o_full(ofifo_full), .reset(reset), .o_ready(ofifo_ready), .o_valid(ofifo_valid));

  sfu #(.psum_bw(psum_bw), .col(col)) sfu_instance (
      .clk(clk), .reset(reset), .acc(acc), .relu_off(relu_off),
      .psum_in(pmem_q), .sfp_out(sfp_out));

  assign pmem_d = sfu_wb ? sfp_out : ofifo_out;

endmodule
