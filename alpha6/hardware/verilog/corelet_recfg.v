// Alpha 6 corelet: ONE mapped core that runs both dataflows, selected by `mode`.
//   mode=0 (WS): byte-for-byte the vanilla path (L0 -> array -> OFIFO -> SFU -> PMEM mux);
//                reduces to exactly the Part 1 corelet, reproduces it bit-exact.
//   mode=1 (OS): the activation stream (l0_in) and weight stream (wn_in) go through skew_buf
//                feeders into the array's west / north edges; `os_en` is the OS execute; the
//                `drain` phase shifts the per-PE accumulators south, which are ReLU'd by the
//                SAME sfu and written to PMEM.  All OS additions are gated so mode=0 is untouched.
module corelet_recfg (clk, reset, mode, inst, drain, os_en,
                      l0_in, wn_in, pmem_q, pmem_d, ofifo_valid, sfp_out);

  parameter bw = 4;
  parameter psum_bw = 16;
  parameter col = 8;
  parameter row = 8;

  input  clk, reset, mode, drain, os_en;
  input  [35:0] inst;
  input  [row*bw-1:0] l0_in;        // xmem Q: WS act/weight word, or OS activation stream word
  input  [bw*col-1:0] wn_in;        // wmem Q: OS weight stream word (unused in WS)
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

  // WS west feeder (L0)
  wire [row*bw-1:0] l0_out;
  wire l0_full, l0_ready;
  l0 #(.row(row), .bw(bw)) l0_instance (
      .clk(clk), .in(l0_in), .out(l0_out), .rd(l0_rd), .wr(l0_wr),
      .o_full(l0_full), .reset(reset), .o_ready(l0_ready));

  // OS feeders (skew buffers): west = activation stream, north = weight stream.
  // The skew enable trails os_en (array execute) by one cycle, because the SRAM read
  // data arrives one cycle after its address — so array execute leads the data by one.
  reg os_en_q;
  always @(posedge clk) os_en_q <= reset ? 1'b0 : os_en;
  wire [row*bw-1:0] sk_w;
  wire [col*bw-1:0] sk_n;
  skew_buf #(.bw(bw), .n(row)) skew_west  (.clk(clk), .reset(reset), .en(os_en_q), .in(l0_in), .out(sk_w));
  skew_buf #(.bw(bw), .n(col)) skew_north (.clk(clk), .reset(reset), .en(os_en_q), .in(wn_in), .out(sk_n));

  // array inputs: mode selects WS (stationary/L0) vs OS (skewed streams)
  wire [row*bw-1:0]      array_in_w   = mode ? sk_w : l0_out;
  wire [1:0]             array_inst_w = mode ? {os_en, 1'b0} : {execute, load};
  wire [bw*col-1:0]      array_in_nw  = mode ? sk_n : {bw*col{1'b0}};
  wire                   array_drain  = mode ? drain : 1'b0;

  wire [psum_bw*col-1:0] array_out;
  wire [bw*col-1:0]      array_out_w;
  wire [col-1:0]         array_valid;

  mac_array_recfg #(.bw(bw), .psum_bw(psum_bw), .col(col), .row(row)) mac_array_instance (
      .clk(clk), .reset(reset), .mode(mode), .drain(array_drain),
      .out_s(array_out), .out_s_w(array_out_w),
      .in_w(array_in_w), .in_n({psum_bw*col{1'b0}}), .in_n_w(array_in_nw),
      .inst_w(array_inst_w), .valid(array_valid));

  // WS psum movement path
  wire [psum_bw*col-1:0] ofifo_out;
  wire ofifo_full, ofifo_ready;
  ofifo #(.col(col), .bw(psum_bw)) ofifo_instance (
      .clk(clk), .in(array_out), .out(ofifo_out), .rd(ofifo_rd), .wr(array_valid),
      .o_full(ofifo_full), .reset(reset), .o_ready(ofifo_ready), .o_valid(ofifo_valid));

  // SFU: WS accumulates PMEM reads; OS ReLUs the drained accumulators straight from the array
  wire [psum_bw*col-1:0] sfu_in = mode ? array_out : pmem_q;
  sfu #(.psum_bw(psum_bw), .col(col)) sfu_instance (
      .clk(clk), .reset(reset), .acc(acc), .relu_off(relu_off),
      .psum_in(sfu_in), .sfp_out(sfp_out));

  // PMEM write data: OS -> ReLU'd drain word; WS -> OFIFO psum or SFU result (as Part 1)
  assign pmem_d = mode ? sfp_out : (sfu_wb ? sfp_out : ofifo_out);

endmodule
