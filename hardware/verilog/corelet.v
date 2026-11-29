// corelet: everything that gets mapped on the FPGA (L0, MAC array, OFIFO, SFU,
// PMEM write-back mux). The SRAMs live in core.v.
//
// inst map ([33:0] identical to the course core_tb.v template). The two extra
// bits default to 0 = template behaviour, so the unmodified 34-bit template
// (zero-padded on this 36-bit port) still works:
//   [35]    relu_off  0: sfp_out = ReLU(acc) (template default), 1: raw accumulated psum
//   [34]    sfu_wb    PMEM write-data select (0: OFIFO output, 1: SFU output)
//   [33]    acc       SFU accumulate (first cycle of a burst loads, then adds)
//   [32]    CEN_pmem  [31] WEN_pmem  [30:20] A_pmem
//   [19]    CEN_xmem  [18] WEN_xmem  [17:7]  A_xmem
//   [6]     ofifo_rd
//   [5]     ififo_wr  (unused in WS: weights come from the west through L0)
//   [4]     ififo_rd  (unused in WS)
//   [3]     l0_rd     [2] l0_wr
//   [1]     execute   [0] load (kernel loading)
module corelet (clk, reset, inst, l0_in, pmem_q, pmem_d, ofifo_valid, sfp_out);

  parameter bw = 4;
  parameter psum_bw = 16;
  parameter col = 8;
  parameter row = 8;

  // Alpha 1 (pipelining), see hardware/Alpha1-Pipelining.md. All 0 = vanilla design.
  parameter pipe_l0    = 0;  // 1: register between the L0 read mux and the array west input
  parameter pipe_mac   = 0;  // 1: register between multiplier and adder in every MAC tile
  parameter pipe_ofifo = 0;  // 1: register between the array south output and the OFIFO

  input  clk;
  input  reset;
  input  [35:0] inst;
  input  [row*bw-1:0] l0_in;          // from xmem (activation or weight word)
  input  [psum_bw*col-1:0] pmem_q;    // from psum SRAM read port
  output [psum_bw*col-1:0] pmem_d;    // to psum SRAM write port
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
  wire [col-1:0] array_valid;

  // L0 -> array (data and its load/execute flags move together)
  wire [row*bw-1:0] array_in_w;
  wire [1:0] array_inst_w;

  generate
  if (pipe_l0) begin : l0_pipe
    reg [row*bw-1:0] l0_out_q;
    reg [1:0] inst_w_q;
    always @ (posedge clk) begin
      l0_out_q <= l0_out;
      if (reset) inst_w_q <= 2'b00;
      else       inst_w_q <= {execute, load};
    end
    assign array_in_w   = l0_out_q;
    assign array_inst_w = inst_w_q;
  end
  else begin : l0_comb
    assign array_in_w   = l0_out;
    assign array_inst_w = {execute, load};
  end
  endgenerate

  // array -> OFIFO (psum and its per-column write enable move together)
  wire [psum_bw*col-1:0] ofifo_in;
  wire [col-1:0] ofifo_wr;

  generate
  if (pipe_ofifo) begin : ofifo_pipe
    reg [psum_bw*col-1:0] array_out_q;
    reg [col-1:0] array_valid_q;
    always @ (posedge clk) begin
      array_out_q <= array_out;
      if (reset) array_valid_q <= {col{1'b0}};
      else       array_valid_q <= array_valid;
    end
    assign ofifo_in = array_out_q;
    assign ofifo_wr = array_valid_q;
  end
  else begin : ofifo_comb
    assign ofifo_in = array_out;
    assign ofifo_wr = array_valid;
  end
  endgenerate

  wire [psum_bw*col-1:0] ofifo_out;
  wire ofifo_full, ofifo_ready;

  // PMEM write data: OFIFO (psum movement) or SFU (accumulated / ReLU result)
  assign pmem_d = sfu_wb ? sfp_out : ofifo_out;

  l0 #(.row(row), .bw(bw)) l0_instance (
      .clk(clk),
      .in(l0_in),
      .out(l0_out),
      .rd(l0_rd),
      .wr(l0_wr),
      .o_full(l0_full),
      .reset(reset),
      .o_ready(l0_ready));

  mac_array #(.bw(bw), .psum_bw(psum_bw), .col(col), .row(row), .pipe(pipe_mac)) mac_array_instance (
      .clk(clk),
      .reset(reset),
      .out_s(array_out),
      .in_w(array_in_w),
      .in_n({psum_bw*col{1'b0}}),
      .inst_w(array_inst_w),
      .valid(array_valid));

  ofifo #(.col(col), .bw(psum_bw)) ofifo_instance (
      .clk(clk),
      .in(ofifo_in),
      .out(ofifo_out),
      .rd(ofifo_rd),
      .wr(ofifo_wr),
      .o_full(ofifo_full),
      .reset(reset),
      .o_ready(ofifo_ready),
      .o_valid(ofifo_valid));

  sfu #(.psum_bw(psum_bw), .col(col)) sfu_instance (
      .clk(clk),
      .reset(reset),
      .acc(acc),
      .relu_off(relu_off),
      .psum_in(pmem_q),
      .sfp_out(sfp_out));

endmodule
