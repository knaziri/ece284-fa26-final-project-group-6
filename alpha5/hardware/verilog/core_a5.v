// Alpha 5 core: Part 1's core (corelet + activation/weight XMEM + psum PMEM) with
// the activation decompressor spliced into the XMEM->L0 path. corelet.v and every
// submodule are REUSED UNMODIFIED; only this thin top is new.
//
// With act_decomp = 0 this is byte-for-byte Part 1 core.v behaviour (the decompressor
// is not even instantiated, use_decomp is constant 0). With act_decomp = 1, pulsing
// a5_start makes the decompressor drive the XMEM reads and feed reconstructed
// activation vectors into L0 (overriding l0_in / l0_wr) for a5_nvec vectors; all
// other stages (weight load, execute, OFIFO->PMEM, SFU) stay driven by `inst`.
module core_a5 (clk, reset, inst, D_xmem, sfp_out, ofifo_valid,
                a5_start, a5_mask_base, a5_data_base, a5_spad, a5_pad,
                a5_mask_words, a5_data_words, a5_busy);

  parameter bw = 4;
  parameter psum_bw = 16;
  parameter col = 8;
  parameter row = 8;
  parameter act_decomp = 0;          // 0 = vanilla Part 1 core; 1 = Alpha 5 decompression
  parameter grp = 2;                 // channels per compressed group
  // optional Alpha 1 / Alpha 2 switches, forwarded to corelet (all 0 = vanilla)
  parameter pipe_l0 = 0, pipe_mac = 0, pipe_ofifo = 0, zero_gate = 0, zero_skip = 0;

  input  clk, reset;
  input  [35:0] inst;
  input  [bw*row-1:0] D_xmem;
  output [psum_bw*col-1:0] sfp_out;
  output ofifo_valid;
  input  a5_start;
  input  [10:0] a5_mask_base, a5_data_base;
  input  [5:0]  a5_spad;
  input  [3:0]  a5_pad;
  input  [4:0]  a5_mask_words;
  input  [7:0]  a5_data_words;
  output a5_busy;

  wire [bw*row-1:0] Q_xmem;
  wire [psum_bw*col-1:0] Q_pmem, D_pmem;

  // ---- decompressor (only when act_decomp) ----
  wire [10:0] d_addr;  wire d_cen;
  wire [bw*row-1:0] d_vec;  wire d_vec_wr, d_busy;

  generate
  if (act_decomp) begin : a5
    act_decompressor #(.row(row), .bw(bw), .grp(grp)) decomp (
       .clk(clk), .reset(reset), .start(a5_start),
       .mask_base(a5_mask_base), .data_base(a5_data_base),
       .spad(a5_spad), .pad(a5_pad),
       .n_mask_words(a5_mask_words), .n_data_words(a5_data_words),
       .xmem_q(Q_xmem), .xmem_addr(d_addr), .xmem_cen(d_cen),
       .vec(d_vec), .vec_wr(d_vec_wr), .busy(d_busy));
  end
  else begin : no_a5
    wire unused = &{1'b0, a5_start, a5_mask_base, a5_data_base, a5_spad, a5_pad,
                    a5_mask_words, a5_data_words};
    assign d_addr = 0; assign d_cen = 1; assign d_vec = 0; assign d_vec_wr = 0; assign d_busy = 0;
  end
  endgenerate

  // stay on the decomp path through the final write strobe (busy clears on that same cycle)
  wire use_decomp = act_decomp && (d_busy || d_vec_wr);
  assign a5_busy = d_busy;

  // XMEM: address/enables come from the decompressor while it is feeding, else inst
  wire [10:0] x_A   = use_decomp ? d_addr : inst[17:7];
  wire        x_CEN = use_decomp ? d_cen  : inst[19];
  wire        x_WEN = use_decomp ? 1'b1   : inst[18];

  sram_32b_w2048 xmem_instance (
      .CLK(clk), .D(D_xmem), .Q(Q_xmem), .CEN(x_CEN), .WEN(x_WEN), .A(x_A));

  sram_128b_w2048 pmem_instance (
      .CLK(clk), .D(D_pmem), .Q(Q_pmem),
      .CEN(inst[32]), .WEN(inst[31]), .A(inst[30:20]));

  // corelet sees reconstructed vectors (and vec_wr as l0_wr) while decompressing
  wire [35:0] c_inst = use_decomp ? {inst[35:3], d_vec_wr, inst[1:0]} : inst;
  wire [bw*row-1:0] c_l0_in = use_decomp ? d_vec : Q_xmem;

  corelet #(.bw(bw), .psum_bw(psum_bw), .col(col), .row(row),
            .pipe_l0(pipe_l0), .pipe_mac(pipe_mac), .pipe_ofifo(pipe_ofifo),
            .zero_gate(zero_gate), .zero_skip(zero_skip)) corelet_instance (
      .clk(clk), .reset(reset), .inst(c_inst),
      .l0_in(c_l0_in), .pmem_q(Q_pmem), .pmem_d(D_pmem),
      .ofifo_valid(ofifo_valid), .sfp_out(sfp_out));

endmodule
