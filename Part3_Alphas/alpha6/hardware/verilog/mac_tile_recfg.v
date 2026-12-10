// Alpha 6: reconfigurable WS/OS PE tile.
//   mode = 0 (WS): behaviourally identical to the vanilla hardware/verilog mac_tile
//                  (pipe=0, zero_gate=0). Weight stationary in b_q; a flows W->E;
//                  out_s = a_q*b_q + in_n (psum flows N->S). in_n_w/out_s_w unused.
//   mode = 1 (OS): weight w_q flows N->S (in_n_w -> out_s_w); activation a flows
//                  W->E; acc_q += a_q*w_q every execute cycle. During `drain`,
//                  acc_q shifts south (acc_q <= in_n; out_s = acc_q), so a column
//                  becomes an 8-deep accumulator shift register read at the bottom.
module mac_tile_recfg (clk, reset, mode, drain, in_w, out_e, inst_w, inst_e,
                       in_n, out_s, in_n_w, out_s_w);

parameter bw = 4;
parameter psum_bw = 16;

input  clk, reset, mode, drain;
input  [bw-1:0] in_w;          // west: activation (both modes); weight word on load (WS)
output [bw-1:0] out_e;
input  [1:0] inst_w;           // [1]=execute, [0]=load (kernel loading, WS only)
output [1:0] inst_e;
input  [psum_bw-1:0] in_n;     // north psum (WS) / north accumulator (OS drain)
output [psum_bw-1:0] out_s;
input  [bw-1:0] in_n_w;        // north weight (OS only)
output [bw-1:0] out_s_w;

reg [1:0] inst_q;
reg [bw-1:0] a_q;
reg [bw-1:0] b_q;              // WS stationary weight
reg [psum_bw-1:0] c_q;         // WS psum from north
reg load_ready_q;
reg [bw-1:0] w_q;              // OS weight flowing south
reg signed [psum_bw-1:0] acc_q;// OS accumulator

// WS product + psum (identical arithmetic to the vanilla `mac` module)
wire [psum_bw-1:0] mac_out;
mac #(.bw(bw), .psum_bw(psum_bw)) mac_instance (.a(a_q), .b(b_q), .c(c_q), .out(mac_out));

// OS product: unsigned activation * signed weight
wire signed [bw:0]     a_pad_os = {1'b0, a_q};
wire signed [bw-1:0]   w_s      = w_q;
wire signed [2*bw:0]   prod_os  = a_pad_os * w_s;

assign out_e   = a_q;
assign inst_e  = inst_q;
assign out_s_w = w_q;
assign out_s   = mode ? acc_q : mac_out;

always @ (posedge clk) begin
  if (reset) begin
    inst_q       <= 2'b00;
    load_ready_q <= 1'b1;
    a_q          <= 0;
    b_q          <= 0;
    c_q          <= 0;
    w_q          <= 0;
    acc_q        <= 0;
  end
  else if (!mode) begin
    // ---------- WS: verbatim vanilla mac_tile behaviour ----------
    inst_q[1] <= inst_w[1];
    c_q       <= in_n;
    if (inst_w[0] | inst_w[1])
      a_q <= in_w;
    if (inst_w[0] & load_ready_q) begin
      b_q          <= in_w;
      load_ready_q <= 1'b0;
    end
    if (load_ready_q == 1'b0)
      inst_q[0] <= inst_w[0];
  end
  else begin
    // ---------- OS ----------
    inst_q <= inst_w;                 // propagate execute east (per-column skew)
    if (drain) begin
      acc_q <= in_n;                  // shift accumulators south
    end
    else begin
      w_q <= in_n_w;                  // weight streams south every cycle (zero-padded outside K)
      if (inst_w[1]) begin
        a_q   <= in_w;                // activation streams east on execute
        acc_q <= acc_q + prod_os;     // output-stationary accumulate
      end
    end
  end
end

endmodule
