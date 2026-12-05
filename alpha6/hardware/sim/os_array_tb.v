// Alpha 6: OS-mode array bring-up. Drives mac_array_recfg (mode=1) with a skewed
// matmul A[M x K] . W[K x N], output-stationary, then drains south and checks the
// 8x8 output block against an in-TB integer golden. Pure array test (no SRAM).
`timescale 1ns/1ps
module os_array_tb;
  parameter bw = 4, psum_bw = 16, col = 8, row = 8;
  parameter K = 12;

  reg clk = 0, reset = 1, mode = 1, drain = 0;
  reg [1:0] inst_w = 0;
  reg [row*bw-1:0] in_w = 0;
  reg [col*bw-1:0] in_n_w = 0;
  wire [psum_bw*col-1:0] out_s, out_s_w_unused;
  wire [bw*col-1:0] out_s_w;
  wire [col-1:0] valid;

  mac_array_recfg #(.bw(bw), .psum_bw(psum_bw), .col(col), .row(row)) dut (
    .clk(clk), .reset(reset), .mode(mode), .drain(drain),
    .out_s(out_s), .out_s_w(out_s_w),
    .in_w(in_w), .in_n({psum_bw*col{1'b0}}), .in_n_w(in_n_w),
    .inst_w(inst_w), .valid(valid));

  integer m, n, kk, t, d, errors;
  reg  [bw-1:0]            A [0:row-1][0:K-1];   // activations (unsigned 0..15)
  reg  signed [bw-1:0]     Wt[0:K-1][0:col-1];   // weights (signed -7..7)
  reg  signed [psum_bw-1:0] G [0:row-1][0:col-1];// golden OUT[M][N]
  reg  signed [psum_bw-1:0] cap [0:row-1][0:col-1];

  // helper: west-edge value for row r at cycle t  (present A[r][k] at t = k+r+1)
  function [bw-1:0] westval(input integer r, input integer tc);
    integer kidx; begin kidx = tc-1-r;
      westval = (kidx>=0 && kidx<K) ? A[r][kidx] : {bw{1'b0}};
    end
  endfunction
  // north-edge value for col c at cycle t  (present W[k][c] at t = k+c+1)
  function [bw-1:0] northval(input integer c, input integer tc);
    integer kidx; begin kidx = tc-1-c;
      northval = (kidx>=0 && kidx<K) ? Wt[kidx][c] : {bw{1'b0}};
    end
  endfunction

  integer seed = 7;
  initial begin
    errors = 0;
    // random stimulus + golden
    for (m=0;m<row;m=m+1) for (kk=0;kk<K;kk=kk+1) A[m][kk]  = $random(seed) % 16;
    for (kk=0;kk<K;kk=kk+1) for (n=0;n<col;n=n+1) Wt[kk][n] = ($random(seed) % 15) - 7;
    for (m=0;m<row;m=m+1) for (n=0;n<col;n=n+1) begin
      G[m][n] = 0;
      for (kk=0;kk<K;kk=kk+1) G[m][n] = G[m][n] + $signed({1'b0,A[m][kk]}) * Wt[kk][n];
    end

    // reset
    #0.5 clk=0; reset=1; drain=0; inst_w=0; in_w=0; in_n_w=0;
    #0.5 clk=1;
    for (t=0;t<4;t=t+1) begin #0.5 clk=0; #0.5 clk=1; end
    #0.5 clk=0; reset=0;
    #0.5 clk=1;

    // ---- stream K contraction steps, output-stationary accumulate ----
    for (t=0; t<K+2*row+6; t=t+1) begin
      #0.5 clk=0;
        inst_w[1] = 1'b1; inst_w[0] = 1'b0;   // execute (OS accumulate)
        for (m=0;m<row;m=m+1) in_w[bw*(m+1)-1 -: bw]   = westval(m, t);
        for (n=0;n<col;n=n+1) in_n_w[bw*(n+1)-1 -: bw] = northval(n, t);
      #0.5 clk=1;
    end
    #0.5 clk=0; inst_w=0; in_w=0; in_n_w=0;
    #0.5 clk=1;

    // ---- drain: shift accumulators south, bottom row out_s = position 7,6,..,0 ----
    for (d=0; d<row; d=d+1) begin
      #0.5 clk=0; drain=1;
        for (n=0;n<col;n=n+1) cap[row-1-d][n] = $signed(out_s[psum_bw*(n+1)-1 -: psum_bw]);
      #0.5 clk=1;
    end
    #0.5 clk=0; drain=0;
    #0.5 clk=1;

    // ---- check ----
    for (m=0;m<row;m=m+1) for (n=0;n<col;n=n+1) begin
      if (cap[m][n] !== G[m][n]) begin
        if (errors<12) $display("MISMATCH pos %0d ch %0d: got %0d exp %0d", m, n, cap[m][n], G[m][n]);
        errors = errors + 1;
      end
    end
    if (errors==0) $display("OS ARRAY OK: all %0dx%0d outputs bit-exact (K=%0d)", row, col, K);
    else           $display("OS ARRAY FAIL: %0d mismatches", errors);
    #10 $finish;
  end
endmodule
