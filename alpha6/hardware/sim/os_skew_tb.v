// Alpha 6: OS path with the skew_buf feeders (as fed from SRAM: one raw word per
// cycle, same k on all lanes). Calibrates the streaming/drain timing in isolation.
`timescale 1ns/1ps
module os_skew_tb;
  parameter bw=4, psum_bw=16, col=8, row=8;
  parameter K=72;

  reg clk=0, reset=1, mode=1, drain=0, en=0;
  reg [1:0] inst_w=0;
  reg [row*bw-1:0] west_raw=0;
  reg [col*bw-1:0] north_raw=0;
  wire [row*bw-1:0] west_sk;
  wire [col*bw-1:0] north_sk;
  wire [psum_bw*col-1:0] out_s;
  wire [bw*col-1:0] out_s_w;
  wire [col-1:0] valid;

  skew_buf #(.bw(bw), .n(row)) sbw (.clk(clk), .reset(reset), .en(en), .in(west_raw),  .out(west_sk));
  skew_buf #(.bw(bw), .n(col)) sbn (.clk(clk), .reset(reset), .en(en), .in(north_raw), .out(north_sk));

  mac_array_recfg #(.bw(bw), .psum_bw(psum_bw), .col(col), .row(row)) dut (
    .clk(clk), .reset(reset), .mode(mode), .drain(drain),
    .out_s(out_s), .out_s_w(out_s_w),
    .in_w(west_sk), .in_n({psum_bw*col{1'b0}}), .in_n_w(north_sk),
    .inst_w(inst_w), .valid(valid));

  integer m,n,kk,t,d,errors,seed;
  reg [bw-1:0] A [0:row-1][0:K-1];
  reg signed [bw-1:0] Wt[0:K-1][0:col-1];
  reg signed [psum_bw-1:0] G[0:row-1][0:col-1];
  reg signed [psum_bw-1:0] cap[0:row-1][0:col-1];

  initial begin
    errors=0; seed=13;
    for (m=0;m<row;m=m+1) for (kk=0;kk<K;kk=kk+1) A[m][kk]=$random(seed)%16;
    for (kk=0;kk<K;kk=kk+1) for (n=0;n<col;n=n+1) Wt[kk][n]=($random(seed)%15)-7;
    for (m=0;m<row;m=m+1) for (n=0;n<col;n=n+1) begin
      G[m][n]=0; for (kk=0;kk<K;kk=kk+1) G[m][n]=G[m][n]+$signed({1'b0,A[m][kk]})*Wt[kk][n];
    end

    #0.5 clk=0; reset=1; en=0; drain=0; inst_w=0; west_raw=0; north_raw=0;
    #0.5 clk=1;
    for (t=0;t<4;t=t+1) begin #0.5 clk=0; #0.5 clk=1; end
    #0.5 clk=0; reset=0; #0.5 clk=1;

    // stream K raw words (same k on all lanes); skew_buf makes the diagonal.
    // data lags exec by one cycle (word index t-1) so row r's exec catches A[r][0].
    for (t=0; t<K+2*row+9; t=t+1) begin
      #0.5 clk=0;
        en=1; inst_w[1]=1'b1; inst_w[0]=1'b0;
        for (m=0;m<row;m=m+1) west_raw[bw*(m+1)-1 -: bw]  = (t>=1 && t-1<K)? A[m][t-1]  : {bw{1'b0}};
        for (n=0;n<col;n=n+1) north_raw[bw*(n+1)-1 -: bw] = (t>=1 && t-1<K)? Wt[t-1][n] : {bw{1'b0}};
      #0.5 clk=1;
    end
    #0.5 clk=0; inst_w=0; en=0; west_raw=0; north_raw=0;
    #0.5 clk=1;

    for (d=0; d<row; d=d+1) begin
      #0.5 clk=0; drain=1;
        for (n=0;n<col;n=n+1) cap[row-1-d][n]=$signed(out_s[psum_bw*(n+1)-1 -: psum_bw]);
      #0.5 clk=1;
    end
    #0.5 clk=0; drain=0; #0.5 clk=1;

    for (m=0;m<row;m=m+1) for (n=0;n<col;n=n+1)
      if (cap[m][n]!==G[m][n]) begin
        if (errors<12) $display("MISMATCH pos %0d ch %0d got %0d exp %0d", m,n,cap[m][n],G[m][n]);
        errors=errors+1;
      end
    if (errors==0) $display("OS SKEW OK: all %0dx%0d bit-exact (K=%0d)", row,col,K);
    else           $display("OS SKEW FAIL: %0d mismatches", errors);
    #10 $finish;
  end
endmodule
