// Alpha 6: integrated OS-mode layer harness. Streams im2col A (west) and W (north)
// from SRAM through skew_buf feeders into mac_array_recfg (mode=1), drains the
// per-PE accumulators south, applies ReLU with the real sfu, stores to PMEM, and
// checks against the NumPy golden. Counts cycles and act/weight/psum SRAM traffic.
// Layer dims are read at runtime from meta.txt, so one TB covers every layer.
`timescale 1ns/1ps
module os_core_tb;
  parameter bw=4, psum_bw=16, col=8, row=8, AW=13;

  reg clk=0, reset=1, mode=1, drain=0, en=0;
  reg [1:0] inst_w=0;
  reg [AW-1:0] xA=0, wA=0;
  reg xCEN=1, xWEN=1, wCEN=1, wWEN=1;
  reg [31:0] xD=0, wD=0;
  reg rd_valid=0;
  wire [31:0] xQ, wQ;
  wire [row*bw-1:0] west_in  = rd_valid ? xQ : {row*bw{1'b0}};
  wire [col*bw-1:0] north_in = rd_valid ? wQ : {col*bw{1'b0}};
  wire [row*bw-1:0] west_sk;
  wire [col*bw-1:0] north_sk;
  wire [psum_bw*col-1:0] out_s;
  wire [bw*col-1:0] out_s_w;
  wire [col-1:0] valid;

  sram_32b_os #(.aw(AW)) xmem (.CLK(clk), .D(xD), .Q(xQ), .CEN(xCEN), .WEN(xWEN), .A(xA));
  sram_32b_os #(.aw(AW)) wmem (.CLK(clk), .D(wD), .Q(wQ), .CEN(wCEN), .WEN(wWEN), .A(wA));

  skew_buf #(.bw(bw), .n(row)) sbw (.clk(clk), .reset(reset), .en(en), .in(west_in),  .out(west_sk));
  skew_buf #(.bw(bw), .n(col)) sbn (.clk(clk), .reset(reset), .en(en), .in(north_in), .out(north_sk));

  mac_array_recfg #(.bw(bw), .psum_bw(psum_bw), .col(col), .row(row)) dut (
    .clk(clk), .reset(reset), .mode(mode), .drain(drain),
    .out_s(out_s), .out_s_w(out_s_w),
    .in_w(west_sk), .in_n({psum_bw*col{1'b0}}), .in_n_w(north_sk),
    .inst_w(inst_w), .valid(valid));

  // SFU for ReLU on the drained words
  reg acc=0, relu_off=0;
  reg [psum_bw*col-1:0] sfu_in=0;
  wire [psum_bw*col-1:0] sfp_out;
  sfu #(.psum_bw(psum_bw), .col(col)) sfu_i (
    .clk(clk), .reset(1'b0), .acc(acc), .relu_off(relu_off), .psum_in(sfu_in), .sfp_out(sfp_out));

  integer P,Cout,Cin,K,Mt,Nt,Hout,Wout;
  integer pt,nt,k,d,i,t,p,idx,errors;
  integer meta, sc, xf, wf, gf;
  reg [31:0] wordbuf;
  reg [psum_bw*col-1:0] golden [0:4095];
  reg [psum_bw*col-1:0] pmem   [0:4095];
  reg [psum_bw*col-1:0] cap [0:row-1];

  // measurement counters (compute only; excludes file-load and final compare)
  integer act_reads=0, wgt_reads=0, psum_writes=0, psum_reads=0, cyc=0;
  always @(posedge clk) cyc <= cyc + 1;

  initial begin
    errors=0;
    meta=$fopen("meta.txt","r");
    sc=$fscanf(meta,"%d %d %d %d %d %d %d %d",P,Cout,Cin,K,Mt,Nt,Hout,Wout);
    $fclose(meta);
    // load xmem
    xf=$fopen("xmem.txt","r"); i=0;
    while ($fscanf(xf,"%b",wordbuf)==1) begin xmem.memory[i]=wordbuf; i=i+1; end
    $fclose(xf);
    wf=$fopen("wmem.txt","r"); i=0;
    while ($fscanf(wf,"%b",wordbuf)==1) begin wmem.memory[i]=wordbuf; i=i+1; end
    $fclose(wf);
    gf=$fopen("golden.txt","r"); i=0;
    while ($fscanf(gf,"%b",golden[i])==1) i=i+1;
    $fclose(gf);
    $display("OS layer: P=%0d Cout=%0d Cin=%0d K=%0d Mtiles=%0d Ntiles=%0d", P,Cout,Cin,K,Mt,Nt);

    #0.5 clk=0; reset=1; #0.5 clk=1;
    for (t=0;t<3;t=t+1) begin #0.5 clk=0; #0.5 clk=1; end

    for (pt=0; pt<Mt; pt=pt+1)
    for (nt=0; nt<Nt; nt=nt+1) begin
      // reset the array + feeders for a fresh output tile
      #0.5 clk=0; reset=1; en=0; drain=0; inst_w=0; rd_valid=0; xCEN=1; wCEN=1;
      #0.5 clk=1;
      #0.5 clk=0; reset=0; #0.5 clk=1;

      // ---- stream K contraction words; issue addr k at cycle s, Q at s+1 ----
      for (t=0; t<K+2*row+10; t=t+1) begin
        #0.5 clk=0;
          inst_w[1]=1'b1; inst_w[0]=1'b0;
          if (t<K) begin
            xCEN=0; xWEN=1; xA=pt*K+t;  act_reads=act_reads+1;
            wCEN=0; wWEN=1; wA=nt*K+t;  wgt_reads=wgt_reads+1;
          end else begin xCEN=1; wCEN=1; end
          en       = (t>=1);          // skew_buf shifts valid Q (data lags exec by 1)
          rd_valid = (t>=1 && t<=K);  // Q valid for k=0..K-1 at cycles 1..K
        #0.5 clk=1;
      end
      #0.5 clk=0; inst_w=0; en=0; rd_valid=0; xCEN=1; wCEN=1;
      #0.5 clk=1;

      // ---- drain: capture positions 7..0 ----
      for (d=0; d<row; d=d+1) begin
        #0.5 clk=0; drain=1; cap[row-1-d]=out_s;
        #0.5 clk=1;
      end
      #0.5 clk=0; drain=0; #0.5 clk=1;

      // ---- ReLU each drained word via the SFU, store to PMEM ----
      for (p=0; p<row; p=p+1) begin
        #0.5 clk=0; sfu_in=cap[p]; acc=1; relu_off=0;   // acc rising -> load psum
        #0.5 clk=1;
        #0.5 clk=0; acc=0;
          idx=(pt*Nt+nt)*8+p; pmem[idx]=sfp_out; psum_writes=psum_writes+1;
        #0.5 clk=1;
      end
    end

    // ---- check against golden ----
    for (idx=0; idx<Mt*Nt*8; idx=idx+1)
      if (pmem[idx] !== golden[idx]) begin
        if (errors<10) $display("MISMATCH idx %0d (pt*Nt+nt=%0d pos=%0d)\n got %032h\n exp %032h",
                                idx, idx/8, idx%8, pmem[idx], golden[idx]);
        errors=errors+1;
      end

    $display("");
    $display("############ OS layer measurement ############");
    $display("  mode                 : OS");
    $display("  array passes         : %0d  (Mtiles %0d x Ntiles %0d)", Mt*Nt, Mt, Nt);
    $display("  activation SRAM reads: %0d", act_reads);
    $display("  weight SRAM reads    : %0d", wgt_reads);
    $display("  PSUM SRAM writes     : %0d", psum_writes);
    $display("  PSUM SRAM reads      : %0d", psum_reads);
    $display("  PSUM traffic (words) : %0d", psum_writes+psum_reads);
    $display("  total cycles         : %0d", cyc);
    if (errors==0) $display("############ OS %0d outputs bit-exact, No error ############", Mt*Nt*8);
    else           $display("############ OS FAIL: %0d mismatches ############", errors);
    #10 $finish;
  end
endmodule
