// Alpha 6: WS <-> OS reconfigurable array, self-contained testbench.
//
// ONE mode-switched core (core_recfg) runs BOTH dataflows on the SAME features[27] layer
// (8->8 3x3 conv, pad 1, stride 1, 4x4 map, real test image 0), in one simulation:
//   Phase 1  WS (mode=0): the verbatim Part 1 weight-stationary flow. Reproduces the Part 1
//            result bit-exact (324 psum words + 16 ReLU outputs), 2078 cycles.
//   Phase 2  OS (mode=1): output-stationary. The im2col activation stream (os_xmem) and weight
//            stream (os_wmem) feed the in-core skew buffers; each PE accumulates one output, the
//            whole K=Cin*9 reduces in-array (no per-kij psum spill), then the accumulators drain
//            south and the in-core SFU applies ReLU. Bit-exact to the same layer's golden.
//
// All stimulus is headerless packed files read by bare name with $readmemb:
//   WS: ws_act.txt(36) ws_weight.txt(72) ws_goldpsum.txt(324) ws_goldout.txt(16)
//   OS: os_xmem.txt(144) os_wmem.txt(72) os_golden.txt(16)
// Regenerate with: software/gen_a6.py --act-npy <img>.npy --weight-npy <w>.npy
// Runs in one pass with:  iverilog -o compiled -c filelist   then   vvp compiled
`timescale 1ns/1ps

module core_tb;

  parameter bw = 4, psum_bw = 16, col = 8, row = 8, WAW = 13;
  parameter len_kij = 9, len_nij = 36, len_onij = 16;
  localparam SPAD = 6, SOUT = 4;
  parameter ACC_BASE = 11'd512, RELU_BASE = 11'd768, WBASE = 11'd1024;
  // OS dims for this layer (P=16 positions, Cout=8, K=Cin*9=72, Mt=2 pos tiles, Nt=1 chan tile)
  localparam P = 16, OSK = 72, MT = 2, NT = 1;

  reg clk = 0, reset = 1;
  reg mode = 0, drain = 0, os_en = 0;
  reg relu_off = 0, sfu_wb = 0, acc = 0, ofifo_rd = 0, l0_rd = 0, l0_wr = 0, execute = 0, load = 0;
  reg CEN_x = 1, WEN_x = 1;  reg [10:0] A_x = 0;
  reg CEN_p = 1, WEN_p = 1;  reg [10:0] A_p = 0;
  reg [bw*row-1:0] D_xmem = 0;
  reg [bw*col-1:0] D_wmem = 0;  reg [WAW-1:0] w_addr = 0;  reg w_cen = 1, w_wen = 1;
  wire [35:0] inst;
  wire [psum_bw*col-1:0] sfp_out;  wire ofifo_valid;

  assign inst[35]=relu_off; assign inst[34]=sfu_wb; assign inst[33]=acc;
  assign inst[32]=CEN_p; assign inst[31]=WEN_p; assign inst[30:20]=A_p;
  assign inst[19]=CEN_x; assign inst[18]=WEN_x; assign inst[17:7]=A_x;
  assign inst[6]=ofifo_rd; assign inst[5]=0; assign inst[4]=0;
  assign inst[3]=l0_rd; assign inst[2]=l0_wr; assign inst[1]=execute; assign inst[0]=load;

  core_recfg #(.bw(bw), .psum_bw(psum_bw), .col(col), .row(row), .WAW(WAW)) dut (
    .clk(clk), .inst(inst), .mode(mode), .drain(drain), .os_en(os_en),
    .D_xmem(D_xmem), .D_wmem(D_wmem), .w_addr(w_addr), .w_cen(w_cen), .w_wen(w_wen),
    .ofifo_valid(ofifo_valid), .sfp_out(sfp_out), .reset(reset));

  integer t, i, j, kij, pt, nt, p, idx, nij, ws_err, os_err;
  integer cyc = 0;  always @(posedge clk) cyc <= cyc + 1;

  // WS stimulus / golden
  reg [bw*row-1:0]      ws_act   [0:len_nij-1];
  reg [bw*row-1:0]      ws_w     [0:len_kij*col-1];
  reg [psum_bw*col-1:0] ws_gpsum [0:len_kij*len_nij-1];
  reg [psum_bw*col-1:0] ws_gout  [0:len_onij-1];
  // OS stimulus / golden
  reg [bw*row-1:0]      Aw [0:MT*OSK-1];
  reg [bw*col-1:0]      Ww [0:NT*OSK-1];
  reg [psum_bw*col-1:0] os_gold [0:MT*NT*8-1];

  task tick; begin #0.5 clk=1'b0; #0.5 clk=1'b1; end endtask

  initial begin
    ws_err = 0; os_err = 0;
    $readmemb("ws_act.txt",     ws_act);
    $readmemb("ws_weight.txt",  ws_w);
    $readmemb("ws_goldpsum.txt",ws_gpsum);
    $readmemb("ws_goldout.txt", ws_gout);
    $readmemb("os_xmem.txt",    Aw);
    $readmemb("os_wmem.txt",    Ww);
    $readmemb("os_golden.txt",  os_gold);

    // ==================== PHASE 1: WEIGHT-STATIONARY (mode=0) ====================
    mode = 0; drain = 0; os_en = 0; w_cen = 1; w_wen = 1;
    #0.5 clk=1'b0; reset=1; #0.5 clk=1'b1;
    for (i=0;i<10;i=i+1) tick;
    #0.5 clk=1'b0; reset=0; #0.5 clk=1'b1; tick;

    // activations -> XMEM 0..35
    A_x=0;
    for (t=0;t<len_nij;t=t+1) begin
      #0.5 clk=1'b0; D_xmem=ws_act[t]; WEN_x=0; CEN_x=0; if(t>0) A_x=A_x+1; #0.5 clk=1'b1;
    end
    #0.5 clk=1'b0; WEN_x=1; CEN_x=1; A_x=0; #0.5 clk=1'b1;

    for (kij=0; kij<len_kij; kij=kij+1) begin
      // per-kij reset
      #0.5 clk=1'b0; reset=1; #0.5 clk=1'b1;
      for (i=0;i<10;i=i+1) tick;
      #0.5 clk=1'b0; reset=0; #0.5 clk=1'b1; tick;
      // weights -> XMEM weight region
      A_x=WBASE;
      for (t=0;t<col;t=t+1) begin
        #0.5 clk=1'b0; D_xmem=ws_w[kij*col+t]; WEN_x=0; CEN_x=0; if(t>0) A_x=A_x+1; #0.5 clk=1'b1;
      end
      #0.5 clk=1'b0; WEN_x=1; CEN_x=1; A_x=0; #0.5 clk=1'b1;
      // weights XMEM -> L0
      A_x=WBASE;
      for (t=0;t<col+1;t=t+1) begin
        #0.5 clk=1'b0;
          if (t<col) begin WEN_x=1; CEN_x=0; if(t>0) A_x=A_x+1; end else begin WEN_x=1; CEN_x=1; end
          l0_wr=(t>0);
        #0.5 clk=1'b1;
      end
      #0.5 clk=1'b0; l0_wr=0; CEN_x=1; A_x=0; #0.5 clk=1'b1;
      // kernel load into PEs
      for (t=0;t<col;t=t+1) begin #0.5 clk=1'b0; l0_rd=1; load=1; #0.5 clk=1'b1; end
      #0.5 clk=1'b0; load=0; l0_rd=0; #0.5 clk=1'b1;
      for (i=0;i<10;i=i+1) tick;
      // activation XMEM -> L0
      A_x=0;
      for (t=0;t<len_nij+1;t=t+1) begin
        #0.5 clk=1'b0;
          if (t<len_nij) begin WEN_x=1; CEN_x=0; if(t>0) A_x=A_x+1; end else begin WEN_x=1; CEN_x=1; end
          l0_wr=(t>0);
        #0.5 clk=1'b1;
      end
      #0.5 clk=1'b0; l0_wr=0; CEN_x=1; A_x=0; #0.5 clk=1'b1;
      // execute
      for (t=0;t<len_nij;t=t+1) begin #0.5 clk=1'b0; l0_rd=1; execute=1; #0.5 clk=1'b1; end
      #0.5 clk=1'b0; l0_rd=0; execute=0; #0.5 clk=1'b1;
      for (i=0;i<row+col+4;i=i+1) tick;
      if (!ofifo_valid) begin $display("WS kij=%0d OFIFO not valid", kij); ws_err=ws_err+1; end
      // OFIFO -> PMEM at kij*len_nij + nij
      for (t=0;t<len_nij+1;t=t+1) begin
        #0.5 clk=1'b0;
          ofifo_rd=(t<len_nij); sfu_wb=0;
          if (t>0) begin CEN_p=0; WEN_p=0; A_p=kij*len_nij+t-1; end else begin CEN_p=1; WEN_p=1; end
        #0.5 clk=1'b1;
      end
      #0.5 clk=1'b0; ofifo_rd=0; CEN_p=1; WEN_p=1; A_p=0; #0.5 clk=1'b1;
    end
    for (i=0;i<2;i=i+1) tick;

    // WS psum check
    for (i=0;i<len_kij*len_nij;i=i+1)
      if (dut.pmem_instance.memory[i] !== ws_gpsum[i]) ws_err=ws_err+1;
    // WS accumulation + ReLU, check vs ws_gout (acc_add computed inline)
    for (i=0;i<len_onij+1;i=i+1) begin
      tick;
      if (i>0 && sfp_out !== ws_gout[i-1]) ws_err=ws_err+1;
      #0.5 clk=1'b0; reset=1; #0.5 clk=1'b1;
      #0.5 clk=1'b0; reset=0; #0.5 clk=1'b1;
      if (i<len_onij) begin
        for (j=0;j<len_kij+1;j=j+1) begin
          #0.5 clk=1'b0;
            if (j<len_kij) begin
              CEN_p=0; WEN_p=1;
              nij = (i/SOUT)*SPAD + (i%SOUT) + (j/3)*SPAD + (j%3);
              A_p = j*len_nij + nij;
            end else begin CEN_p=1; WEN_p=1; end
            if (j>0) acc=1;
          #0.5 clk=1'b1;
        end
        #0.5 clk=1'b0; acc=0; CEN_p=0; WEN_p=0; A_p=ACC_BASE+i; sfu_wb=1; relu_off=1; #0.5 clk=1'b1;
        #0.5 clk=1'b0; CEN_p=1; WEN_p=1; sfu_wb=0; relu_off=0; #0.5 clk=1'b1;
      end
    end
    // ReLU store-back to RELU_BASE (Part 1 separate-ReLU stage)
    for (i=0;i<len_onij;i=i+1) begin
      #0.5 clk=1'b0; CEN_p=0; WEN_p=1; A_p=ACC_BASE+i; #0.5 clk=1'b1;
      #0.5 clk=1'b0; CEN_p=1; acc=1; #0.5 clk=1'b1;
      #0.5 clk=1'b0; acc=0; CEN_p=0; WEN_p=0; A_p=RELU_BASE+i; sfu_wb=1; relu_off=0; #0.5 clk=1'b1;
      #0.5 clk=1'b0; CEN_p=1; WEN_p=1; sfu_wb=0; #0.5 clk=1'b1;
    end
    // read back stored ReLU results and check vs ws_gout
    for (i=0;i<len_onij;i=i+1) begin
      #0.5 clk=1'b0; CEN_p=0; WEN_p=1; A_p=RELU_BASE+i; #0.5 clk=1'b1;
      #0.5 clk=1'b0; CEN_p=1; acc=1; #0.5 clk=1'b1;
      #0.5 clk=1'b0; acc=0; relu_off=1; #0.5 clk=1'b1;
      #0.5 clk=1'b0; if (sfp_out !== ws_gout[i]) ws_err=ws_err+1; relu_off=0; #0.5 clk=1'b1;
    end
    if (ws_err==0) $display("WS PASS: Part 1 layer bit-exact (324 psum + 16 outputs), %0d cycles", cyc);
    else           $display("WS FAIL: %0d errors", ws_err);

    // ==================== PHASE 2: OUTPUT-STATIONARY (mode=1) ====================
    mode = 1; acc = 0; relu_off = 0; sfu_wb = 0; ofifo_rd = 0; l0_rd = 0; l0_wr = 0; execute = 0; load = 0;
    #0.5 clk=1'b0; reset=1; os_en=0; drain=0; CEN_x=1; w_cen=1; #0.5 clk=1'b1;
    #0.5 clk=1'b0; reset=0; #0.5 clk=1'b1;

    // preload im2col activation stream -> xmem, weight stream -> wmem (+ a zero pad word each)
    for (t=0; t < MT*OSK+1; t=t+1) begin
      #0.5 clk=1'b0;
        if (t<MT*OSK) begin CEN_x=0; WEN_x=0; A_x=t; D_xmem=Aw[t]; end
        else begin CEN_x=0; WEN_x=0; A_x=MT*OSK; D_xmem=0; end
        if (t<NT*OSK) begin w_cen=0; w_wen=0; w_addr=t; D_wmem=Ww[t]; end
        else if (t==NT*OSK) begin w_cen=0; w_wen=0; w_addr=NT*OSK; D_wmem=0; end
        else w_cen=1;
      #0.5 clk=1'b1;
    end
    #0.5 clk=1'b0; CEN_x=1; WEN_x=1; w_cen=1; w_wen=1; #0.5 clk=1'b1;

    for (pt=0; pt<MT; pt=pt+1)
    for (nt=0; nt<NT; nt=nt+1) begin
      #0.5 clk=1'b0; reset=1; os_en=0; drain=0; CEN_x=1; w_cen=1; acc=0; #0.5 clk=1'b1;
      #0.5 clk=1'b0; reset=0; #0.5 clk=1'b1;
      // stream K contraction words (Q lags addr by 1; array execute leads data by 1)
      for (t=0; t<OSK+2*row+10; t=t+1) begin
        #0.5 clk=1'b0;
          if (t<OSK) begin CEN_x=0; WEN_x=1; A_x=pt*OSK+t; w_cen=0; w_wen=1; w_addr=nt*OSK+t; end
          else       begin CEN_x=0; WEN_x=1; A_x=MT*OSK;   w_cen=0; w_wen=1; w_addr=NT*OSK; end
          os_en=1'b1; drain=0;
        #0.5 clk=1'b1;
      end
      #0.5 clk=1'b0; os_en=0; CEN_x=1; w_cen=1; #0.5 clk=1'b1;
      // drain + ReLU(sfu) + store, 2 cycles per position (positions 7..0)
      for (p=0; p<row; p=p+1) begin
        #0.5 clk=1'b0; drain=0; os_en=0; acc=1; relu_off=0; CEN_p=1; #0.5 clk=1'b1;
        #0.5 clk=1'b0; acc=0; CEN_p=0; WEN_p=0; A_p=(pt*NT+nt)*8 + (row-1-p); drain=1; #0.5 clk=1'b1;
        #0.5 clk=1'b0; CEN_p=1; WEN_p=1; drain=0; #0.5 clk=1'b1;
      end
    end
    for (t=0;t<3;t=t+1) tick;
    for (idx=0; idx<MT*NT*8; idx=idx+1)
      if (dut.pmem_instance.memory[idx] !== os_gold[idx]) os_err=os_err+1;
    if (os_err==0) $display("OS PASS: same layer bit-exact (%0d outputs), output-stationary", MT*NT*8);
    else           $display("OS FAIL: %0d errors", os_err);

    $display("");
    if (ws_err==0 && os_err==0)
      $display("ALPHA6 PASS: one reconfigurable core, WS and OS both bit-exact on features[27]");
    else
      $display("ALPHA6 FAIL: ws_err=%0d os_err=%0d", ws_err, os_err);

    for (t=0;t<5;t=t+1) tick;
    #10 $finish;
  end
endmodule
