// Alpha 6: OS-mode layer harness driving the INTEGRATED core_recfg (mode=1) — the
// same mapped core as WS, mode-switched. Preloads the (host im2col) activation stream
// into xmem and the weight stream into wmem with clocked writes (counted, like the WS
// controller loads its SRAM), streams through the in-core skew_buf feeders + OS array,
// drains south, ReLUs with the in-core sfu, writes PMEM, checks vs the NumPy golden.
// Dims read at runtime from meta.txt. Memory-loading cycles are INCLUDED in both modes.
`timescale 1ns/1ps
module os_core2_tb;
  parameter bw=4, psum_bw=16, col=8, row=8, WAW=13;

  // core_recfg driver signals
  reg mode=1, drain=0, os_en=0, reset=1, clk=0;
  reg relu_off=0, sfu_wb=0, acc=0, ofifo_rd=0, l0_rd=0, l0_wr=0, execute=0, load=0;
  reg CEN_x=1, WEN_x=1; reg [10:0] A_x=0;
  reg CEN_p=1, WEN_p=1; reg [10:0] A_p=0;
  reg [bw*row-1:0] D_xmem=0;
  reg [bw*col-1:0] D_wmem=0; reg [WAW-1:0] w_addr=0; reg w_cen=1, w_wen=1;
  wire [35:0] inst;
  wire [psum_bw*col-1:0] sfp_out; wire ofifo_valid;

  assign inst[35]=relu_off; assign inst[34]=sfu_wb; assign inst[33]=acc;
  assign inst[32]=CEN_p; assign inst[31]=WEN_p; assign inst[30:20]=A_p;
  assign inst[19]=CEN_x; assign inst[18]=WEN_x; assign inst[17:7]=A_x;
  assign inst[6]=ofifo_rd; assign inst[5]=0; assign inst[4]=0;
  assign inst[3]=l0_rd; assign inst[2]=l0_wr; assign inst[1]=execute; assign inst[0]=load;

  core_recfg #(.bw(bw), .psum_bw(psum_bw), .col(col), .row(row), .WAW(WAW)) dut (
    .clk(clk), .inst(inst), .mode(mode), .drain(drain), .os_en(os_en),
    .D_xmem(D_xmem), .D_wmem(D_wmem), .w_addr(w_addr), .w_cen(w_cen), .w_wen(w_wen),
    .ofifo_valid(ofifo_valid), .sfp_out(sfp_out), .reset(reset));

  integer P,Cout,Cin,K,Mt,Nt,Hout,Wout, pt,nt,k,d,i,t,p,idx,errors, meta,sc,xf,wf,gf,na,nw;
  reg [bw*row-1:0] Aw [0:8191];        // im2col activation words (Mt*K)
  reg [bw*col-1:0] Ww [0:8191];        // weight words (Nt*K)
  reg [psum_bw*col-1:0] golden [0:4095];
  reg [31:0] tmp;

  integer cyc=0; always @(posedge clk) cyc<=cyc+1;
  integer load_cyc=0, act_rd=0, wgt_rd=0, pmem_wr=0, pmem_rd=0;

  initial begin
    errors=0;
    meta=$fopen("meta.txt","r"); sc=$fscanf(meta,"%d %d %d %d %d %d %d %d",P,Cout,Cin,K,Mt,Nt,Hout,Wout); $fclose(meta);
    xf=$fopen("xmem.txt","r"); na=0; while ($fscanf(xf,"%b",tmp)==1) begin Aw[na]=tmp[bw*row-1:0]; na=na+1; end $fclose(xf);
    wf=$fopen("wmem.txt","r"); nw=0; while ($fscanf(wf,"%b",tmp)==1) begin Ww[nw]=tmp[bw*col-1:0]; nw=nw+1; end $fclose(wf);
    gf=$fopen("golden.txt","r"); i=0; while ($fscanf(gf,"%b",golden[i])==1) i=i+1; $fclose(gf);
    $display("OS(core) layer: P=%0d Cout=%0d Cin=%0d K=%0d Mtiles=%0d Ntiles=%0d", P,Cout,Cin,K,Mt,Nt);

    #0.5 clk=0; reset=1; #0.5 clk=1;
    for (t=0;t<3;t=t+1) begin #0.5 clk=0; #0.5 clk=1; end
    #0.5 clk=0; reset=0; #0.5 clk=1;

    // ---- preload (clocked, counted as memory-load cycles): xmem=A, wmem=W, + a zero pad word ----
    for (t=0; t < (na>nw?na:nw)+1; t=t+1) begin
      #0.5 clk=0;
        if (t<na) begin CEN_x=0; WEN_x=0; A_x=t; D_xmem=Aw[t]; end
        else if (t==na) begin CEN_x=0; WEN_x=0; A_x=na; D_xmem=0; end   // zero pad at addr na
        else CEN_x=1;
        if (t<nw) begin w_cen=0; w_wen=0; w_addr=t; D_wmem=Ww[t]; end
        else if (t==nw) begin w_cen=0; w_wen=0; w_addr=nw; D_wmem=0; end
        else w_cen=1;
        load_cyc=load_cyc+1;
      #0.5 clk=1;
    end
    #0.5 clk=0; CEN_x=1; WEN_x=1; w_cen=1; w_wen=1; #0.5 clk=1;

    for (pt=0; pt<Mt; pt=pt+1)
    for (nt=0; nt<Nt; nt=nt+1) begin
      #0.5 clk=0; reset=1; os_en=0; drain=0; CEN_x=1; w_cen=1; acc=0; #0.5 clk=1;
      #0.5 clk=0; reset=0; #0.5 clk=1;

      // ---- stream K contraction words (Q lags addr by 1; os_en from t>=1) ----
      for (t=0; t<K+2*row+10; t=t+1) begin
        #0.5 clk=0;
          if (t<K) begin CEN_x=0; WEN_x=1; A_x=pt*K+t; w_cen=0; w_wen=1; w_addr=nt*K+t; act_rd=act_rd+1; wgt_rd=wgt_rd+1; end
          else      begin CEN_x=0; WEN_x=1; A_x=na;      w_cen=0; w_wen=1; w_addr=nw; end  // read zero pad
          os_en = 1'b1; drain=0; mode=1;   // array execute leads data by 1 (skew en = os_en_q)
        #0.5 clk=1;
      end
      #0.5 clk=0; os_en=0; CEN_x=1; w_cen=1; #0.5 clk=1;

      // ---- drain + ReLU(sfu) + store: 2 cycles per position (positions 7..0) ----
      for (p=0; p<row; p=p+1) begin
        // load bottom accumulator into the SFU (acc rising -> acc_first), relu on
        #0.5 clk=0; drain=0; os_en=0; acc=1; relu_off=0; CEN_p=1;
        #0.5 clk=1;
        // write ReLU result to PMEM, and shift the next position down
        #0.5 clk=0; acc=0; CEN_p=0; WEN_p=0; A_p=(pt*Nt+nt)*8 + (row-1-p); drain=1; pmem_wr=pmem_wr+1;
        #0.5 clk=1;
        #0.5 clk=0; CEN_p=1; WEN_p=1; drain=0;
        #0.5 clk=1;
      end
    end

    // flush then compare PMEM to golden
    for (t=0;t<3;t=t+1) begin #0.5 clk=0; #0.5 clk=1; end
    for (idx=0; idx<Mt*Nt*8; idx=idx+1)
      if (dut.pmem_instance.memory[idx] !== golden[idx]) begin
        if (errors<8) $display("MISMATCH idx %0d got %032h exp %032h", idx, dut.pmem_instance.memory[idx], golden[idx]);
        errors=errors+1;
      end

    $display("");
    $display("############ OS (integrated core) measurement ############");
    $display("  array passes          : %0d (Mtiles %0d x Ntiles %0d)", Mt*Nt, Mt, Nt);
    $display("  memory-load cycles     : %0d", load_cyc);
    $display("  activation reads       : %0d", act_rd);
    $display("  weight reads           : %0d", wgt_rd);
    $display("  PSUM writes            : %0d", pmem_wr);
    $display("  PSUM reads             : %0d", pmem_rd);
    $display("  PSUM traffic (words)   : %0d", pmem_wr+pmem_rd);
    $display("  total cycles (incl load): %0d", cyc);
    if (errors==0) $display("############ OS %0d outputs bit-exact, No error ############", Mt*Nt*8);
    else           $display("############ OS FAIL: %0d mismatches ############", errors);
    #10 $finish;
  end
endmodule
