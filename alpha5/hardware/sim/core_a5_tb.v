// Alpha 5 testbench: channel-group compressed activations on the unmodified 8x8 core.
//
// Default: act_decomp=1. Before the kij loop it writes the COMPRESSED activation
// streams (mask_tile0.txt, data_tile0.txt) into XMEM; each kij the hardware
// act_decompressor drives the XMEM reads and feeds reconstructed vectors into L0
// (replacing the Part 1 "activation XMEM->L0" stage). Every other stage is the Part 1
// flow, and the psum/out goldens are checked bit-exact.
//
//   iverilog -g2012 -I <sim> -c filelist core_a5_tb.v && vvp a.out        (Alpha 5)
//   iverilog -g2012 -I <sim> -DA5_BYPASS -c filelist core_a5_tb.v && vvp  (act_decomp=0 == vanilla)
`timescale 1ns/1ps
// Config comes either from a5_cfg.vh (single runs via run_a5.sh) or from -D macros
// (per-image runs via run_images.py, which avoids any stale-include shadowing).
`ifndef A5_NVEC
  `include "a5_cfg.vh"
`endif

`ifdef A5_BYPASS
  `define A5_ACT_DECOMP 0
`else
  `define A5_ACT_DECOMP 1
`endif

module core_a5_tb;

parameter bw = 4;
parameter psum_bw = 16;
parameter len_kij = 9;
parameter len_onij = 16;
parameter col = 8;
parameter row = 8;
parameter len_nij = 36;

parameter ACC_BASE  = 11'd512;
parameter RELU_BASE = 11'd768;

reg clk = 0;
reg reset = 1;

wire [35:0] inst_q;

reg [bw*row-1:0] D_xmem_q = 0;
reg CEN_xmem = 1, WEN_xmem = 1;  reg [10:0] A_xmem = 0;
reg CEN_xmem_q = 1, WEN_xmem_q = 1;  reg [10:0] A_xmem_q = 0;
reg CEN_pmem = 1, WEN_pmem = 1;  reg [10:0] A_pmem = 0;
reg CEN_pmem_q = 1, WEN_pmem_q = 1;  reg [10:0] A_pmem_q = 0;
reg ofifo_rd_q = 0, l0_rd_q = 0, l0_wr_q = 0, execute_q = 0, load_q = 0;
reg acc_q = 0, acc = 0, sfu_wb = 0, sfu_wb_q = 0, relu_off = 0, relu_off_q = 0;

reg [bw*row-1:0] D_xmem;
reg [psum_bw*col-1:0] answer;
reg ofifo_rd, l0_rd, l0_wr, execute, load;

// Alpha 5 decompressor control
reg a5_start = 0;
reg [10:0] a5_mask_base, a5_data_base;
reg [5:0]  a5_spad;
reg [3:0]  a5_pad;
reg [4:0]  a5_mask_words;
reg [7:0]  a5_data_words;
wire a5_busy;

wire ofifo_valid;
wire [col*psum_bw-1:0] sfp_out;

reg [8*40:1] w_file_name;
integer x_file, w_file, acc_file, out_file, psum_file;
integer x_scan, w_scan, acc_scan, out_scan, psum_scan, captured;
integer t, i, j, k, kij, error;

integer cycle = 0;
always @ (posedge clk) cycle <= cycle + 1;
localparam N_STAGE = 9;
integer stage_cycles [0:N_STAGE-1];
integer stage_start;
task stage_begin; begin stage_start = cycle; end endtask
task stage_end(input integer s); begin stage_cycles[s] = stage_cycles[s] + (cycle - stage_start); end endtask

assign inst_q[35] = relu_off_q;
assign inst_q[34] = sfu_wb_q;
assign inst_q[33] = acc_q;
assign inst_q[32] = CEN_pmem_q;
assign inst_q[31] = WEN_pmem_q;
assign inst_q[30:20] = A_pmem_q;
assign inst_q[19]   = CEN_xmem_q;
assign inst_q[18]   = WEN_xmem_q;
assign inst_q[17:7] = A_xmem_q;
assign inst_q[6]   = ofifo_rd_q;
assign inst_q[5]   = 0;
assign inst_q[4]   = 0;
assign inst_q[3]   = l0_rd_q;
assign inst_q[2]   = l0_wr_q;
assign inst_q[1]   = execute_q;
assign inst_q[0]   = load_q;

core_a5 #(.bw(bw), .col(col), .row(row),
          .act_decomp(`A5_ACT_DECOMP), .grp(`A5_GRP)) core_instance (
    .clk(clk), .reset(reset), .inst(inst_q), .D_xmem(D_xmem_q),
    .sfp_out(sfp_out), .ofifo_valid(ofifo_valid),
    .a5_start(a5_start), .a5_mask_base(a5_mask_base), .a5_data_base(a5_data_base),
    .a5_spad(a5_spad), .a5_pad(a5_pad),
    .a5_mask_words(a5_mask_words), .a5_data_words(a5_data_words), .a5_busy(a5_busy));

initial begin
  D_xmem = 0; CEN_xmem = 1; WEN_xmem = 1; A_xmem = 0;
  ofifo_rd = 0; l0_rd = 0; l0_wr = 0; execute = 0; load = 0; error = 0;
  a5_mask_base = `A5_MASK_BASE; a5_data_base = `A5_DATA_BASE;
  a5_spad = `A5_SPAD; a5_pad = `A5_PAD;
  a5_mask_words = `A5_MASK_WORDS; a5_data_words = `A5_DATA_WORDS;
  for (i=0; i<N_STAGE; i=i+1) stage_cycles[i] = 0;

  $dumpfile("core_a5_tb.vcd");
  $dumpvars(0, core_a5_tb);

  //////// Reset ////////
  #0.5 clk = 1'b0; reset = 1; #0.5 clk = 1'b1;
  for (i=0; i<10; i=i+1) begin #0.5 clk = 1'b0; #0.5 clk = 1'b1; end
  #0.5 clk = 1'b0; reset = 0; #0.5 clk = 1'b1;
  #0.5 clk = 1'b0; #0.5 clk = 1'b1;

  //////// Activation data writing to XMEM ////////
  stage_begin;
`ifdef A5_BYPASS
  // uncompressed activations at A = 0..35
  x_file = $fopen("activation_tile0.txt", "r");
  x_scan = $fscanf(x_file,"%s",captured); x_scan = $fscanf(x_file,"%s",captured); x_scan = $fscanf(x_file,"%s",captured);
  A_xmem = 0;
  for (t=0; t<len_nij; t=t+1) begin
    #0.5 clk=1'b0; x_scan=$fscanf(x_file,"%32b",D_xmem); WEN_xmem=0; CEN_xmem=0; if(t>0) A_xmem=A_xmem+1;
    #0.5 clk=1'b1;
  end
  $fclose(x_file);
`else
  // compressed mask stream at mask_base, data stream at data_base
  x_file = $fopen("mask_tile0.txt", "r");
  x_scan = $fscanf(x_file,"%s",captured); x_scan = $fscanf(x_file,"%s",captured); x_scan = $fscanf(x_file,"%s",captured);
  for (t=0; t<`A5_MASK_WORDS; t=t+1) begin
    #0.5 clk=1'b0; x_scan=$fscanf(x_file,"%32b",D_xmem); WEN_xmem=0; CEN_xmem=0; A_xmem=`A5_MASK_BASE+t;
    #0.5 clk=1'b1;
  end
  $fclose(x_file);
  x_file = $fopen("data_tile0.txt", "r");
  x_scan = $fscanf(x_file,"%s",captured); x_scan = $fscanf(x_file,"%s",captured); x_scan = $fscanf(x_file,"%s",captured);
  for (t=0; t<`A5_DATA_WORDS; t=t+1) begin
    #0.5 clk=1'b0; x_scan=$fscanf(x_file,"%32b",D_xmem); WEN_xmem=0; CEN_xmem=0; A_xmem=`A5_DATA_BASE+t;
    #0.5 clk=1'b1;
  end
  $fclose(x_file);
`endif
  #0.5 clk=1'b0; WEN_xmem=1; CEN_xmem=1; A_xmem=0;
  #0.5 clk=1'b1;
  stage_end(0);

  for (kij=0; kij<9; kij=kij+1) begin

    case(kij)
     0: w_file_name = "weight_itile0_otile0_kij0.txt";
     1: w_file_name = "weight_itile0_otile0_kij1.txt";
     2: w_file_name = "weight_itile0_otile0_kij2.txt";
     3: w_file_name = "weight_itile0_otile0_kij3.txt";
     4: w_file_name = "weight_itile0_otile0_kij4.txt";
     5: w_file_name = "weight_itile0_otile0_kij5.txt";
     6: w_file_name = "weight_itile0_otile0_kij6.txt";
     7: w_file_name = "weight_itile0_otile0_kij7.txt";
     8: w_file_name = "weight_itile0_otile0_kij8.txt";
    endcase

    w_file = $fopen(w_file_name, "r");
    w_scan = $fscanf(w_file,"%s",captured); w_scan = $fscanf(w_file,"%s",captured); w_scan = $fscanf(w_file,"%s",captured);

    //////// per-kij reset ////////
    stage_begin;
    #0.5 clk=1'b0; reset=1; #0.5 clk=1'b1;
    for (i=0; i<10; i=i+1) begin #0.5 clk=1'b0; #0.5 clk=1'b1; end
    #0.5 clk=1'b0; reset=0; #0.5 clk=1'b1;
    #0.5 clk=1'b0; #0.5 clk=1'b1;
    stage_end(8);

    //////// Kernel data writing to XMEM ////////
    stage_begin;
    A_xmem = 11'b10000000000;
    for (t=0; t<col; t=t+1) begin
      #0.5 clk=1'b0; w_scan=$fscanf(w_file,"%32b",D_xmem); WEN_xmem=0; CEN_xmem=0; if(t>0) A_xmem=A_xmem+1;
      #0.5 clk=1'b1;
    end
    #0.5 clk=1'b0; WEN_xmem=1; CEN_xmem=1; A_xmem=0;
    #0.5 clk=1'b1;
    stage_end(0);
    $fclose(w_file);

    //////// Kernel data writing to L0 ////////
    stage_begin;
    A_xmem = 11'b10000000000;
    for (t=0; t<col+1; t=t+1) begin
      #0.5 clk=1'b0;
        if (t<col) begin WEN_xmem=1; CEN_xmem=0; if(t>0) A_xmem=A_xmem+1; end
        else       begin WEN_xmem=1; CEN_xmem=1; end
        l0_wr = (t>0);
      #0.5 clk=1'b1;
    end
    #0.5 clk=1'b0; l0_wr=0; CEN_xmem=1; A_xmem=0;
    #0.5 clk=1'b1;
    stage_end(1);

    //////// Kernel loading to PEs ////////
    stage_begin;
    for (t=0; t<col; t=t+1) begin #0.5 clk=1'b0; l0_rd=1; load=1; #0.5 clk=1'b1; end
    #0.5 clk=1'b0; load=0; l0_rd=0; #0.5 clk=1'b1;
    for (i=0; i<10; i=i+1) begin #0.5 clk=1'b0; #0.5 clk=1'b1; end
    stage_end(2);

    //////// Activation data into L0 ////////
    stage_begin;
`ifdef A5_BYPASS
    A_xmem = 0;
    for (t=0; t<len_nij+1; t=t+1) begin
      #0.5 clk=1'b0;
        if (t<len_nij) begin WEN_xmem=1; CEN_xmem=0; if(t>0) A_xmem=A_xmem+1; end
        else           begin WEN_xmem=1; CEN_xmem=1; end
        l0_wr = (t>0);
      #0.5 clk=1'b1;
    end
    #0.5 clk=1'b0; l0_wr=0; CEN_xmem=1; A_xmem=0;
    #0.5 clk=1'b1;
`else
    // the hardware decompressor drives XMEM reads and L0 writes, one vector per cycle
    #0.5 clk=1'b0; a5_start=1;
    #0.5 clk=1'b1;                      // start sampled (busy -> 1)
    #0.5 clk=1'b0; a5_start=0;          // deassert during the low phase (no extra posedge)
    while (a5_busy) begin #0.5 clk=1'b1; #0.5 clk=1'b0; end   // one emit per posedge
    #0.5 clk=1'b1;                      // settle: last L0 write lands here
`endif
    stage_end(3);

    //////// Execution ////////
    stage_begin;
    for (t=0; t<len_nij; t=t+1) begin #0.5 clk=1'b0; l0_rd=1; execute=1; #0.5 clk=1'b1; end
    #0.5 clk=1'b0; l0_rd=0; execute=0; #0.5 clk=1'b1;
    for (i=0; i<row+col+4; i=i+1) begin #0.5 clk=1'b0; #0.5 clk=1'b1; end
    stage_end(4);

    if (!ofifo_valid) begin $display("kij=%0d: ERROR OFIFO not valid", kij); error=error+1; end

    //////// OFIFO -> PMEM ////////
    stage_begin;
    for (t=0; t<len_nij+1; t=t+1) begin
      #0.5 clk=1'b0;
        ofifo_rd = (t<len_nij); sfu_wb = 0;
        if (t>0) begin CEN_pmem=0; WEN_pmem=0; A_pmem=kij*len_nij+t-1; end
        else     begin CEN_pmem=1; WEN_pmem=1; end
      #0.5 clk=1'b1;
    end
    #0.5 clk=1'b0; ofifo_rd=0; CEN_pmem=1; WEN_pmem=1; A_pmem=0;
    #0.5 clk=1'b1;
    stage_end(5);

  end // kij

  for (i=0; i<2; i=i+1) begin #0.5 clk=1'b0; #0.5 clk=1'b1; end

  //////// Psum check ////////
  psum_file = $fopen("psum.txt", "r");
  psum_scan = $fscanf(psum_file,"%s",answer); psum_scan = $fscanf(psum_file,"%s",answer); psum_scan = $fscanf(psum_file,"%s",answer);
  j = 0;
  for (i=0; i<len_kij*len_nij; i=i+1) begin
    psum_scan = $fscanf(psum_file,"%128b",answer);
    if (core_instance.pmem_instance.memory[i] !== answer) begin
      if (j<5) begin
        $display("psum ERROR at kij=%0d nij=%0d", i/len_nij, i%len_nij);
        $display("pmem  : %128b", core_instance.pmem_instance.memory[i]);
        $display("answer: %128b", answer);
      end
      j = j + 1;
    end
  end
  $fclose(psum_file);
  if (j==0) $display("############ psum check: all %0d psum words matched #############", len_kij*len_nij);
  else      begin $display("############ psum check: %0d ERRORS #############", j); error=error+j; end

  //////// Accumulation ////////
  out_file = $fopen("out.txt", "r");
  acc_file = $fopen("acc_add.txt", "r");
  out_scan = $fscanf(out_file,"%s",answer); out_scan = $fscanf(out_file,"%s",answer); out_scan = $fscanf(out_file,"%s",answer);
  $display("############ Verification Start during accumulation #############");
  stage_begin;
  for (i=0; i<len_onij+1; i=i+1) begin
    #0.5 clk=1'b0; #0.5 clk=1'b1;
    if (i>0) begin
      out_scan = $fscanf(out_file,"%128b",answer);
      if (sfp_out == answer) $display("%2d-th output featuremap Data matched! :D", i);
      else begin
        $display("%2d-th output featuremap Data ERROR!!", i);
        $display("sfpout: %128b", sfp_out);
        $display("answer: %128b", answer);
        error = error + 1;
      end
    end
    #0.5 clk=1'b0; reset=1; #0.5 clk=1'b1;
    #0.5 clk=1'b0; reset=0; #0.5 clk=1'b1;
    if (i<len_onij) begin
      for (j=0; j<len_kij+1; j=j+1) begin
        #0.5 clk=1'b0;
          if (j<len_kij) begin CEN_pmem=0; WEN_pmem=1; acc_scan=$fscanf(acc_file,"%11b",A_pmem); end
                         else begin CEN_pmem=1; WEN_pmem=1; end
          if (j>0) acc = 1;
        #0.5 clk=1'b1;
      end
      #0.5 clk=1'b0; acc=0; CEN_pmem=0; WEN_pmem=0; A_pmem=ACC_BASE+i; sfu_wb=1; relu_off=1;
      #0.5 clk=1'b1;
      #0.5 clk=1'b0; CEN_pmem=1; WEN_pmem=1; sfu_wb=0; relu_off=0;
      #0.5 clk=1'b1;
    end
  end
  stage_end(6);
  $fclose(acc_file); $fclose(out_file);

  //////// ReLU store-back ////////
  stage_begin;
  for (i=0; i<len_onij; i=i+1) begin
    #0.5 clk=1'b0; CEN_pmem=0; WEN_pmem=1; A_pmem=ACC_BASE+i; #0.5 clk=1'b1;
    #0.5 clk=1'b0; CEN_pmem=1; acc=1; #0.5 clk=1'b1;
    #0.5 clk=1'b0; acc=0; CEN_pmem=0; WEN_pmem=0; A_pmem=RELU_BASE+i; sfu_wb=1; relu_off=0; #0.5 clk=1'b1;
    #0.5 clk=1'b0; CEN_pmem=1; WEN_pmem=1; sfu_wb=0; #0.5 clk=1'b1;
  end
  stage_end(7);

  //////// Read back ReLU and check ////////
  out_file = $fopen("out.txt", "r");
  out_scan = $fscanf(out_file,"%s",answer); out_scan = $fscanf(out_file,"%s",answer); out_scan = $fscanf(out_file,"%s",answer);
  j = 0;
  for (i=0; i<len_onij; i=i+1) begin
    #0.5 clk=1'b0; CEN_pmem=0; WEN_pmem=1; A_pmem=RELU_BASE+i; #0.5 clk=1'b1;
    #0.5 clk=1'b0; CEN_pmem=1; acc=1; #0.5 clk=1'b1;
    #0.5 clk=1'b0; acc=0; relu_off=1; #0.5 clk=1'b1;
    #0.5 clk=1'b0;
    out_scan = $fscanf(out_file,"%128b",answer);
    if (sfp_out !== answer) begin
      $display("stored ReLU output %0d ERROR: pmem %128b", i, sfp_out);
      $display("                         answer %128b", answer);
      j = j + 1;
    end
    relu_off = 0;
    #0.5 clk=1'b1;
  end
  $fclose(out_file);
  if (j==0) $display("############ stored ReLU outputs in PMEM: all %0d matched #############", len_onij);
  else      begin $display("############ stored ReLU outputs in PMEM: %0d ERRORS #############", j); error=error+j; end

  $display("");
  $display("############ Cycle count (all 9 kij) ############");
  $display("  L1 (XMEM) writes, act + weight     : %6d", stage_cycles[0]);
  $display("  kernel XMEM -> L0                  : %6d", stage_cycles[1]);
  $display("  kernel loading to PEs (+intermiss.) : %6d", stage_cycles[2]);
  $display("  activation feed (decomp XMEM->L0)  : %6d", stage_cycles[3]);
  $display("  execution (+array drain)           : %6d", stage_cycles[4]);
  $display("  OFIFO -> PMEM                      : %6d", stage_cycles[5]);
  $display("  per-kij reset                      : %6d", stage_cycles[8]);
  $display("  SFU accumulation + store back      : %6d", stage_cycles[6]);
  $display("  SFU ReLU + store back              : %6d", stage_cycles[7]);
  $display("  total simulated cycles             : %6d", cycle);
  $display("  RESULT act_decomp=%0d grp=%0d errors=%0d", `A5_ACT_DECOMP, `A5_GRP, error);
  $display("");

  if (error==0) begin
    $display("############ No error detected ##############");
    $display("########### Alpha 5 run complete ############");
  end else
    $display("############ %0d errors detected ##############", error);

  for (t=0; t<10; t=t+1) begin #0.5 clk=1'b0; #0.5 clk=1'b1; end
  #10 $finish;
end

always @ (posedge clk) begin
   D_xmem_q   <= D_xmem;
   CEN_xmem_q <= CEN_xmem;  WEN_xmem_q <= WEN_xmem;  A_xmem_q <= A_xmem;
   CEN_pmem_q <= CEN_pmem;  WEN_pmem_q <= WEN_pmem;  A_pmem_q <= A_pmem;
   ofifo_rd_q <= ofifo_rd;  acc_q <= acc;  sfu_wb_q <= sfu_wb;  relu_off_q <= relu_off;
   l0_rd_q <= l0_rd;  l0_wr_q <= l0_wr;  execute_q <= execute;  load_q <= load;
end

endmodule
