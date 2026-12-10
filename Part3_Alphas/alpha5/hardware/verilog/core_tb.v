// Alpha 5: compressed activation memory, self-contained testbench.
//
// Fixed representative check: CIFAR-10 test image 0 of the grp-2 group-lasso TRAINED model
// (features[27], 8->8), fed through the compressed path. Only the non-zero 2-channel groups
// of each real activation vector (plus a 4-bit bitmap) are stored; act_decompressor rebuilds
// the exact vectors (and the zero padding border from (r,c)) one vector per cycle before L0.
// The array then computes 9 kij and the SFU accumulates + ReLUs, bit-exact to the uncompressed
// golden. corelet.v and every array/FIFO/SRAM module are REUSED UNMODIFIED; only core_a5.v and
// act_decompressor.v are new.
//
// All stimulus is in headerless packed files read by bare name with $readmemb:
//   mask.txt  (2 words)   data.txt (2 words)   weight.txt (9 kij x 8 cols = 72 words)
//   golden_psum.txt (9*36=324 words)   golden_out.txt (16 post-ReLU words)
// Regenerate with: software/gen_fine.py --act-npy <img>.npy --weight-npy <w>.npy --grp 2 --pack
// Runs in one pass with:  iverilog -o compiled -c filelist   then   vvp compiled
`timescale 1ns/1ps

module core_tb;

parameter bw = 4;
parameter psum_bw = 16;
parameter len_kij = 9;
parameter len_onij = 16;
parameter col = 8;
parameter row = 8;
parameter len_nij = 36;

// ---- fixed grp-2 image-0 (trained model) compressed-stream configuration ----
localparam A5_GRP        = 2;
localparam A5_SPAD       = 6;      // padded map side
localparam A5_PAD        = 1;
localparam A5_SOUT       = 4;      // output side (= SPAD - 2*PAD)
localparam A5_MASK_BASE  = 0;
localparam A5_DATA_BASE  = 64;
localparam A5_MASK_WORDS = 2;
localparam A5_DATA_WORDS = 2;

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

integer t, i, j, k, kij, error, nij, addr;

// packed stimulus / golden, read once by bare name
reg [bw*row-1:0]      mask_mem [0:A5_MASK_WORDS-1];
reg [bw*row-1:0]      data_mem [0:A5_DATA_WORDS-1];
reg [bw*row-1:0]      w_mem    [0:len_kij*col-1];
reg [psum_bw*col-1:0] psum_gold[0:len_kij*len_nij-1];
reg [psum_bw*col-1:0] out_gold [0:len_onij-1];

integer cycle = 0;
always @ (posedge clk) cycle <= cycle + 1;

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

core_a5 #(.bw(bw), .col(col), .row(row), .act_decomp(1), .grp(A5_GRP)) core_instance (
    .clk(clk), .reset(reset), .inst(inst_q), .D_xmem(D_xmem_q),
    .sfp_out(sfp_out), .ofifo_valid(ofifo_valid),
    .a5_start(a5_start), .a5_mask_base(a5_mask_base), .a5_data_base(a5_data_base),
    .a5_spad(a5_spad), .a5_pad(a5_pad),
    .a5_mask_words(a5_mask_words), .a5_data_words(a5_data_words), .a5_busy(a5_busy));

initial begin
  D_xmem = 0; CEN_xmem = 1; WEN_xmem = 1; A_xmem = 0;
  ofifo_rd = 0; l0_rd = 0; l0_wr = 0; execute = 0; load = 0; error = 0;
  a5_mask_base = A5_MASK_BASE; a5_data_base = A5_DATA_BASE;
  a5_spad = A5_SPAD; a5_pad = A5_PAD;
  a5_mask_words = A5_MASK_WORDS; a5_data_words = A5_DATA_WORDS;

  $readmemb("mask.txt",        mask_mem);
  $readmemb("data.txt",        data_mem);
  $readmemb("weight.txt",      w_mem);
  $readmemb("golden_psum.txt", psum_gold);
  $readmemb("golden_out.txt",  out_gold);

  //////// Reset ////////
  #0.5 clk = 1'b0; reset = 1; #0.5 clk = 1'b1;
  for (i=0; i<10; i=i+1) begin #0.5 clk = 1'b0; #0.5 clk = 1'b1; end
  #0.5 clk = 1'b0; reset = 0; #0.5 clk = 1'b1;
  #0.5 clk = 1'b0; #0.5 clk = 1'b1;

  //////// Compressed mask stream at mask_base, data stream at data_base ////////
  for (t=0; t<A5_MASK_WORDS; t=t+1) begin
    #0.5 clk=1'b0; D_xmem=mask_mem[t]; WEN_xmem=0; CEN_xmem=0; A_xmem=A5_MASK_BASE+t;
    #0.5 clk=1'b1;
  end
  for (t=0; t<A5_DATA_WORDS; t=t+1) begin
    #0.5 clk=1'b0; D_xmem=data_mem[t]; WEN_xmem=0; CEN_xmem=0; A_xmem=A5_DATA_BASE+t;
    #0.5 clk=1'b1;
  end
  #0.5 clk=1'b0; WEN_xmem=1; CEN_xmem=1; A_xmem=0;
  #0.5 clk=1'b1;

  for (kij=0; kij<len_kij; kij=kij+1) begin

    //////// per-kij reset ////////
    #0.5 clk=1'b0; reset=1; #0.5 clk=1'b1;
    for (i=0; i<10; i=i+1) begin #0.5 clk=1'b0; #0.5 clk=1'b1; end
    #0.5 clk=1'b0; reset=0; #0.5 clk=1'b1;
    #0.5 clk=1'b0; #0.5 clk=1'b1;

    //////// Kernel data writing to XMEM (8 columns from weight.txt) ////////
    A_xmem = 11'b10000000000;
    for (t=0; t<col; t=t+1) begin
      #0.5 clk=1'b0; D_xmem=w_mem[kij*col+t]; WEN_xmem=0; CEN_xmem=0; if(t>0) A_xmem=A_xmem+1;
      #0.5 clk=1'b1;
    end
    #0.5 clk=1'b0; WEN_xmem=1; CEN_xmem=1; A_xmem=0;
    #0.5 clk=1'b1;

    //////// Kernel data writing to L0 ////////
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

    //////// Kernel loading to PEs ////////
    for (t=0; t<col; t=t+1) begin #0.5 clk=1'b0; l0_rd=1; load=1; #0.5 clk=1'b1; end
    #0.5 clk=1'b0; load=0; l0_rd=0; #0.5 clk=1'b1;
    for (i=0; i<10; i=i+1) begin #0.5 clk=1'b0; #0.5 clk=1'b1; end

    //////// Activation into L0: the hardware decompressor drives XMEM reads + L0 writes ////////
    #0.5 clk=1'b0; a5_start=1;
    #0.5 clk=1'b1;                      // start sampled (busy -> 1)
    #0.5 clk=1'b0; a5_start=0;          // deassert during the low phase (no extra posedge)
    while (a5_busy) begin #0.5 clk=1'b1; #0.5 clk=1'b0; end   // one emit per posedge
    #0.5 clk=1'b1;                      // settle: last L0 write lands here

    //////// Execution ////////
    for (t=0; t<len_nij; t=t+1) begin #0.5 clk=1'b0; l0_rd=1; execute=1; #0.5 clk=1'b1; end
    #0.5 clk=1'b0; l0_rd=0; execute=0; #0.5 clk=1'b1;
    for (i=0; i<row+col+4; i=i+1) begin #0.5 clk=1'b0; #0.5 clk=1'b1; end

    if (!ofifo_valid) begin $display("kij=%0d: ERROR OFIFO not valid", kij); error=error+1; end

    //////// OFIFO -> PMEM ////////
    for (t=0; t<len_nij+1; t=t+1) begin
      #0.5 clk=1'b0;
        ofifo_rd = (t<len_nij); sfu_wb = 0;
        if (t>0) begin CEN_pmem=0; WEN_pmem=0; A_pmem=kij*len_nij+t-1; end
        else     begin CEN_pmem=1; WEN_pmem=1; end
      #0.5 clk=1'b1;
    end
    #0.5 clk=1'b0; ofifo_rd=0; CEN_pmem=1; WEN_pmem=1; A_pmem=0;
    #0.5 clk=1'b1;
  end // kij

  for (i=0; i<2; i=i+1) begin #0.5 clk=1'b0; #0.5 clk=1'b1; end

  //////// Psum check (decompressed vectors produced bit-exact psums) ////////
  j = 0;
  for (i=0; i<len_kij*len_nij; i=i+1) begin
    if (core_instance.pmem_instance.memory[i] !== psum_gold[i]) begin
      if (j<5) $display("psum ERROR at kij=%0d nij=%0d", i/len_nij, i%len_nij);
      j = j + 1;
    end
  end
  if (j==0) $display("psum check: all %0d psum words matched", len_kij*len_nij);
  else      begin $display("psum check: %0d ERRORS", j); error=error+j; end

  //////// Accumulation (9 scratch taps per output pixel; addresses computed inline) ////////
  for (i=0; i<len_onij+1; i=i+1) begin
    #0.5 clk=1'b0; #0.5 clk=1'b1;
    if (i>0) begin
      if (sfp_out !== out_gold[i-1]) begin
        $display("%0d-th output featuremap ERROR", i); error = error + 1;
      end
    end
    #0.5 clk=1'b0; reset=1; #0.5 clk=1'b1;
    #0.5 clk=1'b0; reset=0; #0.5 clk=1'b1;
    if (i<len_onij) begin
      for (j=0; j<len_kij+1; j=j+1) begin
        #0.5 clk=1'b0;
          if (j<len_kij) begin
            CEN_pmem=0; WEN_pmem=1;
            nij = (i/A5_SOUT)*A5_SPAD + (i%A5_SOUT) + (j/3)*A5_SPAD + (j%3);
            A_pmem = j*len_nij + nij;
          end else begin CEN_pmem=1; WEN_pmem=1; end
          if (j>0) acc = 1;
        #0.5 clk=1'b1;
      end
      #0.5 clk=1'b0; acc=0; CEN_pmem=0; WEN_pmem=0; A_pmem=ACC_BASE+i; sfu_wb=1; relu_off=1;
      #0.5 clk=1'b1;
      #0.5 clk=1'b0; CEN_pmem=1; WEN_pmem=1; sfu_wb=0; relu_off=0;
      #0.5 clk=1'b1;
    end
  end

  //////// ReLU store-back ////////
  for (i=0; i<len_onij; i=i+1) begin
    #0.5 clk=1'b0; CEN_pmem=0; WEN_pmem=1; A_pmem=ACC_BASE+i; #0.5 clk=1'b1;
    #0.5 clk=1'b0; CEN_pmem=1; acc=1; #0.5 clk=1'b1;
    #0.5 clk=1'b0; acc=0; CEN_pmem=0; WEN_pmem=0; A_pmem=RELU_BASE+i; sfu_wb=1; relu_off=0; #0.5 clk=1'b1;
    #0.5 clk=1'b0; CEN_pmem=1; WEN_pmem=1; sfu_wb=0; #0.5 clk=1'b1;
  end

  //////// Read back ReLU and check vs golden_out ////////
  j = 0;
  for (i=0; i<len_onij; i=i+1) begin
    #0.5 clk=1'b0; CEN_pmem=0; WEN_pmem=1; A_pmem=RELU_BASE+i; #0.5 clk=1'b1;
    #0.5 clk=1'b0; CEN_pmem=1; acc=1; #0.5 clk=1'b1;
    #0.5 clk=1'b0; acc=0; relu_off=1; #0.5 clk=1'b1;
    #0.5 clk=1'b0;
      if (sfp_out !== out_gold[i]) begin
        $display("stored ReLU output %0d ERROR", i); j = j + 1;
      end
      relu_off = 0;
    #0.5 clk=1'b1;
  end
  if (j==0) $display("stored ReLU outputs: all %0d matched", len_onij);
  else      begin $display("stored ReLU outputs: %0d ERRORS", j); error=error+j; end

  $display("");
  $display("############ Alpha 5: compressed activation memory (grp-2, trained image 0) ############");
  $display("  stored words: 2 mask + 2 data = 4 (vs 16 padding-free); total simulated cycles %0d", cycle);
  if (error==0)
    $display("ALPHA5 PASS: decompressed path bit-exact (324 psum + 16 outputs), 0 errors");
  else
    $display("ALPHA5 FAIL: %0d errors", error);

  for (t=0; t<10; t=t+1) begin #0.5 clk=1'b0; #0.5 clk=1'b1; end
  #10 $finish;
end

always @ (posedge clk) begin
  D_xmem_q   <= D_xmem;
  CEN_xmem_q <= CEN_xmem; WEN_xmem_q <= WEN_xmem; A_xmem_q <= A_xmem;
  CEN_pmem_q <= CEN_pmem; WEN_pmem_q <= WEN_pmem; A_pmem_q <= A_pmem;
  ofifo_rd_q <= ofifo_rd; acc_q <= acc; sfu_wb_q <= sfu_wb; relu_off_q <= relu_off;
  l0_rd_q <= l0_rd; l0_wr_q <= l0_wr; execute_q <= execute; load_q <= load;
end

endmodule
