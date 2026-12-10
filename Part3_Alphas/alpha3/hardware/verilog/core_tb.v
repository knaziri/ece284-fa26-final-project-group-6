// Alpha 3 testbench: the Alpha 2 testbench (hardware/tb/core_alpha2_tb.v in the development tree),
// unchanged except for two defaults: PIPE=1 (Alpha 1 pipelining) and FUSED_RELU=1, the headline
// Alpha 1 + Alpha 2 configuration. The RTL in ../verilog is the unmodified Alpha 1 + 2 design.
// The text files in ../sim come from the Alpha 3 model (group lasso, lambda = 1e-2), test image 0.
//
// Run from sim/ (no flags needed):
//   iverilog -o compiled -c filelist
//   vvp compiled
//
// Optional compile-time flags: -DPIPE=0, -DFUSED_RELU=0, -DVCD (dump alpha2_tb.vcd).
//
// Hardware flow:
//   1. kij=0: stream activations from XMEM into corelet with inst[4] (skip_en=1).
//      corelet.zero_skip_unit detects all-zero activation vectors in hardware,
//      gates l0_wr_eff=0 so they never enter L0/array, and records nz_bitmap_q
//      and nz_count_q.
//   2. kij=1..8: controller uses the hardware-captured nz_bitmap to read ONLY
//      non-zero activation vectors from XMEM into L0.
//   3. For every kij=0..8: array executes ONLY nz_count cycles (16 vs. 36) and
//      OFIFO writes ONLY nz_count partial sums to PMEM (144 vs. 324 total).
//   4. SFU accumulation skips every kernel tap whose nij is marked 0 in
//      nz_bitmap (100 PMEM reads vs. 144).
//   5. Inside every PE, zero_gate=1 isolates multiplier inputs, clock-enables
//      the product register, and bypasses the adder whenever a==0 or w==0.
`timescale 1ns/1ps

`ifndef PIPE
  `define PIPE 1
`endif
`ifndef ZERO_GATE
  `define ZERO_GATE 1
`endif
`ifndef ZERO_SKIP
  `define ZERO_SKIP 1
`endif
`ifndef FUSED_RELU
  `define FUSED_RELU 1
`endif

module core_alpha2_tb;

parameter bw       = 4;
parameter psum_bw  = 16;
parameter len_kij  = 9;
parameter len_onij = 16;
parameter col      = 8;
parameter row      = 8;
parameter len_nij  = 36;

parameter ACC_BASE  = 11'd512;
parameter RELU_BASE = 11'd768;

reg clk   = 0;
reg reset = 1;

wire [35:0] inst_q;

reg [bw*row-1:0] D_xmem   = 0, D_xmem_q   = 0;
reg CEN_xmem = 1, WEN_xmem = 1, CEN_xmem_q = 1, WEN_xmem_q = 1;
reg [10:0] A_xmem = 0, A_xmem_q = 0;
reg CEN_pmem = 1, WEN_pmem = 1, CEN_pmem_q = 1, WEN_pmem_q = 1;
reg [10:0] A_pmem = 0, A_pmem_q = 0;

reg ofifo_rd = 0, ofifo_rd_q = 0;
reg ififo_wr = 0, ififo_wr_q = 0;
reg skip_en  = 0, skip_en_q  = 0; // inst[4]
reg l0_rd    = 0, l0_rd_q    = 0;
reg l0_wr    = 0, l0_wr_q    = 0;
reg execute  = 0, execute_q  = 0;
reg load     = 0, load_q     = 0;
reg acc      = 0, acc_q      = 0;
reg sfu_wb   = 0, sfu_wb_q   = 0;
reg relu_off = 0, relu_off_q = 0;

reg [psum_bw*col-1:0] answer;
reg [8*30:1] w_file_name;
wire ofifo_valid;
wire [col*psum_bw-1:0] sfp_out;

integer x_file, x_scan_file;
integer w_file, w_scan_file;
integer acc_file, acc_scan_file;
integer out_file, out_scan_file;
integer psum_file, psum_scan_file;
integer captured_data;
integer t, i, j, k, kij, idx;
integer error;

// Hardware-discovered sparsity metadata (captured from corelet.zero_skip_unit on kij=0)
reg [63:0] nz_bitmap;
integer    nz_count;
integer    nz_nij_list [0:len_nij-1];

// Cycle & access counters (matching core_tb.v categories)
integer cycle = 0;
always @ (posedge clk) cycle <= cycle + 1;

localparam N_STAGE = 9;
integer stage_cycles [0:N_STAGE-1];
integer stage_start;
task stage_begin; begin stage_start = cycle; end endtask
task stage_end(input integer s); begin stage_cycles[s] = stage_cycles[s] + (cycle - stage_start); end endtask

integer cnt_xmem_act_rd  = 0;
integer cnt_pmem_wr      = 0;
integer cnt_sfu_pmem_rd  = 0;
integer cnt_sfu_skipped  = 0;
integer cnt_pe_exec_ops  = 0;
integer cnt_pe_nz_ops    = 0;

// SFU accumulation address buffer for one output pixel
reg [10:0] tap_addr [0:len_kij-1];
integer    nz_taps;
reg [10:0] tap_raw;
integer    tap_nij;

assign inst_q[35]    = relu_off_q;
assign inst_q[34]    = sfu_wb_q;
assign inst_q[33]    = acc_q;
assign inst_q[32]    = CEN_pmem_q;
assign inst_q[31]    = WEN_pmem_q;
assign inst_q[30:20] = A_pmem_q;
assign inst_q[19]    = CEN_xmem_q;
assign inst_q[18]    = WEN_xmem_q;
assign inst_q[17:7]  = A_xmem_q;
assign inst_q[6]     = ofifo_rd_q;
assign inst_q[5]     = ififo_wr_q;
assign inst_q[4]     = skip_en_q;
assign inst_q[3]     = l0_rd_q;
assign inst_q[2]     = l0_wr_q;
assign inst_q[1]     = execute_q;
assign inst_q[0]     = load_q;

core #(
    .bw(bw), .psum_bw(psum_bw), .col(col), .row(row),
    .pipe_l0(`PIPE), .pipe_mac(`PIPE), .pipe_ofifo(`PIPE),
    .zero_gate(`ZERO_GATE), .zero_skip(`ZERO_SKIP)
) core_instance (
    .clk(clk),
    .inst(inst_q),
    .ofifo_valid(ofifo_valid),
    .D_xmem(D_xmem_q),
    .sfp_out(sfp_out),
    .reset(reset)
);

// Count real PE-level non-zero vs total execute operations inside the 8x8 array
genvar gr, gc;
generate
for (gr = 1; gr <= row; gr = gr + 1) begin : mon_r
  for (gc = 1; gc <= col; gc = gc + 1) begin : mon_c
    always @ (posedge clk) begin
      if (!reset) begin
        if (core_instance.corelet_instance.mac_array_instance.row_num[gr].mac_row_instance.col_num[gc].mac_tile_instance.inst_q[1]) begin
          cnt_pe_exec_ops = cnt_pe_exec_ops + 1;
          if ((|core_instance.corelet_instance.mac_array_instance.row_num[gr].mac_row_instance.col_num[gc].mac_tile_instance.a_q) &&
              (|core_instance.corelet_instance.mac_array_instance.row_num[gr].mac_row_instance.col_num[gc].mac_tile_instance.b_q))
            cnt_pe_nz_ops = cnt_pe_nz_ops + 1;
        end
      end
    end
  end
end
endgenerate

initial begin
  error     = 0;
  nz_bitmap = 64'd0;
  nz_count  = 0;
  for (i = 0; i < N_STAGE; i = i + 1) stage_cycles[i] = 0;

`ifdef VCD
  $dumpfile("alpha2_tb.vcd");
  $dumpvars(0, core_alpha2_tb);
`endif

  x_file = $fopen("activation_tile0.txt", "r");
  x_scan_file = $fscanf(x_file, "%s", captured_data);
  x_scan_file = $fscanf(x_file, "%s", captured_data);
  x_scan_file = $fscanf(x_file, "%s", captured_data);

  //////// Initial Reset ////////
  #0.5 clk = 1'b0; reset = 1;
  #0.5 clk = 1'b1;
  for (i = 0; i < 10; i = i + 1) begin
    #0.5 clk = 1'b0;
    #0.5 clk = 1'b1;
  end
  #0.5 clk = 1'b0; reset = 0;
  #0.5 clk = 1'b1;
  #0.5 clk = 1'b0;
  #0.5 clk = 1'b1;

  /////// Stage 1a: Activation DRAM -> XMEM (identical to core_tb.v) ///////
  stage_begin;
  for (t = 0; t < len_nij; t = t + 1) begin
    #0.5 clk = 1'b0;
      x_scan_file = $fscanf(x_file, "%32b", D_xmem);
      WEN_xmem = 0; CEN_xmem = 0;
      if (t > 0) A_xmem = A_xmem + 1;
    #0.5 clk = 1'b1;
  end
  #0.5 clk = 1'b0; WEN_xmem = 1; CEN_xmem = 1; A_xmem = 0;
  #0.5 clk = 1'b1;
  stage_end(0);
  $fclose(x_file);

  /////// Main kij loop (0..8) ///////
  for (kij = 0; kij < len_kij; kij = kij + 1) begin
    case (kij)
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
    w_scan_file = $fscanf(w_file, "%s", captured_data);
    w_scan_file = $fscanf(w_file, "%s", captured_data);
    w_scan_file = $fscanf(w_file, "%s", captured_data);

    // Per-kij reset (same as core_tb.v)
    stage_begin;
    #0.5 clk = 1'b0; reset = 1;
    #0.5 clk = 1'b1;
    for (i = 0; i < 10; i = i + 1) begin
      #0.5 clk = 1'b0;
      #0.5 clk = 1'b1;
    end
    #0.5 clk = 1'b0; reset = 0;
    #0.5 clk = 1'b1;
    #0.5 clk = 1'b0;
    #0.5 clk = 1'b1;
    stage_end(8);

    /////// Stage 1b: Kernel DRAM -> XMEM ///////
    stage_begin;
    A_xmem = 11'b10000000000;
    for (t = 0; t < col; t = t + 1) begin
      #0.5 clk = 1'b0;
        w_scan_file = $fscanf(w_file, "%32b", D_xmem);
        WEN_xmem = 0; CEN_xmem = 0;
        if (t > 0) A_xmem = A_xmem + 1;
      #0.5 clk = 1'b1;
    end
    #0.5 clk = 1'b0; WEN_xmem = 1; CEN_xmem = 1; A_xmem = 0;
    #0.5 clk = 1'b1;
    stage_end(0);
    $fclose(w_file);

    /////// Stage 2a: Kernel XMEM -> L0 (skip_en = 0, weights never skipped) ///////
    stage_begin;
    A_xmem = 11'b10000000000;
    for (t = 0; t < col + 1; t = t + 1) begin
      #0.5 clk = 1'b0;
        if (t < col) begin WEN_xmem = 1; CEN_xmem = 0; if (t > 0) A_xmem = A_xmem + 1; end
        else         begin WEN_xmem = 1; CEN_xmem = 1; end
        l0_wr   = (t > 0);
        skip_en = 0;
      #0.5 clk = 1'b1;
    end
    #0.5 clk = 1'b0; l0_wr = 0; CEN_xmem = 1; A_xmem = 0;
    #0.5 clk = 1'b1;
    stage_end(1);

    /////// Stage 2b: Kernel L0 -> PEs ///////
    stage_begin;
    for (t = 0; t < col; t = t + 1) begin
      #0.5 clk = 1'b0; l0_rd = 1; load = 1;
      #0.5 clk = 1'b1;
    end
    #0.5 clk = 1'b0; load = 0; l0_rd = 0;
    #0.5 clk = 1'b1;
    for (i = 0; i < 10; i = i + 1) begin
      #0.5 clk = 1'b0;
      #0.5 clk = 1'b1;
    end
    stage_end(2);

    /////// Stage 3: Activation XMEM -> L0 (with hardware zero-vector skipping) ///////
    stage_begin;
    if (kij == 0) begin
      // First kernel position: stream all len_nij activations through corelet's
      // hardware zero_skip_unit (skip_en=1), which filters out all-zero vectors
      // and records nz_bitmap_q / nz_count_q in hardware.
      A_xmem = 0;
      for (t = 0; t < len_nij + 1; t = t + 1) begin
        #0.5 clk = 1'b0;
          if (t < len_nij) begin
            WEN_xmem = 1; CEN_xmem = 0;
            if (t > 0) A_xmem = A_xmem + 1;
            cnt_xmem_act_rd = cnt_xmem_act_rd + 1;
          end
          else begin
            WEN_xmem = 1; CEN_xmem = 1;
          end
          l0_wr   = (t > 0);
          skip_en = (t > 0);
        #0.5 clk = 1'b1;
      end
      #0.5 clk = 1'b0; l0_wr = 0; skip_en = 0; CEN_xmem = 1; A_xmem = 0;
      #0.5 clk = 1'b1;

      // One extra posedge so the registered inst_q finishes the last word in zero_skip_unit
      #0.5 clk = 1'b0;
      #0.5 clk = 1'b1;

      // Capture hardware-computed non-zero bitmap & compact index list for kij=1..8 and SFU
      nz_bitmap = core_instance.corelet_instance.zero_skip_unit.nz_bitmap_q;
      nz_count  = core_instance.corelet_instance.zero_skip_unit.nz_count_q;
      idx = 0;
      for (i = 0; i < len_nij; i = i + 1) begin
        if (nz_bitmap[i]) begin
          nz_nij_list[idx] = i;
          idx = idx + 1;
        end
      end
      if (idx != nz_count) begin
        $display("ERROR: hardware nz_count (%0d) != popcount(nz_bitmap) (%0d)", nz_count, idx);
        error = error + 1;
      end
      $display("############ Hardware Zero-Vector Detector (kij=0): %0d/%0d non-zero, %0d skipped (%.1f%%) ############",
               nz_count, len_nij, len_nij - nz_count, 100.0 * (len_nij - nz_count) / len_nij);
    end
    else begin
      // Subsequent kernel positions (kij=1..8): read ONLY the non-zero activations from XMEM!
      for (t = 0; t < nz_count + 1; t = t + 1) begin
        #0.5 clk = 1'b0;
          if (t < nz_count) begin
            WEN_xmem = 1; CEN_xmem = 0;
            A_xmem   = nz_nij_list[t];
            cnt_xmem_act_rd = cnt_xmem_act_rd + 1;
          end
          else begin
            WEN_xmem = 1; CEN_xmem = 1;
          end
          l0_wr   = (t > 0);
          skip_en = 0;
        #0.5 clk = 1'b1;
      end
      #0.5 clk = 1'b0; l0_wr = 0; CEN_xmem = 1; A_xmem = 0;
      #0.5 clk = 1'b1;
    end
    stage_end(3);

    /////// Stage 4: Execution (ONLY nz_count active cycles instead of len_nij!) ///////
    stage_begin;
    for (t = 0; t < nz_count; t = t + 1) begin
      #0.5 clk = 1'b0; l0_rd = 1; execute = 1;
      #0.5 clk = 1'b1;
    end
    #0.5 clk = 1'b0; l0_rd = 0; execute = 0;
    #0.5 clk = 1'b1;

    // Drain array into OFIFO (same drain margin as core_tb.v; covers both PIPE=0 and PIPE=1)
    for (i = 0; i < row + col + 4; i = i + 1) begin
      #0.5 clk = 1'b0;
      #0.5 clk = 1'b1;
    end
    stage_end(4);

    if (nz_count > 0 && !ofifo_valid) begin
      $display("kij=%0d: ERROR, OFIFO is not valid after sparse execution", kij);
      error = error + 1;
    end

    /////// Stage 5: OFIFO -> PMEM (ONLY nz_count writes, placed at kij*len_nij + orig_nij!) ///////
    stage_begin;
    for (t = 0; t < nz_count + 1; t = t + 1) begin
      #0.5 clk = 1'b0;
        ofifo_rd = (t < nz_count);
        sfu_wb   = 0;
        if (t > 0) begin
          CEN_pmem = 0; WEN_pmem = 0;
          A_pmem   = kij * len_nij + nz_nij_list[t - 1];
          cnt_pmem_wr = cnt_pmem_wr + 1;
        end
        else begin
          CEN_pmem = 1; WEN_pmem = 1;
        end
      #0.5 clk = 1'b1;
    end
    #0.5 clk = 1'b0; ofifo_rd = 0; CEN_pmem = 1; WEN_pmem = 1; A_pmem = 0;
    #0.5 clk = 1'b1;
    stage_end(5);
  end

  // Flush last registered PMEM write
  for (i = 0; i < 2; i = i + 1) begin
    #0.5 clk = 1'b0;
    #0.5 clk = 1'b1;
  end

  ////////// Psum Verification against psum.txt //////////
  // Verify every computed (non-zero) entry in PMEM matches psum.txt, AND verify
  // every skipped (all-zero activation) entry in psum.txt is indeed 0.
  psum_file = $fopen("psum.txt", "r");
  psum_scan_file = $fscanf(psum_file, "%s", answer);
  psum_scan_file = $fscanf(psum_file, "%s", answer);
  psum_scan_file = $fscanf(psum_file, "%s", answer);
  j = 0;
  for (i = 0; i < len_kij * len_nij; i = i + 1) begin
    psum_scan_file = $fscanf(psum_file, "%128b", answer);
    if (nz_bitmap[i % len_nij]) begin
      if (core_instance.pmem_instance.memory[i] !== answer) begin
        if (j < 5) begin
          $display("psum ERROR at kij=%0d nij=%0d", i / len_nij, i % len_nij);
          $display("pmem  : %128b", core_instance.pmem_instance.memory[i]);
          $display("answer: %128b", answer);
        end
        j = j + 1;
      end
    end
    else begin
      if (answer !== {col*psum_bw{1'b0}}) begin
        $display("ERROR: skipped nij=%0d at kij=%0d has non-zero golden psum!", i % len_nij, i / len_nij);
        j = j + 1;
      end
    end
  end
  $fclose(psum_file);
  if (j == 0)
    $display("############ psum check: %0d/%0d computed matched, %0d/%0d skipped verified zero #############",
             len_kij * nz_count, len_kij * nz_count,
             len_kij * (len_nij - nz_count), len_kij * (len_nij - nz_count));
  else begin
    $display("############ psum check: %0d ERRORS #############", j);
    error = error + j;
  end

  ////////// Stage 6: Sparsity-Aware SFU Accumulation (skip zero-vector taps!) //////////
  out_file = $fopen("out.txt", "r");
  acc_file = $fopen("acc_add.txt", "r");
  out_scan_file = $fscanf(out_file, "%s", answer);
  out_scan_file = $fscanf(out_file, "%s", answer);
  out_scan_file = $fscanf(out_file, "%s", answer);

  $display("############ Verification Start during sparse SFU accumulation #############");

  stage_begin;
  for (i = 0; i < len_onij + 1; i = i + 1) begin
    #0.5 clk = 1'b0;
    #0.5 clk = 1'b1;

    if (i > 0) begin
      out_scan_file = $fscanf(out_file, "%128b", answer);
      if (sfp_out == answer)
        $display("%2d-th output featuremap Data matched! :D", i);
      else begin
        $display("%2d-th output featuremap Data ERROR!!", i);
        $display("sfpout: %128b", sfp_out);
        $display("answer: %128b", answer);
        error = error + 1;
      end
    end

    #0.5 clk = 1'b0; reset = 1;
    #0.5 clk = 1'b1;
    #0.5 clk = 1'b0; reset = 0;
    #0.5 clk = 1'b1;

    if (i < len_onij) begin
      // Filter the 9 kernel taps using nz_bitmap: skip any tap whose input nij is all-zero!
      nz_taps = 0;
      for (k = 0; k < len_kij; k = k + 1) begin
        acc_scan_file = $fscanf(acc_file, "%11b", tap_raw);
        tap_nij = tap_raw % len_nij;
        if (nz_bitmap[tap_nij]) begin
          tap_addr[nz_taps] = tap_raw;
          nz_taps = nz_taps + 1;
        end
        else begin
          cnt_sfu_skipped = cnt_sfu_skipped + 1;
        end
      end

      if (nz_taps > 0) begin
        for (j = 0; j < nz_taps + 1; j = j + 1) begin
          #0.5 clk = 1'b0;
            if (j < nz_taps) begin
              CEN_pmem = 0; WEN_pmem = 1;
              A_pmem   = tap_addr[j];
              cnt_sfu_pmem_rd = cnt_sfu_pmem_rd + 1;
            end
            else begin
              CEN_pmem = 1; WEN_pmem = 1;
            end
            if (j > 0) acc = 1;
          #0.5 clk = 1'b1;
        end
      end

      // Store back to PMEM: raw sum (FUSED_RELU=0) or fused ReLU directly (FUSED_RELU=1)
      #0.5 clk = 1'b0;
        acc      = 0;
        CEN_pmem = 0; WEN_pmem = 0;
        sfu_wb   = 1;
        if (`FUSED_RELU) begin
          A_pmem   = RELU_BASE + i;
          relu_off = 0;
        end
        else begin
          A_pmem   = ACC_BASE + i;
          relu_off = 1;
        end
      #0.5 clk = 1'b1;

      #0.5 clk = 1'b0; CEN_pmem = 1; WEN_pmem = 1; sfu_wb = 0; relu_off = 0;
      #0.5 clk = 1'b1;
    end
  end
  stage_end(6);

  $fclose(acc_file);
  $fclose(out_file);

  ////////// Stage 7: Separate ReLU Store-back (when FUSED_RELU == 0) //////////
  if (!`FUSED_RELU) begin
    stage_begin;
    for (i = 0; i < len_onij; i = i + 1) begin
      #0.5 clk = 1'b0; CEN_pmem = 0; WEN_pmem = 1; A_pmem = ACC_BASE + i;
      #0.5 clk = 1'b1;
      #0.5 clk = 1'b0; CEN_pmem = 1; acc = 1;
      #0.5 clk = 1'b1;
      #0.5 clk = 1'b0; acc = 0; CEN_pmem = 0; WEN_pmem = 0; A_pmem = RELU_BASE + i; sfu_wb = 1; relu_off = 0;
      #0.5 clk = 1'b1;
      #0.5 clk = 1'b0; CEN_pmem = 1; WEN_pmem = 1; sfu_wb = 0;
      #0.5 clk = 1'b1;
    end
    stage_end(7);
  end

  ////////// Readback Check of Stored ReLU Results in PMEM //////////
  out_file = $fopen("out.txt", "r");
  out_scan_file = $fscanf(out_file, "%s", answer);
  out_scan_file = $fscanf(out_file, "%s", answer);
  out_scan_file = $fscanf(out_file, "%s", answer);
  j = 0;
  for (i = 0; i < len_onij; i = i + 1) begin
    #0.5 clk = 1'b0; CEN_pmem = 0; WEN_pmem = 1; A_pmem = RELU_BASE + i;
    #0.5 clk = 1'b1;
    #0.5 clk = 1'b0; CEN_pmem = 1; acc = 1;
    #0.5 clk = 1'b1;
    #0.5 clk = 1'b0; acc = 0; relu_off = 1;
    #0.5 clk = 1'b1;
    #0.5 clk = 1'b0;
      out_scan_file = $fscanf(out_file, "%128b", answer);
      if (sfp_out !== answer) begin
        $display("stored ReLU output %0d ERROR: pmem %128b", i, sfp_out);
        $display("                         answer %128b", answer);
        j = j + 1;
      end
      relu_off = 0;
    #0.5 clk = 1'b1;
  end
  $fclose(out_file);
  if (j == 0) $display("############ stored ReLU outputs in PMEM: all %0d matched #############", len_onij);
  else        begin $display("############ stored ReLU outputs in PMEM: %0d ERRORS #############", j); error = error + j; end

  ////////// Summary Report //////////
  $display("");
  $display("############ Alpha 2 Cycle Count (PIPE=%0d, ZERO_GATE=%0d, ZERO_SKIP=%0d, FUSED_RELU=%0d) ############",
           `PIPE, `ZERO_GATE, `ZERO_SKIP, `FUSED_RELU);
  $display("  L1 (XMEM) writes, act + weight     : %6d", stage_cycles[0]);
  $display("  kernel XMEM -> L0                  : %6d", stage_cycles[1]);
  $display("  kernel loading to PEs (+intermiss.) : %6d", stage_cycles[2]);
  $display("  activation XMEM -> L0              : %6d", stage_cycles[3]);
  $display("  execution (+array drain)           : %6d", stage_cycles[4]);
  $display("  OFIFO -> PMEM                      : %6d", stage_cycles[5]);
  $display("  per-kij reset                      : %6d", stage_cycles[8]);
  $display("  SFU accumulation + store back      : %6d", stage_cycles[6]);
  $display("  SFU ReLU + store back              : %6d", stage_cycles[7]);
  $display("  total simulated cycles             : %6d", cycle);
  $display("");
  $display("############ Sparsity & Memory Access Metrics ############");
  $display("  XMEM activation reads              : %6d  (baseline: 324, saved %.1f%%)",
           cnt_xmem_act_rd, 100.0 * (324 - cnt_xmem_act_rd) / 324.0);
  $display("  PMEM psum writes (OFIFO -> PMEM)   : %6d  (baseline: 324, saved %.1f%%)",
           cnt_pmem_wr, 100.0 * (324 - cnt_pmem_wr) / 324.0);
  $display("  PMEM psum reads  (SFU acc)         : %6d  (baseline: 144, saved %.1f%%, %0d zero taps skipped)",
           cnt_sfu_pmem_rd, 100.0 * (144 - cnt_sfu_pmem_rd) / 144.0, cnt_sfu_skipped);
  $display("  Total on-chip dataflow SRAM ops    : %6d  (baseline: 792, saved %.1f%%)",
           cnt_xmem_act_rd + cnt_pmem_wr + cnt_sfu_pmem_rd,
           100.0 * (792 - (cnt_xmem_act_rd + cnt_pmem_wr + cnt_sfu_pmem_rd)) / 792.0);
  $display("  PE execute slots (after zero-skip) : %6d  (baseline: 20736, saved %.1f%%)",
           cnt_pe_exec_ops, 100.0 * (20736 - cnt_pe_exec_ops) / 20736.0);
  $display("  Active non-zero MAC multiplies     : %6d  (baseline: 20736, total gated/skipped %.1f%%)",
           cnt_pe_nz_ops, 100.0 * (20736 - cnt_pe_nz_ops) / 20736.0);
  $display("");

  if (error == 0) begin
    $display("############ No error detected ##############");
    $display("########### Alpha 2 Completed !! ############");
  end
  else
    $display("############ %0d errors detected ##############", error);

  for (t = 0; t < 10; t = t + 1) begin
    #0.5 clk = 1'b0;
    #0.5 clk = 1'b1;
  end

  #10 $finish;
end

always @ (posedge clk) begin
  D_xmem_q   <= D_xmem;
  CEN_xmem_q <= CEN_xmem;
  WEN_xmem_q <= WEN_xmem;
  A_xmem_q   <= A_xmem;
  CEN_pmem_q <= CEN_pmem;
  WEN_pmem_q <= WEN_pmem;
  A_pmem_q   <= A_pmem;
  ofifo_rd_q <= ofifo_rd;
  ififo_wr_q <= ififo_wr;
  skip_en_q  <= skip_en;
  l0_rd_q    <= l0_rd;
  l0_wr_q    <= l0_wr;
  execute_q  <= execute;
  load_q     <= load;
  acc_q      <= acc;
  sfu_wb_q   <= sfu_wb;
  relu_off_q <= relu_off;
end

endmodule
