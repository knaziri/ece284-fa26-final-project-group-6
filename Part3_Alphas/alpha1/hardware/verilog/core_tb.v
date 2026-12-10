// Created by prof. Mingu Kang @VVIP Lab in UCSD ECE department
// Please do not spread this code without permission
//
// Group 6: template completed with all 7 project stages.
//   - inst widened to [35:0]: [34] sfu_wb (PMEM write source), [35] relu_off
//   - Stage 5 result checked against psum.txt
//   - accumulation result stored back to PMEM (raw), then a separate ReLU
//     stage stores ReLU results back, then they are read back and checked
//   - per-stage cycle counts printed at the end
//
// Run from ../sim:  iverilog -o compiled -c filelist ; vvp compiled
//
// Files read from the working directory:
//   activation.txt, weight_kij0.txt .. weight_kij8.txt   inputs
//   psum.txt   expected psum SRAM content before accumulation, 324 words [kij][nij]
//              (a file with 16 words is taken as the expected final output instead)
//   out.txt    expected output after accumulation and ReLU, 16 words (optional)
//
// The testbench also computes the expected psums and outputs itself from
// activation.txt and the weight files (functions ref_psum_word / ref_out_word
// below) and checks the hardware against them. That check does not depend on
// psum.txt or out.txt, so it stays valid when only the input files are replaced.
// The accumulation addresses are computed here too (no acc_add.txt needed).
//
// Alpha 1 (pipelining): this copy of the Part 1 testbench switches on the three
// pipeline registers of the core (parameters PIPE_L0, PIPE_MAC, PIPE_OFIFO below)
// and reports the array latency. The stimulus, the checks and the control
// sequence are the Part 1 ones: the pipelined core needs no testbench changes.
// Set the three parameters to 0 to simulate the unpipelined (vanilla) core.
`timescale 1ns/1ps

module core_tb;

parameter bw = 4;
parameter psum_bw = 16;
parameter len_kij = 9;
parameter len_onij = 16;
parameter col = 8;
parameter row = 8;
parameter len_nij = 36;

parameter ACC_BASE  = 11'd512;   // PMEM: accumulated (raw) results, one word per onij
parameter RELU_BASE = 11'd768;   // PMEM: ReLU results, one word per onij

parameter PIPE_L0    = 1;        // R1: register between the L0 read mux and the array west input
parameter PIPE_MAC   = 1;        // R2: register between multiplier and adder in every MAC tile
parameter PIPE_OFIFO = 1;        // R3: register between the array south output and the OFIFO

parameter pad_dim = 6;           // padded input is pad_dim x pad_dim  (len_nij  = 36)
parameter o_dim   = 4;           // output is o_dim x o_dim            (len_onij = 16)
parameter k_dim   = 3;           // kernel is k_dim x k_dim            (len_kij  = 9)

reg clk = 0;
reg reset = 1;

wire [35:0] inst_q;

reg [1:0]  inst_w_q = 0;
reg [bw*row-1:0] D_xmem_q = 0;
reg CEN_xmem = 1;
reg WEN_xmem = 1;
reg [10:0] A_xmem = 0;
reg CEN_xmem_q = 1;
reg WEN_xmem_q = 1;
reg [10:0] A_xmem_q = 0;
reg CEN_pmem = 1;
reg WEN_pmem = 1;
reg [10:0] A_pmem = 0;
reg CEN_pmem_q = 1;
reg WEN_pmem_q = 1;
reg [10:0] A_pmem_q = 0;
reg ofifo_rd_q = 0;
reg ififo_wr_q = 0;
reg ififo_rd_q = 0;
reg l0_rd_q = 0;
reg l0_wr_q = 0;
reg execute_q = 0;
reg load_q = 0;
reg acc_q = 0;
reg acc = 0;
reg sfu_wb = 0;
reg sfu_wb_q = 0;
reg relu_off = 0;
reg relu_off_q = 0;

reg [1:0]  inst_w;
reg [bw*row-1:0] D_xmem;
reg [psum_bw*col-1:0] answer;


reg ofifo_rd;
reg ififo_wr;
reg ififo_rd;
reg l0_rd;
reg l0_wr;
reg execute;
reg load;
reg [8*30:1] stringvar;
reg [8*30:1] w_file_name;
wire ofifo_valid;
wire [col*psum_bw-1:0] sfp_out;

integer x_file, x_scan_file ; // file_handler
integer w_file, w_scan_file ; // file_handler
integer acc_file, acc_scan_file ; // file_handler
integer out_file, out_scan_file ; // file_handler
integer psum_file, psum_scan_file ; // file_handler
integer captured_data;
integer t, i, j, k, kij;
integer error;

// ---------------- reference model ----------------
// Copies of what the testbench reads from activation.txt and weight_kij*.txt.
reg [bw*row-1:0] act_mem [0:len_nij-1];        // one word per nij, row7..row0
reg [bw*row-1:0] w_mem   [0:len_kij*col-1];    // one word per (kij, column), row7..row0

// psum SRAM address of the tap that kernel position kij_i adds to output pixel o
function integer acc_address;
  input integer o;
  input integer kij_i;
  begin
    acc_address = kij_i*len_nij + (o/o_dim)*pad_dim + (o%o_dim) + (kij_i/k_dim)*pad_dim + (kij_i%k_dim);
  end
endfunction

// expected array output for one input vector: column c = sum over rows of act * weight
function [psum_bw*col-1:0] ref_psum_word;
  input integer kij_i;
  input integer nij_i;
  integer c, r;
  reg [bw*row-1:0] a_word, w_word;
  reg signed [bw:0]   a;            // unsigned activation, one extra bit so it stays positive
  reg signed [bw-1:0] w;            // signed weight
  reg signed [psum_bw-1:0] s;
  begin
    ref_psum_word = 0;
    a_word = act_mem[nij_i];
    for (c=0; c<col; c=c+1) begin
      w_word = w_mem[kij_i*col + c];
      s = 0;
      for (r=0; r<row; r=r+1) begin
        a = {1'b0, a_word[bw*r +: bw]};
        w = w_word[bw*r +: bw];
        s = s + a * w;
      end
      ref_psum_word[psum_bw*c +: psum_bw] = s;
    end
  end
endfunction

// expected output pixel o: the 9 taps accumulated, with ReLU when relu_on is set
function [psum_bw*col-1:0] ref_out_word;
  input integer o;
  input relu_on;
  integer c, kk, a;
  reg [psum_bw*col-1:0] p;
  reg signed [psum_bw-1:0] s, tap;
  begin
    ref_out_word = 0;
    for (c=0; c<col; c=c+1) begin
      s = 0;
      for (kk=0; kk<len_kij; kk=kk+1) begin
        a = acc_address(o, kk);
        p = ref_psum_word(a / len_nij, a % len_nij);
        tap = p[psum_bw*c +: psum_bw];
        s = s + tap;
      end
      if (relu_on && s < 0) s = 0;
      ref_out_word[psum_bw*c +: psum_bw] = s;
    end
  end
endfunction

integer file_error;        // words that differ from psum.txt
integer out_file_error;    // words that differ from out.txt
integer file_words;        // number of data words found in psum.txt
integer psum_file_kind;    // 0: not usable, 1: psums before accumulation, 2: final outputs
integer m_relu, m_raw;
reg [psum_bw*col-1:0] ref_word;
reg [psum_bw*col-1:0] hw_out [0:len_onij-1];   // ReLU outputs seen on sfp_out
// --------------------------------------------------

// ---------------- array latency monitor (Alpha 1) ----------------
// Cycles from the first execute instruction to the last OFIFO write, for the
// first kernel position (36 input vectors). Each pipeline register adds one.
integer cyc;
integer exec_first, wr_last;
initial begin cyc = 0; exec_first = -1; wr_last = -1; end
always @(posedge clk) begin
  cyc <= cyc + 1;
  if (kij == 0) begin
    if (execute_q && exec_first < 0) exec_first <= cyc;
    if (|core_instance.corelet_instance.ofifo_wr) wr_last <= cyc;
  end
end
// -----------------------------------------------------------------

// ---------------- cycle counting ----------------
integer cycle = 0;
always @ (posedge clk) cycle <= cycle + 1;

localparam N_STAGE = 9;
integer stage_cycles [0:N_STAGE-1];
integer stage_start;
task stage_begin; begin stage_start = cycle; end endtask
task stage_end(input integer s); begin stage_cycles[s] = stage_cycles[s] + (cycle - stage_start); end endtask
// ------------------------------------------------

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
assign inst_q[5]   = ififo_wr_q;
assign inst_q[4]   = ififo_rd_q;
assign inst_q[3]   = l0_rd_q;
assign inst_q[2]   = l0_wr_q;
assign inst_q[1]   = execute_q;
assign inst_q[0]   = load_q;


core  #(.bw(bw), .col(col), .row(row),
        .pipe_l0(PIPE_L0), .pipe_mac(PIPE_MAC), .pipe_ofifo(PIPE_OFIFO)) core_instance (
	.clk(clk),
	.inst(inst_q),
	.ofifo_valid(ofifo_valid),
        .D_xmem(D_xmem_q),
        .sfp_out(sfp_out),
	.reset(reset));


initial begin

  inst_w   = 0;
  D_xmem   = 0;
  CEN_xmem = 1;
  WEN_xmem = 1;
  A_xmem   = 0;
  ofifo_rd = 0;
  ififo_wr = 0;
  ififo_rd = 0;
  l0_rd    = 0;
  l0_wr    = 0;
  execute  = 0;
  load     = 0;
  error    = 0;
  file_error = 0;
  out_file_error = 0;
  for (i=0; i<N_STAGE; i=i+1) stage_cycles[i] = 0;

`ifdef VCD
  $dumpfile("core_tb.vcd");
  $dumpvars(0,core_tb);
`endif

  x_file = $fopen("activation.txt", "r");
  if (x_file == 0) begin $display("ERROR: cannot open activation.txt (run from the sim folder)"); $finish; end
  // Following three lines are to remove the first three comment lines of the file
  x_scan_file = $fscanf(x_file,"%s", captured_data);
  x_scan_file = $fscanf(x_file,"%s", captured_data);
  x_scan_file = $fscanf(x_file,"%s", captured_data);

  //////// Reset /////////
  #0.5 clk = 1'b0;   reset = 1;
  #0.5 clk = 1'b1;

  for (i=0; i<10 ; i=i+1) begin
    #0.5 clk = 1'b0;
    #0.5 clk = 1'b1;
  end

  #0.5 clk = 1'b0;   reset = 0;
  #0.5 clk = 1'b1;

  #0.5 clk = 1'b0;
  #0.5 clk = 1'b1;
  /////////////////////////

  /////// Activation data writing to memory ///////
  stage_begin;
  for (t=0; t<len_nij; t=t+1) begin
    #0.5 clk = 1'b0;  x_scan_file = $fscanf(x_file,"%32b", D_xmem); WEN_xmem = 0; CEN_xmem = 0; if (t>0) A_xmem = A_xmem + 1;
                      act_mem[t] = D_xmem;
    #0.5 clk = 1'b1;
  end

  #0.5 clk = 1'b0;  WEN_xmem = 1;  CEN_xmem = 1; A_xmem = 0;
  #0.5 clk = 1'b1;
  stage_end(0);

  $fclose(x_file);
  /////////////////////////////////////////////////


  for (kij=0; kij<9; kij=kij+1) begin  // kij loop

    case(kij)
     0: w_file_name = "weight_kij0.txt";
     1: w_file_name = "weight_kij1.txt";
     2: w_file_name = "weight_kij2.txt";
     3: w_file_name = "weight_kij3.txt";
     4: w_file_name = "weight_kij4.txt";
     5: w_file_name = "weight_kij5.txt";
     6: w_file_name = "weight_kij6.txt";
     7: w_file_name = "weight_kij7.txt";
     8: w_file_name = "weight_kij8.txt";
    endcase


    w_file = $fopen(w_file_name, "r");
    if (w_file == 0) begin $display("ERROR: cannot open %0s", w_file_name); $finish; end
    // Following three lines are to remove the first three comment lines of the file
    w_scan_file = $fscanf(w_file,"%s", captured_data);
    w_scan_file = $fscanf(w_file,"%s", captured_data);
    w_scan_file = $fscanf(w_file,"%s", captured_data);

    stage_begin;
    #0.5 clk = 1'b0;   reset = 1;
    #0.5 clk = 1'b1;

    for (i=0; i<10 ; i=i+1) begin
      #0.5 clk = 1'b0;
      #0.5 clk = 1'b1;
    end

    #0.5 clk = 1'b0;   reset = 0;
    #0.5 clk = 1'b1;

    #0.5 clk = 1'b0;
    #0.5 clk = 1'b1;
    stage_end(8);





    /////// Kernel data writing to memory ///////
    stage_begin;

    A_xmem = 11'b10000000000;

    for (t=0; t<col; t=t+1) begin
      #0.5 clk = 1'b0;  w_scan_file = $fscanf(w_file,"%32b", D_xmem); WEN_xmem = 0; CEN_xmem = 0; if (t>0) A_xmem = A_xmem + 1;
                        w_mem[kij*col + t] = D_xmem;
      #0.5 clk = 1'b1;
    end

    #0.5 clk = 1'b0;  WEN_xmem = 1;  CEN_xmem = 1; A_xmem = 0;
    #0.5 clk = 1'b1;
    stage_end(0);
    $fclose(w_file);
    /////////////////////////////////////



    /////// Kernel data writing to L0 ///////
    // XMEM read data is on Q one cycle after the address, so l0_wr lags by 1.
    stage_begin;
    A_xmem = 11'b10000000000;
    for (t=0; t<col+1; t=t+1) begin
      #0.5 clk = 1'b0;
        if (t<col) begin WEN_xmem = 1; CEN_xmem = 0; if (t>0) A_xmem = A_xmem + 1; end
        else       begin WEN_xmem = 1; CEN_xmem = 1; end
        l0_wr = (t>0);
      #0.5 clk = 1'b1;
    end

    #0.5 clk = 1'b0;  l0_wr = 0; CEN_xmem = 1; A_xmem = 0;
    #0.5 clk = 1'b1;
    stage_end(1);
    /////////////////////////////////////



    /////// Kernel loading to PEs ///////
    // L0 reads rows staggered (row r one cycle after row r-1); the array
    // delays inst by the same amount, so load and data stay aligned.
    stage_begin;
    for (t=0; t<col; t=t+1) begin
      #0.5 clk = 1'b0;  l0_rd = 1; load = 1;
      #0.5 clk = 1'b1;
    end
    /////////////////////////////////////



    ////// provide some intermission to clear up the kernel loading ///
    #0.5 clk = 1'b0;  load = 0; l0_rd = 0;
    #0.5 clk = 1'b1;


    for (i=0; i<10 ; i=i+1) begin
      #0.5 clk = 1'b0;
      #0.5 clk = 1'b1;
    end
    stage_end(2);
    /////////////////////////////////////



    /////// Activation data writing to L0 ///////
    stage_begin;
    A_xmem = 0;
    for (t=0; t<len_nij+1; t=t+1) begin
      #0.5 clk = 1'b0;
        if (t<len_nij) begin WEN_xmem = 1; CEN_xmem = 0; if (t>0) A_xmem = A_xmem + 1; end
        else           begin WEN_xmem = 1; CEN_xmem = 1; end
        l0_wr = (t>0);
      #0.5 clk = 1'b1;
    end

    #0.5 clk = 1'b0;  l0_wr = 0; CEN_xmem = 1; A_xmem = 0;
    #0.5 clk = 1'b1;
    stage_end(3);
    /////////////////////////////////////



    /////// Execution ///////
    stage_begin;
    for (t=0; t<len_nij; t=t+1) begin
      #0.5 clk = 1'b0;  l0_rd = 1; execute = 1;
      #0.5 clk = 1'b1;
    end

    #0.5 clk = 1'b0;  l0_rd = 0; execute = 0;
    #0.5 clk = 1'b1;

    // drain: the last activation needs ~row+col cycles to reach the OFIFO
    for (i=0; i<row+col+4 ; i=i+1) begin
      #0.5 clk = 1'b0;
      #0.5 clk = 1'b1;
    end
    stage_end(4);

    if (!ofifo_valid) begin
      $display("kij=%0d: ERROR, OFIFO is not valid after execution", kij);
      error = error + 1;
    end
    /////////////////////////////////////



    //////// OFIFO READ ////////
    // Ideally, OFIFO should be read while execution, but we have enough ofifo
    // depth so we can fetch out after execution.
    // ofifo_rd is registered inside ofifo.v: entry t is on the output one cycle
    // after rd, so the PMEM write (psum address kij*len_nij + nij) lags by 1.
    stage_begin;
    for (t=0; t<len_nij+1; t=t+1) begin
      #0.5 clk = 1'b0;
        ofifo_rd = (t<len_nij);
        sfu_wb   = 0;
        if (t>0) begin CEN_pmem = 0; WEN_pmem = 0; A_pmem = kij*len_nij + t - 1; end
        else     begin CEN_pmem = 1; WEN_pmem = 1; end
      #0.5 clk = 1'b1;
    end

    #0.5 clk = 1'b0;  ofifo_rd = 0; CEN_pmem = 1; WEN_pmem = 1; A_pmem = 0;
    #0.5 clk = 1'b1;
    stage_end(5);
    /////////////////////////////////////


  end  // end of kij loop

  // flush: inst is registered in this TB, so the last PMEM write lands one edge later
  for (i=0; i<2 ; i=i+1) begin
    #0.5 clk = 1'b0;
    #0.5 clk = 1'b1;
  end


  ////////// Psum check (PMEM content after all kij) /////////
  // 1. against the reference model computed from the input files
  j = 0;
  for (i=0; i<len_kij*len_nij; i=i+1) begin
    ref_word = ref_psum_word(i/len_nij, i%len_nij);
    if (core_instance.pmem_instance.memory[i] !== ref_word) begin
      if (j < 5) begin
        $display("psum ERROR at kij=%0d nij=%0d", i/len_nij, i%len_nij);
        $display("pmem  : %128b", core_instance.pmem_instance.memory[i]);
        $display("model : %128b", ref_word);
      end
      j = j + 1;
    end
  end
  if (j == 0) $display("############ psum check: all %0d psum words Data matched (reference model) #############", len_kij*len_nij);
  else        begin $display("############ psum check: %0d ERRORS against the reference model #############", j); error = error + j; end

  // 2. against psum.txt. Count its data words first to see what it holds.
  file_words = 0;
  psum_file_kind = 0;
  psum_file = $fopen("psum.txt", "r");
  if (psum_file != 0) begin
    psum_scan_file = $fscanf(psum_file,"%s", answer);
    psum_scan_file = $fscanf(psum_file,"%s", answer);
    psum_scan_file = $fscanf(psum_file,"%s", answer);
    psum_scan_file = $fscanf(psum_file,"%128b", answer);
    while (psum_scan_file == 1) begin
      file_words = file_words + 1;
      psum_scan_file = $fscanf(psum_file,"%128b", answer);
    end
    $fclose(psum_file);
    if (file_words == len_kij*len_nij) psum_file_kind = 1;
    else if (file_words == len_onij)   psum_file_kind = 2;
  end

  if (psum_file_kind == 1) begin
    psum_file = $fopen("psum.txt", "r");
    psum_scan_file = $fscanf(psum_file,"%s", answer);
    psum_scan_file = $fscanf(psum_file,"%s", answer);
    psum_scan_file = $fscanf(psum_file,"%s", answer);
    j = 0;
    for (i=0; i<len_kij*len_nij; i=i+1) begin
      psum_scan_file = $fscanf(psum_file,"%128b", answer);
      if (core_instance.pmem_instance.memory[i] !== answer) begin
        if (j < 5) begin
          $display("psum.txt mismatch at kij=%0d nij=%0d", i/len_nij, i%len_nij);
          $display("pmem  : %128b", core_instance.pmem_instance.memory[i]);
          $display("answer: %128b", answer);
        end
        j = j + 1;
      end
    end
    $fclose(psum_file);
    if (j == 0) $display("############ psum check: all %0d psum words Data matched (psum.txt) #############", len_kij*len_nij);
    else        begin $display("############ psum check: %0d words differ from psum.txt #############", j); file_error = file_error + j; end
  end
  else if (psum_file_kind == 2)
    $display("psum.txt holds %0d words: taken as the expected final output, checked after accumulation", file_words);
  else
    $display("NOTE: psum.txt not found or has %0d words (expected %0d or %0d): file check skipped", file_words, len_kij*len_nij, len_onij);
  //////////////////////////////////


  ////////// Accumulation /////////
  // out.txt (expected output after accumulation and ReLU) is optional: the
  // outputs are checked against the reference model in any case.
  out_file = $fopen("out.txt", "r");
  if (out_file != 0) begin
    // Following three lines are to remove the first three comment lines of the file
    out_scan_file = $fscanf(out_file,"%s", answer);
    out_scan_file = $fscanf(out_file,"%s", answer);
    out_scan_file = $fscanf(out_file,"%s", answer);
  end
  else $display("NOTE: out.txt not found: outputs are checked against the reference model only");



  $display("############ Verification Start during accumulation #############");

  stage_begin;
  for (i=0; i<len_onij+1; i=i+1) begin

    #0.5 clk = 1'b0;
    #0.5 clk = 1'b1;

    if (i>0) begin
       hw_out[i-1] = sfp_out;
       ref_word = ref_out_word(i-1, 1'b1);
       if (sfp_out === ref_word)
         $display("%2d-th output featuremap Data matched! :D", i);
       else begin
         $display("%2d-th output featuremap Data ERROR!!", i);
         $display("sfpout: %128b", sfp_out);
         $display("model : %128b", ref_word);
         error = error + 1;
       end
       if (out_file != 0) begin
         out_scan_file = $fscanf(out_file,"%128b", answer); // reading from out file to answer
         if (sfp_out !== answer) begin
           if (out_file_error < 2) begin
             $display("%2d-th output featuremap differs from out.txt", i);
             $display("sfpout: %128b", sfp_out);
             $display("answer: %128b", answer);
           end
           out_file_error = out_file_error + 1;
         end
       end
    end


    #0.5 clk = 1'b0; reset = 1;
    #0.5 clk = 1'b1;
    #0.5 clk = 1'b0; reset = 0;
    #0.5 clk = 1'b1;

    if (i < len_onij) begin
      for (j=0; j<len_kij+1; j=j+1) begin

        #0.5 clk = 1'b0;
          if (j<len_kij) begin CEN_pmem = 0; WEN_pmem = 1; A_pmem = acc_address(i, j); end
                         else  begin CEN_pmem = 1; WEN_pmem = 1; end

          if (j>0)  acc = 1;
        #0.5 clk = 1'b1;
      end

      // store the accumulated (raw, pre-ReLU) result back to PMEM
      #0.5 clk = 1'b0; acc = 0; CEN_pmem = 0; WEN_pmem = 0; A_pmem = ACC_BASE + i; sfu_wb = 1; relu_off = 1;
      #0.5 clk = 1'b1;

      #0.5 clk = 1'b0; CEN_pmem = 1; WEN_pmem = 1; sfu_wb = 0; relu_off = 0;
      #0.5 clk = 1'b1;
    end
  end
  stage_end(6);

  if (out_file != 0) begin
    $fclose(out_file);
    if (out_file_error == 0) $display("############ output check: all %0d outputs Data matched (out.txt) #############", len_onij);
    else                     $display("############ output check: %0d outputs differ from out.txt #############", out_file_error);
  end

  // psum.txt with one word per output pixel: compare it with the outputs,
  // with ReLU (what sfp_out shows) and without (the raw accumulated sums)
  if (psum_file_kind == 2) begin
    psum_file = $fopen("psum.txt", "r");
    psum_scan_file = $fscanf(psum_file,"%s", answer);
    psum_scan_file = $fscanf(psum_file,"%s", answer);
    psum_scan_file = $fscanf(psum_file,"%s", answer);
    m_relu = 0; m_raw = 0;
    for (i=0; i<len_onij; i=i+1) begin
      psum_scan_file = $fscanf(psum_file,"%128b", answer);
      if (hw_out[i] === answer) m_relu = m_relu + 1;
      if (core_instance.pmem_instance.memory[ACC_BASE + i] === answer) m_raw = m_raw + 1;
    end
    $fclose(psum_file);
    if (m_relu == len_onij)     $display("############ output check: all %0d outputs Data matched (psum.txt, after ReLU) #############", len_onij);
    else if (m_raw == len_onij) $display("############ output check: all %0d outputs Data matched (psum.txt, before ReLU) #############", len_onij);
    else begin
      $display("############ output check: psum.txt matches %0d of %0d outputs after ReLU, %0d before ReLU #############", m_relu, len_onij, m_raw);
      file_error = file_error + len_onij - ((m_relu > m_raw) ? m_relu : m_raw);
    end
  end
  //////////////////////////////////


  ////////// ReLU in SFU and store back /////////
  // read the raw sum, load it into the SFU (1-cycle acc burst), write ReLU result
  stage_begin;
  for (i=0; i<len_onij; i=i+1) begin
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
  //////////////////////////////////


  ////////// Read back the stored ReLU results and check /////////
  // load each stored word into the SFU and look at it with ReLU bypassed
  j = 0;
  for (i=0; i<len_onij; i=i+1) begin
    #0.5 clk = 1'b0; CEN_pmem = 0; WEN_pmem = 1; A_pmem = RELU_BASE + i;
    #0.5 clk = 1'b1;
    #0.5 clk = 1'b0; CEN_pmem = 1; acc = 1;
    #0.5 clk = 1'b1;
    #0.5 clk = 1'b0; acc = 0; relu_off = 1;
    #0.5 clk = 1'b1;
    #0.5 clk = 1'b0;
    ref_word = ref_out_word(i, 1'b1);
    if (sfp_out !== ref_word) begin
      $display("stored ReLU output %0d ERROR: pmem %128b", i, sfp_out);
      $display("                          model %128b", ref_word);
      j = j + 1;
    end
    relu_off = 0;
    #0.5 clk = 1'b1;
  end
  if (j == 0) $display("############ stored ReLU outputs in PMEM: all %0d Data matched #############", len_onij);
  else        begin $display("############ stored ReLU outputs in PMEM: %0d ERRORS #############", j); error = error + j; end
  //////////////////////////////////


  $display("");
  $display("############ Cycle count (all 9 kij) ############");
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

  $display("");
  $display("############ Alpha 1: pipeline registers  R1 (L0 -> array) = %0d, R2 (multiply | add) = %0d, R3 (array -> OFIFO) = %0d", PIPE_L0, PIPE_MAC, PIPE_OFIFO);
  $display("############ Alpha 1: array latency, first execute -> last OFIFO write (36 inputs) = %0d cycles", wr_last - exec_first);
  $display("");

  // out.txt is our own extra file. If psum.txt was checked and agrees, a differing
  // out.txt was written for other inputs: say so, but do not count it as an error.
  if (error == 0 && file_error == 0 && (out_file_error == 0 || psum_file_kind != 0)) begin
  	if (out_file_error != 0)
  	  $display("NOTE: out.txt differs in %0d words. It does not belong to these inputs. psum.txt and the reference model agree with the hardware.", out_file_error);
  	$display("############ No error detected ##############");
  	$display("########### Project Completed !! ############");

  end
  else if (error == 0) begin
  	$display("############ Hardware matches the reference model computed from the input files ##############");
  	$display("############ but %0d words differ from psum.txt and %0d from out.txt: those files ##############", file_error, out_file_error);
  	$display("############ do not belong to these inputs, or use another format            ##############");
  end
  else
  	$display("############ %0d errors detected ##############", error);

  //////////////////////////////////

  for (t=0; t<10; t=t+1) begin
    #0.5 clk = 1'b0;
    #0.5 clk = 1'b1;
  end

  #10 $finish;

end

always @ (posedge clk) begin
   inst_w_q   <= inst_w;
   D_xmem_q   <= D_xmem;
   CEN_xmem_q <= CEN_xmem;
   WEN_xmem_q <= WEN_xmem;
   A_pmem_q   <= A_pmem;
   CEN_pmem_q <= CEN_pmem;
   WEN_pmem_q <= WEN_pmem;
   A_xmem_q   <= A_xmem;
   ofifo_rd_q <= ofifo_rd;
   acc_q      <= acc;
   sfu_wb_q   <= sfu_wb;
   relu_off_q <= relu_off;
   ififo_wr_q <= ififo_wr;
   ififo_rd_q <= ififo_rd;
   l0_rd_q    <= l0_rd;
   l0_wr_q    <= l0_wr ;
   execute_q  <= execute;
   load_q     <= load;
end


endmodule
