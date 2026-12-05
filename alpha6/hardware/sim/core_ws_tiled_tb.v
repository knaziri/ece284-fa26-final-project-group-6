// Alpha 4: channel-tiling testbench for the UNMODIFIED Part 1 core.
//
// Maps a Cin x Cout 3x3 conv onto the fixed 8x8 array by tiling the channel
// dimension:  Ti = ceil(Cin/8) input tiles, To = ceil(Cout/8) output tiles.
// For each output tile we run the Part 1 single-tile flow once per input tile
// and FOLD each input tile's 9-kij psums into a running PMEM accumulator, so
// PMEM use is bounded regardless of Cin. The RTL is not changed at all; tiling
// is pure testbench control sequencing plus the Python golden (gen_tiled.py).
//
// Stimulus/golden + tiling_cfg.vh come from gen_tiled.py. Run via run_tiled.sh.
`timescale 1ns/1ps
`include "tiling_cfg.vh"

module core_ws_tiled_tb;

  parameter bw = 4;
  parameter psum_bw = 16;
  parameter col = 8;
  parameter row = 8;
  parameter len_kij = 9;

  localparam TO       = `TILE_TO;
  localparam TI       = `TILE_TI;
  localparam len_nij  = `TILE_LEN_NIJ;
  localparam len_onij = `TILE_LEN_ONIJ;

  parameter ACC_BASE  = 11'd512;    // PMEM: running accumulator across input tiles, one word per onij
  parameter RELU_BASE = 11'd768;    // PMEM: ReLU results, one word per onij
  localparam WBASE    = 11'd1024;   // XMEM weight region base (activations live at 0..len_nij-1)

  reg clk = 0;
  reg reset = 1;

  wire [35:0] inst_q;

  reg [bw*row-1:0] D_xmem_q = 0;
  reg CEN_xmem = 1, WEN_xmem = 1;  reg [10:0] A_xmem = 0;
  reg CEN_xmem_q = 1, WEN_xmem_q = 1;  reg [10:0] A_xmem_q = 0;
  reg CEN_pmem = 1, WEN_pmem = 1;  reg [10:0] A_pmem = 0;
  reg CEN_pmem_q = 1, WEN_pmem_q = 1;  reg [10:0] A_pmem_q = 0;
  reg ofifo_rd_q = 0, ififo_wr_q = 0, ififo_rd_q = 0, l0_rd_q = 0, l0_wr_q = 0;
  reg execute_q = 0, load_q = 0, acc_q = 0;
  reg acc = 0, sfu_wb = 0, sfu_wb_q = 0, relu_off = 0, relu_off_q = 0;

  reg [bw*row-1:0] D_xmem;
  reg [psum_bw*col-1:0] answer;
  reg ofifo_rd, ififo_wr, ififo_rd, l0_rd, l0_wr, execute, load;
  reg [8*64:1] fname;
  wire ofifo_valid;
  wire [col*psum_bw-1:0] sfp_out;

  integer x_file, x_scan_file, w_file, w_scan_file, out_file, out_scan_file, acc_file, acc_scan_file;
  integer captured_data;
  integer t, i, j, k, kij, it, ot, tap, ntap, addr;
  integer error, jmis;

  // acc_add scratch addresses, 9 per output pixel (identical mapping to Part 1)
  reg [10:0] acc_addr_mem [0:len_onij*len_kij-1];

  // ---------------- cycle counting ----------------
  integer cycle = 0;
  integer xr_cnt=0, xw_cnt=0, pr_cnt=0, pw_cnt=0;
  always @ (posedge clk) cycle <= cycle + 1;
  integer c_xmem = 0, c_array = 0, c_sfu = 0, stage_start;
  task stage_begin; begin stage_start = cycle; end endtask
  // ------------------------------------------------

  assign inst_q[35] = relu_off_q;
  assign inst_q[34] = sfu_wb_q;
  assign inst_q[33] = acc_q;
  assign inst_q[32] = CEN_pmem_q;
  assign inst_q[31] = WEN_pmem_q;
  assign inst_q[30:20] = A_pmem_q;
  assign inst_q[19]    = CEN_xmem_q;
  assign inst_q[18]    = WEN_xmem_q;
  assign inst_q[17:7]  = A_xmem_q;
  assign inst_q[6]   = ofifo_rd_q;
  assign inst_q[5]   = ififo_wr_q;
  assign inst_q[4]   = ififo_rd_q;
  assign inst_q[3]   = l0_rd_q;
  assign inst_q[2]   = l0_wr_q;
  assign inst_q[1]   = execute_q;
  assign inst_q[0]   = load_q;

  core_recfg #(.bw(bw), .col(col), .row(row)) core_instance (
      .clk(clk), .mode(1'b0), .inst(inst_q), .ofifo_valid(ofifo_valid),
      .D_xmem(D_xmem_q), .sfp_out(sfp_out), .drain(1'b0), .os_en(1'b0), .D_wmem(32'b0), .w_addr(13'b0), .w_cen(1'b1), .w_wen(1'b1), .reset(reset));

  // ---- a couple of small helper tasks for the common idioms -----------------
  task tick; begin #0.5 clk = 1'b0; #0.5 clk = 1'b1; end endtask

  task reset_array;   // clear PE weights, FIFOs and SFU before a kij
    begin
      #0.5 clk = 1'b0; reset = 1; #0.5 clk = 1'b1;
      for (k=0; k<10; k=k+1) tick;
      #0.5 clk = 1'b0; reset = 0; #0.5 clk = 1'b1;
      tick;
    end
  endtask

  initial begin
    D_xmem = 0; CEN_xmem = 1; WEN_xmem = 1; A_xmem = 0;
    ofifo_rd = 0; ififo_wr = 0; ififo_rd = 0; l0_rd = 0; l0_wr = 0;
    execute = 0; load = 0; error = 0;

    $dumpfile("core_tiled_tb.vcd");
    $dumpvars(0, core_ws_tiled_tb);

    $readmemb("acc_add.txt", acc_addr_mem);

    // ---- initial reset ----
    #0.5 clk = 1'b0; reset = 1; #0.5 clk = 1'b1;
    for (i=0; i<10; i=i+1) tick;
    #0.5 clk = 1'b0; reset = 0; #0.5 clk = 1'b1;
    tick;

    $display("############ Alpha 4: channel tiling  Cin=%0d(TI=%0d) Cout=%0d(TO=%0d) ############",
             `TILE_CIN, TI, `TILE_COUT, TO);

    for (ot=0; ot<TO; ot=ot+1) begin           // ===== output-channel tile =====
      for (it=0; it<TI; it=it+1) begin          // ===== input-channel tile  =====

        // (A) load this input tile's activations into XMEM 0..len_nij-1
        stage_begin;
        $sformat(fname, "act_it%0d.txt", it);
        x_file = $fopen(fname, "r");
        x_scan_file = $fscanf(x_file, "%s", captured_data);
        x_scan_file = $fscanf(x_file, "%s", captured_data);
        x_scan_file = $fscanf(x_file, "%s", captured_data);
        A_xmem = 0;
        for (t=0; t<len_nij; t=t+1) begin
          #0.5 clk = 1'b0; x_scan_file = $fscanf(x_file, "%32b", D_xmem);
            WEN_xmem = 0; CEN_xmem = 0; if (t>0) A_xmem = A_xmem + 1;
          #0.5 clk = 1'b1;
        end
        #0.5 clk = 1'b0; WEN_xmem = 1; CEN_xmem = 1; A_xmem = 0; #0.5 clk = 1'b1;
        $fclose(x_file);
        c_xmem = c_xmem + (cycle - stage_start);

        // (B) the Part 1 single-tile flow, once per kij, into scratch PMEM 0..323
        for (kij=0; kij<len_kij; kij=kij+1) begin
          $sformat(fname, "weight_ot%0d_it%0d_kij%0d.txt", ot, it, kij);
          w_file = $fopen(fname, "r");
          w_scan_file = $fscanf(w_file, "%s", captured_data);
          w_scan_file = $fscanf(w_file, "%s", captured_data);
          w_scan_file = $fscanf(w_file, "%s", captured_data);

          reset_array;

          // weight -> XMEM weight region
          stage_begin;
          A_xmem = WBASE;
          for (t=0; t<col; t=t+1) begin
            #0.5 clk = 1'b0; w_scan_file = $fscanf(w_file, "%32b", D_xmem);
              WEN_xmem = 0; CEN_xmem = 0; if (t>0) A_xmem = A_xmem + 1;
            #0.5 clk = 1'b1;
          end
          #0.5 clk = 1'b0; WEN_xmem = 1; CEN_xmem = 1; A_xmem = 0; #0.5 clk = 1'b1;
          $fclose(w_file);
          c_xmem = c_xmem + (cycle - stage_start);

          // weight XMEM -> L0  (read data on Q one cycle after address)
          stage_begin;
          A_xmem = WBASE;
          for (t=0; t<col+1; t=t+1) begin
            #0.5 clk = 1'b0;
              if (t<col) begin WEN_xmem = 1; CEN_xmem = 0; if (t>0) A_xmem = A_xmem + 1; end
              else       begin WEN_xmem = 1; CEN_xmem = 1; end
              l0_wr = (t>0);
            #0.5 clk = 1'b1;
          end
          #0.5 clk = 1'b0; l0_wr = 0; CEN_xmem = 1; A_xmem = 0; #0.5 clk = 1'b1;

          // kernel load into PEs
          for (t=0; t<col; t=t+1) begin #0.5 clk = 1'b0; l0_rd = 1; load = 1; #0.5 clk = 1'b1; end
          #0.5 clk = 1'b0; load = 0; l0_rd = 0; #0.5 clk = 1'b1;
          for (i=0; i<10; i=i+1) tick;

          // activation XMEM -> L0
          A_xmem = 0;
          for (t=0; t<len_nij+1; t=t+1) begin
            #0.5 clk = 1'b0;
              if (t<len_nij) begin WEN_xmem = 1; CEN_xmem = 0; if (t>0) A_xmem = A_xmem + 1; end
              else           begin WEN_xmem = 1; CEN_xmem = 1; end
              l0_wr = (t>0);
            #0.5 clk = 1'b1;
          end
          #0.5 clk = 1'b0; l0_wr = 0; CEN_xmem = 1; A_xmem = 0; #0.5 clk = 1'b1;

          // execute
          for (t=0; t<len_nij; t=t+1) begin #0.5 clk = 1'b0; l0_rd = 1; execute = 1; #0.5 clk = 1'b1; end
          #0.5 clk = 1'b0; l0_rd = 0; execute = 0; #0.5 clk = 1'b1;
          for (i=0; i<row+col+4; i=i+1) tick;   // array drain

          if (!ofifo_valid) begin
            $display("ot=%0d it=%0d kij=%0d: ERROR, OFIFO not valid", ot, it, kij);
            error = error + 1;
          end

          // OFIFO -> scratch PMEM at kij*len_nij + nij
          for (t=0; t<len_nij+1; t=t+1) begin
            #0.5 clk = 1'b0;
              ofifo_rd = (t<len_nij); sfu_wb = 0;
              if (t>0) begin CEN_pmem = 0; WEN_pmem = 0; A_pmem = kij*len_nij + t - 1; end
              else     begin CEN_pmem = 1; WEN_pmem = 1; end
            #0.5 clk = 1'b1;
          end
          #0.5 clk = 1'b0; ofifo_rd = 0; CEN_pmem = 1; WEN_pmem = 1; A_pmem = 0; #0.5 clk = 1'b1;
          c_array = c_array + (cycle - stage_start);
        end  // kij
        for (i=0; i<2; i=i+1) tick;   // flush last PMEM write

        // (C) fold this input tile's scratch psums into the running accumulator.
        //   it==0 : accumulator = sum of 9 scratch taps          (9 reads)
        //   it>0  : accumulator += 9 scratch taps, prepend old accumulator (10 reads)
        stage_begin;
        for (i=0; i<len_onij; i=i+1) begin
          // clean SFU before the burst (acc_first will load anyway; keeps it robust)
          #0.5 clk = 1'b0; reset = 1; #0.5 clk = 1'b1;
          #0.5 clk = 1'b0; reset = 0; #0.5 clk = 1'b1;
          ntap = (it>0) ? (len_kij+1) : len_kij;
          for (j=0; j<ntap+1; j=j+1) begin
            #0.5 clk = 1'b0;
              if (j<ntap) begin
                CEN_pmem = 0; WEN_pmem = 1;
                if (it>0 && j==0) addr = ACC_BASE + i;
                else begin tap = (it>0) ? (j-1) : j; addr = acc_addr_mem[i*len_kij + tap]; end
                A_pmem = addr;
              end else begin CEN_pmem = 1; WEN_pmem = 1; end
              if (j>0) acc = 1;
            #0.5 clk = 1'b1;
          end
          // store the running (raw) accumulator back to PMEM
          #0.5 clk = 1'b0; acc = 0; CEN_pmem = 0; WEN_pmem = 0; A_pmem = ACC_BASE + i; sfu_wb = 1; relu_off = 1;
          #0.5 clk = 1'b1;
          #0.5 clk = 1'b0; CEN_pmem = 1; WEN_pmem = 1; sfu_wb = 0; relu_off = 0;
          #0.5 clk = 1'b1;
        end
        c_sfu = c_sfu + (cycle - stage_start);
      end  // it (input tiles)

      // (D1) raw accumulator check vs acc_ot<ot>.txt (pre-ReLU)
      $sformat(fname, "acc_ot%0d.txt", ot);
      out_file = $fopen(fname, "r");
      out_scan_file = $fscanf(out_file, "%s", answer);
      out_scan_file = $fscanf(out_file, "%s", answer);
      out_scan_file = $fscanf(out_file, "%s", answer);
      jmis = 0;
      for (i=0; i<len_onij; i=i+1) begin
        #0.5 clk = 1'b0; CEN_pmem = 0; WEN_pmem = 1; A_pmem = ACC_BASE + i; #0.5 clk = 1'b1;
        #0.5 clk = 1'b0; CEN_pmem = 1; acc = 1; #0.5 clk = 1'b1;
        #0.5 clk = 1'b0; acc = 0; relu_off = 1; #0.5 clk = 1'b1;
        #0.5 clk = 1'b0;
          out_scan_file = $fscanf(out_file, "%128b", answer);
          if (sfp_out !== answer) begin
            if (jmis < 3) begin
              $display("ot=%0d raw acc ERROR onij=%0d: hw %0d  golden %0d", ot, i, $signed(sfp_out[15:0]), $signed(answer[15:0]));
            end
            jmis = jmis + 1;
          end
          relu_off = 0;
        #0.5 clk = 1'b1;
      end
      $fclose(out_file);
      if (jmis==0) $display("ot=%0d: raw accumulator  all %0d words matched", ot, len_onij);
      else begin $display("ot=%0d: raw accumulator  %0d ERRORS", ot, jmis); error = error + jmis; end

      // (D2) ReLU the accumulator -> RELU_BASE
      stage_begin;
      for (i=0; i<len_onij; i=i+1) begin
        #0.5 clk = 1'b0; CEN_pmem = 0; WEN_pmem = 1; A_pmem = ACC_BASE + i; #0.5 clk = 1'b1;
        #0.5 clk = 1'b0; CEN_pmem = 1; acc = 1; #0.5 clk = 1'b1;
        #0.5 clk = 1'b0; acc = 0; CEN_pmem = 0; WEN_pmem = 0; A_pmem = RELU_BASE + i; sfu_wb = 1; relu_off = 0; #0.5 clk = 1'b1;
        #0.5 clk = 1'b0; CEN_pmem = 1; WEN_pmem = 1; sfu_wb = 0; #0.5 clk = 1'b1;
      end
      c_sfu = c_sfu + (cycle - stage_start);

      // (D3) read back ReLU results and check vs out_ot<ot>.txt
      $sformat(fname, "out_ot%0d.txt", ot);
      out_file = $fopen(fname, "r");
      out_scan_file = $fscanf(out_file, "%s", answer);
      out_scan_file = $fscanf(out_file, "%s", answer);
      out_scan_file = $fscanf(out_file, "%s", answer);
      jmis = 0;
      for (i=0; i<len_onij; i=i+1) begin
        #0.5 clk = 1'b0; CEN_pmem = 0; WEN_pmem = 1; A_pmem = RELU_BASE + i; #0.5 clk = 1'b1;
        #0.5 clk = 1'b0; CEN_pmem = 1; acc = 1; #0.5 clk = 1'b1;
        #0.5 clk = 1'b0; acc = 0; relu_off = 1; #0.5 clk = 1'b1;
        #0.5 clk = 1'b0;
          out_scan_file = $fscanf(out_file, "%128b", answer);
          if (sfp_out !== answer) begin
            if (jmis < 3) $display("ot=%0d ReLU out ERROR onij=%0d", ot, i);
            jmis = jmis + 1;
          end
          relu_off = 0;
        #0.5 clk = 1'b1;
      end
      $fclose(out_file);
      if (jmis==0) $display("ot=%0d: ReLU output    all %0d words matched", ot, len_onij);
      else begin $display("ot=%0d: ReLU output    %0d ERRORS", ot, jmis); error = error + jmis; end
    end  // ot (output tiles)

    $display("");
    $display("############ Cycle count ############");
    $display("  XMEM (act+weight) writes : %6d", c_xmem);
    $display("  array (load/exec/OFIFO)  : %6d", c_array);
    $display("  SFU (fold + ReLU)        : %6d", c_sfu);
    $display("  total simulated cycles   : %6d", cycle);
    $display("  XMEM reads (act+weight)  : %6d", xr_cnt);
    $display("  XMEM writes              : %6d", xw_cnt);
    $display("  PMEM reads               : %6d", pr_cnt);
    $display("  PMEM writes              : %6d", pw_cnt);
    $display("  PSUM traffic (words)     : %6d", pr_cnt+pw_cnt);
    $display("RESULT tiles_out=%0d tiles_in=%0d array_runs=%0d total=%0d errors=%0d",
             TO, TI, TO*TI*len_kij, cycle, error);
    $display("");
    if (error==0) begin
      $display("############ No error detected ##############");
      $display("########### Alpha 4 tiling verified !! ######");
    end else
      $display("############ %0d errors detected ##############", error);

    for (t=0; t<10; t=t+1) tick;
    #10 $finish;
  end

  always @ (posedge clk) begin
    D_xmem_q   <= D_xmem;
    CEN_xmem_q <= CEN_xmem; WEN_xmem_q <= WEN_xmem; A_xmem_q <= A_xmem;
    CEN_pmem_q <= CEN_pmem; WEN_pmem_q <= WEN_pmem; A_pmem_q <= A_pmem;
    if (!CEN_xmem && !WEN_xmem) xw_cnt=xw_cnt+1; if (!CEN_xmem && WEN_xmem) xr_cnt=xr_cnt+1;
    if (!CEN_pmem && !WEN_pmem) pw_cnt=pw_cnt+1; if (!CEN_pmem && WEN_pmem) pr_cnt=pr_cnt+1;
    ofifo_rd_q <= ofifo_rd; acc_q <= acc; sfu_wb_q <= sfu_wb; relu_off_q <= relu_off;
    ififo_wr_q <= ififo_wr; ififo_rd_q <= ififo_rd;
    l0_rd_q <= l0_rd; l0_wr_q <= l0_wr; execute_q <= execute; load_q <= load;
  end

endmodule
