// Alpha 5 unit test: does act_decompressor rebuild the exact uncompressed vectors?
// Loads the compressed mask/data streams into an SRAM, lets the decompressor drive
// the reads, and checks every emitted vector against activation_tile0.txt.
`timescale 1ns/1ps
`include "a5_cfg.vh"

module decomp_tb;
  localparam WORDW = 32;

  reg clk = 0, reset = 1, start = 0, loading = 1;
  reg  [10:0] tbA = 0;  reg tbCEN = 1, tbWEN = 1;  reg [WORDW-1:0] tbD = 0;

  wire [10:0] dA;  wire dCEN;
  wire [WORDW-1:0] vec;  wire vec_wr, busy;
  wire [WORDW-1:0] xQ;

  wire [10:0] xA   = loading ? tbA   : dA;
  wire        xCEN = loading ? tbCEN : dCEN;
  wire        xWEN = loading ? tbWEN : 1'b1;

  sram_32b_w2048 xmem (.CLK(clk), .D(tbD), .Q(xQ), .CEN(xCEN), .WEN(xWEN), .A(xA));

  act_decompressor #(.row(8), .bw(4), .grp(`A5_GRP)) dut (
     .clk(clk), .reset(reset), .start(start),
     .mask_base(`A5_MASK_BASE), .data_base(`A5_DATA_BASE),
     .spad(`A5_SPAD), .pad(`A5_PAD),
     .n_mask_words(`A5_MASK_WORDS), .n_data_words(`A5_DATA_WORDS),
     .xmem_q(xQ), .xmem_addr(dA), .xmem_cen(dCEN), .vec(vec), .vec_wr(vec_wr), .busy(busy));

  integer f, s, i, n, errors;
  reg [WORDW-1:0] expected [0:`A5_NVEC-1];
  reg [WORDW-1:0] word;
  integer dummy;

  // capture emitted vectors
  reg [WORDW-1:0] got [0:`A5_NVEC-1];
  integer gi = 0;
  always @(posedge clk) if (!reset && vec_wr) begin got[gi] = vec; gi = gi + 1; end

  initial begin
    errors = 0;
    // load expected uncompressed vectors
    f = $fopen("activation_tile0.txt", "r");
    s = $fscanf(f, "%s", dummy); s = $fscanf(f, "%s", dummy); s = $fscanf(f, "%s", dummy);
    for (i = 0; i < `A5_NVEC; i = i + 1) begin s = $fscanf(f, "%32b", expected[i]); end
    $fclose(f);

    // reset
    #0.5 clk = 0; reset = 1; #0.5 clk = 1;
    for (i = 0; i < 4; i = i + 1) begin #0.5 clk = 0; #0.5 clk = 1; end
    #0.5 clk = 0; reset = 0; #0.5 clk = 1;

    // write the mask stream
    loading = 1;
    f = $fopen("mask_tile0.txt", "r");
    s = $fscanf(f, "%s", dummy); s = $fscanf(f, "%s", dummy); s = $fscanf(f, "%s", dummy);
    for (i = 0; i < `A5_MASK_WORDS; i = i + 1) begin
      s = $fscanf(f, "%32b", word);
      #0.5 clk = 0; tbA = `A5_MASK_BASE + i; tbD = word; tbCEN = 0; tbWEN = 0;
      #0.5 clk = 1;
    end
    $fclose(f);
    // write the data stream
    f = $fopen("data_tile0.txt", "r");
    s = $fscanf(f, "%s", dummy); s = $fscanf(f, "%s", dummy); s = $fscanf(f, "%s", dummy);
    for (i = 0; i < `A5_DATA_WORDS; i = i + 1) begin
      s = $fscanf(f, "%32b", word);
      #0.5 clk = 0; tbA = `A5_DATA_BASE + i; tbD = word; tbCEN = 0; tbWEN = 0;
      #0.5 clk = 1;
    end
    $fclose(f);
    #0.5 clk = 0; tbCEN = 1; tbWEN = 1;
    #0.5 clk = 1;

    // hand the SRAM to the decompressor and start
    loading = 0;
    #0.5 clk = 0; start = 1;
    #0.5 clk = 1;
    #0.5 clk = 0; start = 0;
    #0.5 clk = 1;

    // run until done
    n = 0;
    while (busy && n < 2000) begin #0.5 clk = 0; #0.5 clk = 1; n = n + 1; end
    for (i = 0; i < 6; i = i + 1) begin #0.5 clk = 0; #0.5 clk = 1; end

    // check
    if (gi != `A5_NVEC) begin
      $display("ERROR: emitted %0d vectors, expected %0d", gi, `A5_NVEC);
      errors = errors + 1;
    end
    for (i = 0; i < `A5_NVEC; i = i + 1) begin
      if (got[i] !== expected[i]) begin
        if (errors < 8) begin
          $display("vec %0d MISMATCH got=%08h exp=%08h", i, got[i], expected[i]);
        end
        errors = errors + 1;
      end
    end
    if (errors == 0)
      $display("DECOMP OK: all %0d vectors reconstructed bit-exact (feed cycles=%0d)", `A5_NVEC, n);
    else
      $display("DECOMP FAIL: %0d errors", errors);
    #10 $finish;
  end
endmodule
