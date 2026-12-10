// Alpha 6: wide/parameterizable 32-bit SRAM for the OS harness (same 1-cycle read
// behaviour as sram_32b_w2048; deeper so Cout=512 weight words fit). aw-bit address.
module sram_32b_os (CLK, D, Q, CEN, WEN, A);
  parameter aw  = 13;        // 8192 words
  parameter num = (1<<aw);

  input  CLK, WEN, CEN;
  input  [31:0] D;
  input  [aw-1:0] A;
  output [31:0] Q;

  reg [31:0] memory [0:num-1];
  reg [aw-1:0] add_q;
  assign Q = memory[add_q];

  always @ (posedge CLK) begin
    if (!CEN && WEN) add_q    <= A;   // read
    if (!CEN && !WEN) memory[A] <= D; // write
  end
endmodule
