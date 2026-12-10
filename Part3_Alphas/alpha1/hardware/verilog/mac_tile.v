// Created by prof. Mingu Kang @VVIP Lab in UCSD ECE department
// Please do not spread this code without permission 
module mac_tile (clk, out_s, in_w, out_e, in_n, inst_w, inst_e, reset);

parameter bw = 4;
parameter psum_bw = 16;
parameter pipe = 0;  // Alpha 1: 1 = 2-stage MAC (register between multiplier and adder)

output [psum_bw-1:0] out_s;
input  [bw-1:0] in_w; // inst[1]:execute, inst[0]: kernel loading
output [bw-1:0] out_e;
input  [1:0] inst_w;
output [1:0] inst_e;
input  [psum_bw-1:0] in_n;
input  clk;
input  reset;

reg [1:0] inst_q;
reg [bw-1:0] a_q;
reg [bw-1:0] b_q;
reg [psum_bw-1:0] c_q;
reg load_ready_q;
wire [psum_bw-1:0] mac_out;

assign out_e  = a_q;
assign inst_e = inst_q;
assign out_s  = mac_out;

generate
if (pipe) begin : mac_pipe
  // Stage 1: product register. Stage 2: add the psum coming from the tile above.
  // Every row is delayed by the same one cycle, so c_q (from the row above) still
  // lines up with the product of the same nij; only the array latency grows by 1.
  wire signed [bw:0]     a_pad = {1'b0, a_q};       // activation is unsigned
  wire signed [bw-1:0]   b_s   = b_q;               // weight is signed
  reg  signed [2*bw:0]   p_q;
  wire signed [psum_bw-1:0] c_s = c_q;

  always @ (posedge clk) begin
    if (reset) p_q <= 0;
    else       p_q <= a_pad * b_s;
  end

  assign mac_out = p_q + c_s;
end
else begin : mac_comb
  mac #(.bw(bw), .psum_bw(psum_bw)) mac_instance (
        .a(a_q),
        .b(b_q),
        .c(c_q),
        .out(mac_out)
  );
end
endgenerate

always @ (posedge clk) begin
  if (reset) begin
    inst_q       <= 2'b00;
    load_ready_q <= 1'b1;
    a_q          <= 0;
    b_q          <= 0;
    c_q          <= 0;
  end
  else begin
    inst_q[1] <= inst_w[1];
    c_q       <= in_n;
    if (inst_w[0] | inst_w[1])
      a_q <= in_w;
    if (inst_w[0] & load_ready_q) begin
      b_q          <= in_w;
      load_ready_q <= 1'b0;
    end
    if (load_ready_q == 1'b0)
      inst_q[0] <= inst_w[0];
  end
end

endmodule
