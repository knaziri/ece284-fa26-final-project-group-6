// Created by prof. Mingu Kang @VVIP Lab in UCSD ECE department
// Please do not spread this code without permission 
module mac_tile (clk, out_s, in_w, out_e, in_n, inst_w, inst_e, reset);

parameter bw = 4;
parameter psum_bw = 16;
parameter pipe = 0;      // Alpha 1: 1 = 2-stage MAC (register between multiplier and adder)
parameter zero_gate = 0; // Alpha 2: 1 = zero-operand isolation + gated p_q + adder bypass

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
if (pipe && zero_gate) begin : mac_pipe_zg
  // Alpha 1 + Alpha 2: isolate activation input when a==0, b==0, or idle (keep
  // stationary weight b_q un-gated so it never toggles with a_q), clock-enable
  // gate the product register p_q, and bypass the psum adder on zero products.
  wire                      mul_en = inst_q[1] & (|a_q) & (|b_q);
  wire signed [bw:0]        a_iso  = mul_en ? {1'b0, a_q} : {(bw+1){1'b0}};
  wire signed [bw-1:0]      b_s    = b_q;
  wire signed [2*bw:0]      prod_w = a_iso * b_s;
  reg  signed [2*bw:0]      p_q;
  reg                       nz_q;
  wire signed [psum_bw-1:0] c_s    = c_q;

  always @ (posedge clk) begin
    if (reset) begin
      p_q  <= {(2*bw+1){1'b0}};
      nz_q <= 1'b0;
    end
    else begin
      nz_q <= mul_en;
      if (mul_en)
        p_q <= prod_w;
    end
  end

  assign mac_out = nz_q ? (p_q + c_s) : c_s;
end
else if (pipe) begin : mac_pipe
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
else if (zero_gate) begin : mac_comb_zg
  // Alpha 2 (combinational MAC): isolate activation input to 0 (keep stationary
  // weight b_q un-gated) and bypass the adder whenever a==0, b==0, or idle.
  wire                      mul_en = inst_q[1] & (|a_q) & (|b_q);
  wire signed [bw:0]        a_iso  = mul_en ? {1'b0, a_q} : {(bw+1){1'b0}};
  wire signed [bw-1:0]      b_s    = b_q;
  wire signed [2*bw:0]      prod_w = a_iso * b_s;
  wire signed [psum_bw-1:0] c_s    = c_q;

  assign mac_out = mul_en ? (prod_w + c_s) : c_s;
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
