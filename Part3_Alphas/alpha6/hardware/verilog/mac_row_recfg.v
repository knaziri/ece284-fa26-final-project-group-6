// Alpha 6: one row of reconfigurable tiles. Activation + inst flow west->east;
// psum bus (in_n/out_s) and OS weight bus (in_n_w/out_s_w) pass vertically through.
module mac_row_recfg (clk, reset, mode, drain, in_w, inst_w,
                      in_n, in_n_w, out_s, out_s_w, valid);

  parameter bw = 4;
  parameter psum_bw = 16;
  parameter col = 8;

  input  clk, reset, mode, drain;
  input  [bw-1:0] in_w;
  input  [1:0] inst_w;
  input  [psum_bw*col-1:0] in_n;
  input  [bw*col-1:0] in_n_w;
  output [psum_bw*col-1:0] out_s;
  output [bw*col-1:0] out_s_w;
  output [col-1:0] valid;

  wire [(col+1)*bw-1:0] temp;        // activation west->east
  wire [2*(col+1)-1:0]  inst_temp;   // inst west->east

  assign temp[bw-1:0]   = in_w;
  assign inst_temp[1:0] = inst_w;

  genvar i;
  generate
  for (i=1; i < col+1; i=i+1) begin : col_num
      mac_tile_recfg #(.bw(bw), .psum_bw(psum_bw)) mac_tile_instance (
         .clk(clk), .reset(reset), .mode(mode), .drain(drain),
         .in_w(temp[bw*i-1:bw*(i-1)]),
         .out_e(temp[bw*(i+1)-1:bw*i]),
         .inst_w(inst_temp[2*i-1:2*(i-1)]),
         .inst_e(inst_temp[2*(i+1)-1:2*i]),
         .in_n(in_n[psum_bw*i-1:psum_bw*(i-1)]),
         .out_s(out_s[psum_bw*i-1:psum_bw*(i-1)]),
         .in_n_w(in_n_w[bw*i-1:bw*(i-1)]),
         .out_s_w(out_s_w[bw*i-1:bw*(i-1)]));
      assign valid[i-1] = inst_temp[2*(i+1)-1];
  end
  endgenerate

endmodule
