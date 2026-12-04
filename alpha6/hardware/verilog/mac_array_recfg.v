// Alpha 6: reconfigurable 8x8 array. mode=0 WS (psum flows N->S, top in_n=0, exactly
// like the vanilla mac_array), mode=1 OS (weight bus flows N->S from in_n_w; during
// `drain` the accumulators shift south out of out_s). inst is delayed one cycle per
// row (inst_w_temp) to match the per-row west-edge skew, identical to the vanilla array.
module mac_array_recfg (clk, reset, mode, drain, out_s, out_s_w,
                        in_w, in_n, in_n_w, inst_w, valid);

  parameter bw = 4;
  parameter psum_bw = 16;
  parameter col = 8;
  parameter row = 8;

  input  clk, reset, mode, drain;
  output [psum_bw*col-1:0] out_s;
  output [bw*col-1:0] out_s_w;
  input  [row*bw-1:0] in_w;        // west activation, one lane per row
  input  [psum_bw*col-1:0] in_n;   // north psum/accumulator in (0 in both modes)
  input  [bw*col-1:0] in_n_w;      // north weight bus (OS)
  input  [1:0] inst_w;
  output [col-1:0] valid;

  reg  [2*row-1:0] inst_w_temp;
  wire [psum_bw*col*(row+1)-1:0] temp;    // psum N->S
  wire [bw*col*(row+1)-1:0]      temp_w;  // weight N->S
  wire [row*col-1:0] valid_temp;

  assign out_s   = temp[psum_bw*col*(row+1)-1:psum_bw*col*row];
  assign out_s_w = temp_w[bw*col*(row+1)-1:bw*col*row];
  assign temp[psum_bw*col-1:0] = in_n;      // row-0 north psum
  assign temp_w[bw*col-1:0]    = in_n_w;    // row-0 north weight
  assign valid = valid_temp[row*col-1:row*col-col];

  genvar i;
  generate
  for (i=1; i < row+1; i=i+1) begin : row_num
      mac_row_recfg #(.bw(bw), .psum_bw(psum_bw), .col(col)) mac_row_instance (
         .clk(clk), .reset(reset), .mode(mode), .drain(drain),
         .in_w(in_w[bw*i-1:bw*(i-1)]),
         .inst_w(inst_w_temp[2*i-1:2*(i-1)]),
         .in_n(temp[psum_bw*col*i-1:psum_bw*col*(i-1)]),
         .in_n_w(temp_w[bw*col*i-1:bw*col*(i-1)]),
         .out_s(temp[psum_bw*col*(i+1)-1:psum_bw*col*i]),
         .out_s_w(temp_w[bw*col*(i+1)-1:bw*col*i]),
         .valid(valid_temp[col*i-1:col*(i-1)]));
  end
  endgenerate

  always @ (posedge clk) begin
    inst_w_temp[1:0]   <= inst_w;
    inst_w_temp[3:2]   <= inst_w_temp[1:0];
    inst_w_temp[5:4]   <= inst_w_temp[3:2];
    inst_w_temp[7:6]   <= inst_w_temp[5:4];
    inst_w_temp[9:8]   <= inst_w_temp[7:6];
    inst_w_temp[11:10] <= inst_w_temp[9:8];
    inst_w_temp[13:12] <= inst_w_temp[11:10];
    inst_w_temp[15:14] <= inst_w_temp[13:12];
  end

endmodule
