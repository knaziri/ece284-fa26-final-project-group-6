// Alpha 6: per-lane skew buffer for the OS feeders. Streams one word per cycle
// (all `n` lanes carry the same contraction index k from an SRAM); lane i is
// delayed by i cycles, producing the diagonal skew the OS array needs at its
// west (per output-position) and north (per output-channel) edges. Reset clears
// every stage to 0, so unfilled lanes feed exact zeros (no X) into the array.
module skew_buf (clk, reset, en, in, out);
  parameter bw = 4;
  parameter n  = 8;

  input  clk, reset, en;
  input  [n*bw-1:0] in;
  output [n*bw-1:0] out;

  reg [bw-1:0] sr [0:n-1][0:n-1];   // sr[lane][stage]
  integer lane, s;

  always @ (posedge clk) begin
    if (reset) begin
      for (lane=0; lane<n; lane=lane+1)
        for (s=0; s<n; s=s+1) sr[lane][s] <= {bw{1'b0}};
    end
    else if (en) begin
      for (lane=0; lane<n; lane=lane+1) begin
        sr[lane][0] <= in[bw*(lane+1)-1 -: bw];
        for (s=1; s<n; s=s+1) sr[lane][s] <= sr[lane][s-1];
      end
    end
  end

  genvar i;
  generate
    for (i=0; i<n; i=i+1) begin : tap
      if (i==0) assign out[bw-1:0] = en ? in[bw-1:0] : {bw{1'b0}};  // lane 0: delay 0, gated (no X leak)
      else      assign out[bw*(i+1)-1 -: bw] = sr[i][i-1];          // lane i: delay i
    end
  endgenerate

endmodule
