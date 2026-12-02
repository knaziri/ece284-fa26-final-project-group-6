// Alpha 5: hardware activation decompressor.
//
// Reconstructs the full row*bw-bit activation vectors the 8x8 array expects from
// a compressed in-memory representation that stores, per spatial position, only
// its non-zero channel GROUPS plus a small non-zero-group bitmap. Group size is
// `grp` channels (grp=2 == the professor's "two vertically adjacent entries").
//
// Two word-aligned streams live in the activation SRAM (both read through the one
// 32-bit port, 1-cycle latency, same as sram_32b_w2048):
//   mask stream : NG = row/grp bits per vector, P = (row*bw)/NG masks per word
//   data stream : GW = grp*bw bits per non-zero group, Q = (row*bw)/GW groups/word
// A vector's 32-bit word is rebuilt as: for g in 0..NG-1, if its mask bit is set
// take the next data group and place it at channels [grp*g .. grp*g+grp-1], else
// leave that group zero. Output is bit-identical to the uncompressed activation,
// so the array result is bit-exact; the win is memory + SRAM reads + toggles, not
// array execute cycles (all `row` channels still share one array time-step).
//
// The block drives the SRAM read address itself (xmem_addr/xmem_cen, combinational
// so the 1-cycle read latency lines up) and emits one vec + vec_wr strobe per
// reconstructed vector, to be wired as l0_in / l0_wr.
module act_decompressor (clk, reset, start, mask_base, data_base, n_vec,
                         xmem_q, xmem_addr, xmem_cen, vec, vec_wr, busy);

  parameter row = 8;
  parameter bw  = 4;
  parameter grp = 2;                     // channels per group

  localparam WORDW = row*bw;             // 32: one activation vector / one SRAM word
  localparam NG    = row/grp;            // groups per vector (4 for grp=2)
  localparam GW    = grp*bw;             // bits per group (8 for grp=2)
  localparam P     = WORDW/NG;           // masks packed per word (8)
  localparam Q     = WORDW/GW;           // groups packed per word (4)

  input  clk, reset, start;
  input  [10:0] mask_base, data_base;
  input  [6:0]  n_vec;
  input  [WORDW-1:0] xmem_q;             // SRAM read data (1 cycle after address)
  output reg [10:0] xmem_addr;           // combinational read address
  output reg xmem_cen;                   // combinational: 0 = read this cycle
  output reg [WORDW-1:0] vec;
  output reg vec_wr;
  output reg busy;

  localparam S_IDLE=0, S_EMIT=1, S_FM0=2, S_FM1=3, S_FD0=4, S_FD1=5;
  reg [2:0] state;

  reg [6:0]  v;                          // vectors emitted so far
  reg [3:0]  g;                          // group index within the current vector
  reg [WORDW-1:0] vec_acc;

  reg [WORDW-1:0] mbuf;  reg mvalid;  reg [3:0] mcnt;   // mask word buffer + consume count
  reg [WORDW-1:0] dbuf;  reg dvalid;  reg [3:0] dcnt;   // data word buffer + consume count
  reg [10:0] maddr, daddr;              // next mask / data word address to fetch

  wire [NG-1:0] cur_mask = mbuf >> (NG*mcnt);
  wire [GW-1:0] cur_grp  = dbuf >> (GW*dcnt);

  // Skip clear groups: among this vector's groups at index >= g, find the lowest
  // set one (gs), whether none remain (rem_empty), and whether it is the last set
  // one (last_set). A vector then costs ~(#non-zero groups) cycles, not NG.
  wire [NG-1:0] lt_g = (1 << g) - 1;                 // bits below g
  wire [NG-1:0] rem  = cur_mask & ~lt_g;             // set groups at index >= g
  reg  [3:0] gs;
  integer bi;
  always @(*) begin
    gs = 0;
    for (bi = NG-1; bi >= 0; bi = bi - 1) if (rem[bi]) gs = bi[3:0];
  end
  wire rem_empty = (rem == 0);
  wire [NG-1:0] le_gs = (1 << (gs + 1)) - 1;         // bits 0..gs
  wire last_set = ((rem & ~le_gs) == 0);             // no set group above gs
  wire [WORDW-1:0] cur_grp_at_gs = {{(WORDW-GW){1'b0}}, cur_grp} << (GW*gs);

  // SRAM read address/enable are combinational so Q is valid the cycle after S_F*0.
  always @(*) begin
    xmem_cen  = 1'b1;
    xmem_addr = 11'd0;
    if (state == S_FM0) begin xmem_addr = maddr; xmem_cen = 1'b0; end
    else if (state == S_FD0) begin xmem_addr = daddr; xmem_cen = 1'b0; end
  end

  always @(posedge clk) begin
    if (reset) begin
      state <= S_IDLE; busy <= 0; vec_wr <= 0;
      v <= 0; g <= 0; vec_acc <= 0;
      mvalid <= 0; dvalid <= 0; mcnt <= 0; dcnt <= 0;
    end
    else begin
      vec_wr <= 0;                       // default: single-cycle strobe
      case (state)

        S_IDLE: begin
          busy <= 0;
          if (start) begin
            busy <= 1;
            v <= 0; g <= 0; vec_acc <= 0;
            mvalid <= 0; dvalid <= 0; mcnt <= 0; dcnt <= 0;
            maddr <= mask_base; daddr <= data_base;
            state <= S_EMIT;
          end
        end

        // mask word: S_FM0 presents the address, S_FM1 captures Q
        S_FM0: state <= S_FM1;
        S_FM1: begin mbuf <= xmem_q; mvalid <= 1; mcnt <= 0;
                     maddr <= maddr + 1'b1; state <= S_EMIT; end

        // data word: S_FD0 presents the address, S_FD1 captures Q
        S_FD0: state <= S_FD1;
        S_FD1: begin dbuf <= xmem_q; dvalid <= 1; dcnt <= 0;
                     daddr <= daddr + 1'b1; state <= S_EMIT; end

        S_EMIT: begin
          if (v == n_vec) begin busy <= 0; state <= S_IDLE; end
          else if (!mvalid)             state <= S_FM0;       // need this vector's mask word
          else if (rem_empty) begin
            // no set groups left: emit the vector (clear groups already zero)
            vec <= vec_acc; vec_wr <= 1;
            vec_acc <= 0; g <= 0; v <= v + 1'b1;
            mcnt <= mcnt + 1'b1;
            if (mcnt == P-1) mvalid <= 0;
          end
          else if (!dvalid)             state <= S_FD0;       // need a data word for group gs
          else begin
            // place the next set group gs; consume one data group
            dcnt <= dcnt + 1'b1;
            if (dcnt == Q-1) dvalid <= 0;                     // data word exhausted
            if (last_set) begin
              vec <= vec_acc | cur_grp_at_gs; vec_wr <= 1;    // last group -> emit
              vec_acc <= 0; g <= 0; v <= v + 1'b1;
              mcnt <= mcnt + 1'b1;
              if (mcnt == P-1) mvalid <= 0;
            end
            else begin
              vec_acc[GW*gs +: GW] <= cur_grp;
              g <= gs + 1'b1;
            end
          end
        end

        default: state <= S_IDLE;
      endcase
    end
  end

endmodule
