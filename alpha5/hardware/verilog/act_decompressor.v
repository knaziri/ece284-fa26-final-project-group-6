// Alpha 5: hardware activation decompressor (one vector per cycle, padding-free).
//
// Rebuilds the full row*bw-bit activation vectors the 8x8 array expects from a
// compressed representation that stores, for each REAL spatial position only, its
// non-zero channel GROUPS plus a small non-zero-group bitmap. Group size is `grp`
// channels (grp=2 == the professor's "two vertically adjacent entries").
//
// Padding is NOT stored. The border of the padded map is generated here from the
// position index (r,c counters + pad/spad), so a padding position emits a zero
// vector with no mask bit and no stored data -- exactly what a real design does
// instead of storing a zero border. Two word-aligned streams, both read through the
// one 32-bit SRAM port (sram_32b_w2048, 1-cycle latency):
//   mask stream : NG = row/grp bits per REAL vector, P = (row*bw)/NG masks per word
//   data stream : GW = grp*bw bits per non-zero group, Q = (row*bw)/GW groups/word
//
// Throughput: one reconstructed vector per cycle. The masks (a few words) preload
// into a register while the leading padding emits; a 2-word (8-group) data buffer is
// kept topped up by one pipelined SRAM read per cycle (popcount of the mask says how
// many groups a vector consumes; a small mux places them into the set slots). Output
// is bit-identical to the uncompressed activation, so the array result is bit-exact.
module act_decompressor (clk, reset, start, mask_base, data_base, spad, pad,
                         n_mask_words, n_data_words,
                         xmem_q, xmem_addr, xmem_cen, vec, vec_wr, busy);

  parameter row = 8;
  parameter bw  = 4;
  parameter grp = 2;                 // channels per group
  parameter maxreal = 16;            // max real positions (features[27]: 4x4 = 16)

  localparam WORDW = row*bw;          // 32
  localparam NG    = row/grp;         // groups per vector
  localparam GW    = grp*bw;          // bits per group
  localparam Q     = WORDW/GW;        // groups per 32-bit data word
  localparam CAP   = 2*Q;             // 2-word data buffer (groups)

  input  clk, reset, start;
  input  [10:0] mask_base, data_base;
  input  [5:0]  spad;                // padded map width (6 for features[27])
  input  [3:0]  pad;                 // padding (1)
  input  [4:0]  n_mask_words;        // mask words to read
  input  [7:0]  n_data_words;        // data words to read
  input  [WORDW-1:0] xmem_q;
  output reg [10:0] xmem_addr;
  output reg xmem_cen;
  output reg [WORDW-1:0] vec;
  output reg vec_wr;
  output reg busy;

  // ---- state ----
  reg [5:0] r, c;                                  // current position
  reg [6:0] real_idx;                              // real positions emitted so far
  reg [maxreal*NG-1:0] mask_flat;                  // preloaded masks (real positions)
  reg mask_loaded;
  reg [2*WORDW-1:0] dbuf;                          // data group buffer (CAP groups)
  reg [4:0] dcnt;                                  // valid groups in dbuf
  reg [6:0] rd_next;                               // next compressed word to issue
  reg cap_pending;                                 // a read was issued last cycle
  reg [6:0] cap_idx;                               // which word that read fetched

  // ---- combinational decode of the current position ----
  wire is_pad = (r < pad) || (r >= spad - pad) || (c < pad) || (c >= spad - pad);
  wire [NG-1:0] cur_mask = mask_flat >> (real_idx*NG);

  integer pg;
  reg [4:0] kpop;                                  // popcount of cur_mask
  always @(*) begin kpop = 0; for (pg=0; pg<NG; pg=pg+1) kpop = kpop + cur_mask[pg]; end

  // incoming data word (if a data read lands this cycle) appended at the buffer top
  wire data_ready = cap_pending && (cap_idx >= n_mask_words);
  wire [2*WORDW-1:0] inword_ext = {{WORDW{1'b0}}, xmem_q};
  wire [2*WORDW-1:0] dbuf_app = dbuf | (data_ready ? (inword_ext << (dcnt*GW)) : {2*WORDW{1'b0}});
  wire [4:0] dcnt_app = dcnt + (data_ready ? Q[4:0] : 5'd0);

  // place the low kpop groups of dbuf_app into the set slots of cur_mask
  integer ag, asrc;
  reg [WORDW-1:0] asm_vec;
  always @(*) begin
    asm_vec = 0; asrc = 0;
    for (ag=0; ag<NG; ag=ag+1)
      if (cur_mask[ag]) begin
        asm_vec[ag*GW +: GW] = dbuf_app[asrc*GW +: GW];
        asrc = asrc + 1;
      end
  end

  wire real_ready = mask_loaded && (dcnt_app >= kpop);
  wire do_emit    = busy && (is_pad || real_ready);          // emit a vector this cycle
  wire [4:0] consume_k = (busy && !is_pad && real_ready) ? kpop : 5'd0;
  wire [4:0] next_dcnt = dcnt_app - consume_k;
  wire last_pos = (r == spad - 1) && (c == spad - 1);

  // ---- read engine (pipelined: issue one word per cycle, capture the previous) ----
  wire mask_phase  = (rd_next < n_mask_words);
  wire more_to_read = (rd_next < n_mask_words + n_data_words);
  wire want_read = busy && more_to_read && (mask_phase || (next_dcnt + Q <= CAP));

  always @(*) begin
    xmem_cen  = 1'b1;
    xmem_addr = 11'd0;
    if (want_read) begin
      xmem_cen  = 1'b0;
      xmem_addr = mask_phase ? (mask_base + rd_next)
                             : (data_base + (rd_next - n_mask_words));
    end
  end

  always @(posedge clk) begin
    if (reset) begin
      busy <= 0; vec_wr <= 0; r <= 0; c <= 0; real_idx <= 0;
      mask_loaded <= 0; dbuf <= 0; dcnt <= 0; rd_next <= 0; cap_pending <= 0;
    end
    else if (start && !busy) begin
      busy <= 1; vec_wr <= 0; r <= 0; c <= 0; real_idx <= 0;
      mask_loaded <= 0; dbuf <= 0; dcnt <= 0; rd_next <= 0; cap_pending <= 0;
    end
    else if (busy) begin
      // capture a mask word that was read last cycle
      if (cap_pending && cap_idx < n_mask_words) begin
        mask_flat[cap_idx*32 +: 32] <= xmem_q;
        if (cap_idx == n_mask_words - 1) mask_loaded <= 1;
      end
      // data buffer: append (if a data word landed) and consume (if we emit a real vec)
      dbuf <= dbuf_app >> (consume_k*GW);
      dcnt <= next_dcnt;
      // issue the next read
      if (want_read) begin cap_pending <= 1; cap_idx <= rd_next; rd_next <= rd_next + 1'b1; end
      else              cap_pending <= 0;
      // emit one vector and advance the position
      vec_wr <= do_emit;
      vec    <= is_pad ? {WORDW{1'b0}} : asm_vec;
      if (do_emit) begin
        if (!is_pad) real_idx <= real_idx + 1'b1;
        if (c == spad - 1) begin c <= 0; r <= r + 1'b1; end
        else c <= c + 1'b1;
        if (last_pos) busy <= 0;                 // all positions emitted
      end
    end
    else vec_wr <= 0;
  end

endmodule
