"""Alpha 4 - channel-tiling stimulus/golden generator for core_tiled_tb.v.

Generates a 3x3, stride-1, pad-1 convolution of arbitrary input/output channel
counts and tiles it onto the fixed 8x8 weight-stationary array, reusing the
Part 1 spatial scheme (len_nij, acc_add mapping) unchanged. Only the channel
dimension is tiled:

    Ti = ceil(Cin / 8)   input-channel tiles  (summed in the SFU accumulator)
    To = ceil(Cout / 8)  output-channel tiles (one array weight-reload each)

The hardware RTL is NOT modified. Tiling is pure control sequencing in the
testbench plus this golden. Partial sums from the Ti input tiles are folded
into a running PMEM accumulator, so PMEM use is bounded regardless of Cin.

Everything is exact integer arithmetic (4-bit signed weights, 4-bit unsigned
activations, 16-bit signed psum), so the hardware result must match bit-for-bit.

Run from alpha4/software/:
    python gen_tiled.py --cin 16 --cout 16 --size 4 --seed 1
writes the stimulus, golden and tiling_cfg.vh into ../hardware/sim/ by default.
"""
import argparse
import os
import random

W_BIT, ACT_BIT, PSUM_BW = 4, 4, 16
ARRAY = 8
K = 3          # 3x3 kernel
# Header tokens MUST be space-free: core_tb-style loaders skip them with three
# %s reads, which are whitespace-delimited (a space would desync every data read).
HEADER = ["#r7[msb-lsb],r6,...,r0,one_word_per_line#", "#................#", "#................#"]


def to_bin(value, bits):
    value = int(value)
    assert -(1 << (bits - 1)) <= value < (1 << bits), f"{value} does not fit in {bits} bits"
    return format(value & ((1 << bits) - 1), f"0{bits}b")


def write_file(path, header, lines):
    with open(path, "w", newline="\n") as f:
        for h in header:
            f.write(h + "\n")
        for ln in lines:
            f.write(ln + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cin", type=int, default=16)
    ap.add_argument("--cout", type=int, default=16)
    ap.add_argument("--size", type=int, default=4, help="input H=W (output is the same with pad=1,k=3,stride=1)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--act-npy", default=None,
                    help="real int activations [Cin,S,S] (e.g. dump_layer29.py); overrides random")
    ap.add_argument("--weight-npy", default=None,
                    help="real int weights [Cout,Cin,9] (e.g. dump_layer29.py); overrides random")
    ap.add_argument("--out-dir", default="../hardware/sim")
    ap.add_argument("--pack", action="store_true",
                    help="also write packed activation.txt/weight.txt/golden.txt (headerless, for $readmemb) "
                         "used by the self-contained core_tb.v")
    args = ap.parse_args()
    real = bool(args.act_npy or args.weight_npy)
    if real:
        assert args.act_npy and args.weight_npy, "give both --act-npy and --weight-npy"

    rng = random.Random(args.seed)
    Cin, Cout, S = args.cin, args.cout, args.size
    pad, stride = 1, 1
    Ti, To = (Cin + ARRAY - 1) // ARRAY, (Cout + ARRAY - 1) // ARRAY
    Cin_p, Cout_p = Ti * ARRAY, To * ARRAY            # channel counts padded to a multiple of 8

    Spad = S + 2 * pad
    len_nij = Spad * Spad
    Sout = (Spad - K) // stride + 1                   # == S
    len_onij = Sout * Sout

    # ---- integer weights / activations (padded channels are exact zeros) ----
    # W[co][ci][kij], kij = ky*K + kx ; X[ci][r][c] unsigned 4-bit, zero-padded border.
    # Real mode loads a true layer (e.g. VGG16 features[29], 8->512) from .npy; otherwise random.
    W = [[[0] * (K * K) for _ in range(Cin_p)] for _ in range(Cout_p)]
    Xpad = [[[0] * Spad for _ in range(Spad)] for _ in range(Cin_p)]
    if real:
        import numpy as np
        w_np = np.load(args.weight_npy); a_np = np.load(args.act_npy)
        assert w_np.shape == (Cout, Cin, K * K), f"weight shape {w_np.shape} != {(Cout, Cin, K*K)}"
        assert a_np.shape == (Cin, S, S), f"act shape {a_np.shape} != {(Cin, S, S)}"
        for co in range(Cout):
            for ci in range(Cin):
                for kk in range(K * K):
                    W[co][ci][kk] = int(w_np[co, ci, kk])
        for ci in range(Cin):
            for r in range(S):
                for c in range(S):
                    Xpad[ci][r + pad][c + pad] = int(a_np[ci, r, c])
    else:
        for co in range(Cout):
            for ci in range(Cin):
                for kk in range(K * K):
                    W[co][ci][kk] = rng.randint(-7, 7)
        for ci in range(Cin):
            for r in range(S):
                for c in range(S):
                    Xpad[ci][r + pad][c + pad] = rng.randint(0, 15)

    # ---- exact integer convolution + ReLU golden -------------------------------------
    # raw[co][onij] = sum over ci, ky, kx of W * Xpad ;  out = relu(raw)
    raw = [[0] * len_onij for _ in range(Cout_p)]
    for co in range(Cout):
        for orow in range(Sout):
            for ocol in range(Sout):
                acc = 0
                for ci in range(Cin):
                    for ky in range(K):
                        for kx in range(K):
                            acc += W[co][ci][ky * K + kx] * Xpad[ci][orow * stride + ky][ocol * stride + kx]
                raw[co][orow * Sout + ocol] = acc
    out = [[max(0, v) for v in row] for row in raw]

    # width safety: the 16-bit signed PMEM accumulator must hold the cross-tile sum
    mx = max((abs(v) for row in raw for v in row), default=0)
    lim = 1 << (PSUM_BW - 1)
    print(f"Cin={Cin}(Ti={Ti}) Cout={Cout}(To={To}) size={S} | len_nij={len_nij} len_onij={len_onij}")
    print(f"max |accumulated| = {mx}  (signed {PSUM_BW}-bit limit {lim})")
    assert mx < lim, (f"accumulated value {mx} overflows signed {PSUM_BW}-bit psum; "
                      f"reduce Cin/Ti or widen psum_bw for a bit-exact run")

    # ---- acc_add scratch-address mapping (identical to Part 1 gen_stimulus) -----------
    # scratch psum SRAM holds the current input tile's psums at kij*len_nij + nij.
    acc_addr = []
    for onij in range(len_onij):
        orow, ocol = onij // Sout, onij % Sout
        addrs = []
        for kij in range(K * K):
            ky, kx = kij // K, kij % K
            nij = (orow * stride + ky) * Spad + (ocol * stride + kx)
            addrs.append(kij * len_nij + nij)
        acc_addr.append(addrs)

    os.makedirs(args.out_dir, exist_ok=True)
    p = lambda name: os.path.join(args.out_dir, name)
    hi_to_lo = range(ARRAY - 1, -1, -1)

    # ---- activations, one file per input tile (8 channels = 8 array rows) -------------
    # Xpad flattened row-major over the padded map, matching the Part 1 nij ordering.
    for it in range(Ti):
        lines = []
        for t in range(len_nij):
            pr, pc = t // Spad, t % Spad
            lines.append("".join(to_bin(Xpad[it * ARRAY + r][pr][pc], ACT_BIT) for r in hi_to_lo))
        write_file(p(f"act_it{it}.txt"), HEADER, lines)

    # ---- weights, one file per (output tile, input tile, kij) -------------------------
    # line c = array column = output channel ot*8+c; bits r = array row = input channel it*8+r
    for ot in range(To):
        for it in range(Ti):
            for kij in range(K * K):
                lines = ["".join(to_bin(W[ot * ARRAY + c][it * ARRAY + r][kij], W_BIT) for r in hi_to_lo)
                         for c in range(ARRAY)]
                write_file(p(f"weight_ot{ot}_it{it}_kij{kij}.txt"), HEADER, lines)

    # ---- golden: raw accumulator (pre-ReLU) and output (post-ReLU) per output tile ----
    for ot in range(To):
        write_file(p(f"acc_ot{ot}.txt"), HEADER,
                   ["".join(to_bin(raw[ot * ARRAY + c][o], PSUM_BW) for c in hi_to_lo) for o in range(len_onij)])
        write_file(p(f"out_ot{ot}.txt"), HEADER,
                   ["".join(to_bin(out[ot * ARRAY + c][o], PSUM_BW) for c in hi_to_lo) for o in range(len_onij)])

    # ---- acc_add.txt : 9 scratch addresses per output pixel (read with %11b, no header)
    with open(p("acc_add.txt"), "w", newline="\n") as f:
        for addrs in acc_addr:
            for a in addrs:
                f.write(to_bin(a, 11) + "\n")

    # ---- tiling_cfg.vh : parameters the testbench includes ----------------------------
    with open(p("tiling_cfg.vh"), "w", newline="\n") as f:
        f.write("// generated by gen_tiled.py - do not edit\n")
        f.write(f"`define TILE_TO      {To}\n")
        f.write(f"`define TILE_TI      {Ti}\n")
        f.write(f"`define TILE_LEN_NIJ {len_nij}\n")
        f.write(f"`define TILE_LEN_ONIJ {len_onij}\n")
        f.write(f"`define TILE_CIN     {Cin}\n")
        f.write(f"`define TILE_COUT    {Cout}\n")
        f.write(f"`define TILE_SIZE    {S}\n")

    print(f"wrote act_it0..{Ti-1}, weight_ot*_it*_kij0..8, acc_ot*, out_ot*, acc_add.txt, tiling_cfg.vh "
          f"to {os.path.abspath(args.out_dir)}")

    # ---- packed, headerless files for the self-contained core_tb.v ($readmemb) --------
    # activation.txt : Ti*len_nij words (input tile it, position t at it*len_nij+t)
    # weight.txt     : To*Ti*9*8 words  (word ((ot*Ti+it)*9+kij)*8 + c)
    # golden.txt     : To*len_onij post-ReLU words (word ot*len_onij + o)
    # The testbench recomputes the 9 scratch addresses per pixel itself, so acc_add is not needed.
    if args.pack:
        with open(p("activation.txt"), "w", newline="\n") as f:
            for it in range(Ti):
                for t in range(len_nij):
                    pr, pc = t // Spad, t % Spad
                    f.write("".join(to_bin(Xpad[it * ARRAY + r][pr][pc], ACT_BIT) for r in hi_to_lo) + "\n")
        # weights are written row-packed, one line per column c (same bit order as the per-file format)
        with open(p("weight.txt"), "w", newline="\n") as f:
            for ot in range(To):
                for it in range(Ti):
                    for kij in range(K * K):
                        for c in range(ARRAY):
                            f.write("".join(to_bin(W[ot * ARRAY + c][it * ARRAY + r][kij], W_BIT)
                                            for r in hi_to_lo) + "\n")
        with open(p("golden.txt"), "w", newline="\n") as f:
            for ot in range(To):
                for o in range(len_onij):
                    f.write("".join(to_bin(out[ot * ARRAY + c][o], PSUM_BW) for c in hi_to_lo) + "\n")
        with open(p("golden_raw.txt"), "w", newline="\n") as f:   # pre-ReLU accumulator
            for ot in range(To):
                for o in range(len_onij):
                    f.write("".join(to_bin(raw[ot * ARRAY + c][o], PSUM_BW) for c in hi_to_lo) + "\n")
        print(f"packed activation.txt ({Ti*len_nij}), weight.txt ({To*Ti*K*K*ARRAY}), "
              f"golden.txt + golden_raw.txt ({To*len_onij} each) to {os.path.abspath(args.out_dir)}")


if __name__ == "__main__":
    main()
