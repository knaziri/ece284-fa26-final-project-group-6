"""Alpha 5 - fine-grained compressed-activation stimulus/golden generator (NumPy only).

Given the 8x8 squeezed layer features[27] (8-channel input, 3x3, pad 1, stride 1 -> 36
padded activation vectors), this writes:

  * the uncompressed activation + weights + exact integer-conv golden that core_tb.v
    and core_a5_tb.v check against (bit-exact), and
  * the COMPRESSED activation representation the Alpha 5 hardware decompressor reads:
    each spatial vector keeps only its non-zero `grp`-channel groups, addressed by a
    small per-vector non-zero-group bitmap. grp=2 == the professor's "two vertically
    adjacent entries". Two word-aligned streams:
        mask_tile0.txt :  NG=8/grp bits per vector, packed P=32/NG per 32-bit word
        data_tile0.txt :  GW=grp*4 bits per non-zero group, packed Q=32/GW per word

Packing matches act_decompressor.v exactly (channel r at activation bits [4r+3:4r];
group g = channels [grp*g .. grp*g+grp-1] at bits [GW*g +: GW]).

Real data (from dump_acts.py):  python gen_fine.py --act-npy act_img0.npy --weight-npy weight.npy
Synthetic bring-up:             python gen_fine.py --synthetic --seed 1 --zero-frac 0.6
"""
import argparse
import json
import os

import numpy as np

BW, ABIT, PSUM_BW = 4, 4, 16
ROW = COL = 8
K, PAD, STRIDE = 3, 1, 1


def to_bin(value, bits):
    value = int(value)
    assert -(1 << (bits - 1)) <= value < (1 << bits), f"{value} does not fit in {bits} bits"
    return format(value & ((1 << bits) - 1), f"0{bits}b")


def write_file(path, header, lines):
    assert all(" " not in h for h in header)
    with open(path, "w", newline="\n") as f:
        for h in header:
            f.write(h + "\n")
        for ln in lines:
            f.write(ln + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--act-npy", help="uint8 [8,4,4] integer activations from dump_acts.py")
    ap.add_argument("--weight-npy", help="int8 [8,8,9] integer weights from dump_acts.py")
    ap.add_argument("--synthetic", action="store_true", help="make random data instead")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--zero-frac", type=float, default=0.6, help="synthetic group-zero fraction")
    ap.add_argument("--grp", type=int, default=2, help="channels per group (must divide 8)")
    ap.add_argument("--mask-base", type=int, default=0)
    ap.add_argument("--data-base", type=int, default=64)
    ap.add_argument("--out-dir", default="../hardware/sim")
    ap.add_argument("--pack", action="store_true",
                    help="also write headerless mask.txt/data.txt/weight.txt/golden_psum.txt/"
                         "golden_out.txt for the self-contained core_tb.v ($readmemb)")
    args = ap.parse_args()

    grp = args.grp
    assert ROW % grp == 0, "grp must divide row (8)"
    NG = ROW // grp            # groups per vector
    GW = grp * BW              # bits per group
    WORDW = ROW * BW           # 32
    P = WORDW // NG            # masks per 32-bit word
    Q = WORDW // GW            # groups per 32-bit word

    rng = np.random.default_rng(args.seed)
    if args.synthetic:
        a = rng.integers(0, 16, size=(ROW, 4, 4)).astype(np.int64)
        # force whole grp-channel groups to zero at the requested rate (per position & group)
        for i in range(4):
            for j in range(4):
                for gq in range(NG):
                    if rng.random() < args.zero_frac:
                        a[grp*gq:grp*(gq+1), i, j] = 0
        w = rng.integers(-7, 8, size=(COL, ROW, K*K)).astype(np.int64)
    else:
        assert args.act_npy and args.weight_npy, "give --act-npy and --weight-npy (or --synthetic)"
        a = np.load(args.act_npy).astype(np.int64)
        w = np.load(args.weight_npy).astype(np.int64)
        assert a.shape == (ROW, 4, 4) and w.shape == (COL, ROW, K*K)
    assert a.min() >= 0 and a.max() <= 15 and w.min() >= -7 and w.max() <= 7

    # ---- padded activation map a_pad[row, nij] (6x6 = 36) ------------------------------
    Spad = 4 + 2*PAD
    len_nij = Spad*Spad
    a_pad = np.zeros((ROW, Spad, Spad), dtype=np.int64)
    a_pad[:, PAD:PAD+4, PAD:PAD+4] = a
    a_pad = a_pad.reshape(ROW, len_nij)                     # [8, 36]

    # ---- exact integer conv + ReLU golden ----------------------------------------------
    Sout = (Spad - K)//STRIDE + 1
    len_onij = Sout*Sout
    psum = np.zeros((COL, len_nij, K*K), dtype=np.int64)
    for kij in range(K*K):
        psum[:, :, kij] = w[:, :, kij] @ a_pad             # [col, nij]
    out = np.zeros((COL, len_onij), dtype=np.int64)
    acc_addr = []
    for o in range(len_onij):
        addrs = []
        for kij in range(K*K):
            nij = (o//Sout)*STRIDE*Spad + (o % Sout)*STRIDE + (kij//K)*Spad + kij % K
            out[:, o] += psum[:, nij, kij]
            addrs.append(kij*len_nij + nij)
        acc_addr.append(addrs)
    out_relu = np.maximum(out, 0)
    assert np.abs(psum).max() < (1 << (PSUM_BW-1)) and np.abs(out).max() < (1 << (PSUM_BW-1))

    os.makedirs(args.out_dir, exist_ok=True)
    p = lambda n: os.path.join(args.out_dir, n)
    hdr = ["#alpha5#", "#alpha5#", "#alpha5#"]
    hi_lo = range(ROW-1, -1, -1)

    # ---- uncompressed activation (golden feed + act_decomp=0 regression) ----------------
    vec_int = [sum(int(a_pad[r, t]) << (BW*r) for r in range(ROW)) for t in range(len_nij)]
    write_file(p("activation_tile0.txt"), hdr, [to_bin(vec_int[t], WORDW) for t in range(len_nij)])

    # ---- compressed mask + data streams (REAL positions only; padding is not stored) ----
    # The padded border is regenerated by the decompressor from (r,c); only the real
    # (Spad-2*pad)^2 interior positions get a mask + data, in row-major order.
    real_nij = [t for t in range(len_nij)
                if PAD <= t // Spad < Spad - PAD and PAD <= t % Spad < Spad - PAD]
    n_real = len(real_nij)                                # 16 for features[27]
    masks_real = []                                       # NG-bit mask per REAL position
    groups = []                                           # non-zero group values, in (pos, g) order
    for t in real_nij:
        m = 0
        for gq in range(NG):
            gval = (vec_int[t] >> (GW*gq)) & ((1 << GW) - 1)
            if gval != 0:
                m |= (1 << gq)
                groups.append(gval)
        masks_real.append(m)

    mask_words = (n_real + P - 1)//P
    mwords = [0]*mask_words
    for i, m in enumerate(masks_real):                    # real-index i -> bit i*NG of the stream
        mwords[i//P] |= int(m) << (NG*(i % P))
    data_words = (len(groups) + Q - 1)//Q
    dwords = [0]*max(data_words, 1)
    for idx, gval in enumerate(groups):
        dwords[idx//Q] |= int(gval) << (GW*(idx % Q))

    write_file(p("mask_tile0.txt"), hdr, [to_bin(wd, WORDW) for wd in mwords])
    write_file(p("data_tile0.txt"), hdr, [to_bin(wd, WORDW) for wd in dwords] if data_words else [to_bin(0, WORDW)])

    # ---- weights per kij ---------------------------------------------------------------
    for kij in range(K*K):
        write_file(p(f"weight_itile0_otile0_kij{kij}.txt"), hdr,
                   ["".join(to_bin(w[c, r, kij], BW) for r in hi_lo) for c in range(COL)])

    # ---- golden psum / out / acc_add ---------------------------------------------------
    write_file(p("psum.txt"), hdr,
               ["".join(to_bin(psum[c, t, kij], PSUM_BW) for c in hi_lo)
                for kij in range(K*K) for t in range(len_nij)])
    write_file(p("out.txt"), hdr,
               ["".join(to_bin(out_relu[c, o], PSUM_BW) for c in hi_lo) for o in range(len_onij)])
    with open(p("acc_add.txt"), "w", newline="\n") as f:
        for addrs in acc_addr:
            for ad in addrs:
                f.write(to_bin(ad, 11) + "\n")

    # ---- Alpha 5 config for the testbench ----------------------------------------------
    n_groups = len(groups)
    with open(p("a5_cfg.vh"), "w", newline="\n") as f:
        f.write("// generated by gen_fine.py - do not edit\n")
        f.write(f"`define A5_GRP        {grp}\n")
        f.write(f"`define A5_NVEC       {len_nij}\n")
        f.write(f"`define A5_SPAD       {Spad}\n")
        f.write(f"`define A5_PAD        {PAD}\n")
        f.write(f"`define A5_NREAL      {n_real}\n")
        f.write(f"`define A5_MASK_BASE  {args.mask_base}\n")
        f.write(f"`define A5_DATA_BASE  {args.data_base}\n")
        f.write(f"`define A5_MASK_WORDS {mask_words}\n")
        f.write(f"`define A5_DATA_WORDS {data_words}\n")

    # ---- memory / sparsity stats -------------------------------------------------------
    # Baselines: vanilla stores all len_nij vectors (incl. the zero padding border);
    # a real design stores only the n_real interior vectors (padding from address logic);
    # Alpha 2 already reads only the non-zero vectors (= n_real on this ReLU'd layer).
    stored_words = mask_words + data_words             # 32-bit SRAM words Alpha 5 stores/reads
    real_groups_total = n_real * NG
    real_group_zero_frac = 1.0 - n_groups / real_groups_total   # over the 16 real positions only
    stats = {
        "grp": grp, "NG": NG, "GW": GW, "len_nij": len_nij, "n_real": n_real,
        "n_groups_nonzero": n_groups, "real_groups_total": real_groups_total,
        "real_group_zero_frac": real_group_zero_frac,
        "vanilla_words": len_nij, "paddingfree_words": n_real, "alpha2_read_words": n_real,
        "compressed_words": stored_words, "mask_words": mask_words, "data_words": data_words,
        "save_vs_vanilla": 1.0 - stored_words/len_nij,
        "save_vs_paddingfree": 1.0 - stored_words/n_real,
        "save_vs_alpha2": 1.0 - stored_words/n_real,
    }
    json.dump(stats, open(p("a5_stats.json"), "w"), indent=2)

    # ---- headerless packed files for the self-contained core_tb.v ($readmemb) ----------
    if args.pack:
        def packed(name, lines):
            with open(p(name), "w", newline="\n") as f:
                for ln in lines:
                    f.write(ln + "\n")
        packed("mask.txt", [to_bin(wd, WORDW) for wd in mwords])
        packed("data.txt", [to_bin(wd, WORDW) for wd in dwords] if data_words else [to_bin(0, WORDW)])
        packed("weight.txt", ["".join(to_bin(w[c, r, kij], BW) for r in hi_lo)
                              for kij in range(K*K) for c in range(COL)])      # 9*8 = 72 lines
        packed("golden_psum.txt", ["".join(to_bin(psum[c, t, kij], PSUM_BW) for c in hi_lo)
                                   for kij in range(K*K) for t in range(len_nij)])
        packed("golden_out.txt", ["".join(to_bin(out_relu[c, o], PSUM_BW) for c in hi_lo)
                                  for o in range(len_onij)])
        print(f"packed mask.txt ({mask_words}) data.txt ({max(data_words,1)}) weight.txt (72) "
              f"golden_psum.txt ({K*K*len_nij}) golden_out.txt ({len_onij}); "
              f"MASK_WORDS={mask_words} DATA_WORDS={data_words}")
    print(f"grp={grp} NG={NG}  real positions={n_real}  non-zero groups={n_groups}/{real_groups_total} "
          f"(real group-zero {real_group_zero_frac*100:.1f}%)")
    print(f"activation words: vanilla {len_nij} | padding-free {n_real} | Alpha2-reads {n_real} | "
          f"Alpha5 {stored_words} ({mask_words} mask + {data_words} data)  "
          f"[vs vanilla {stats['save_vs_vanilla']*100:+.0f}%, vs padding-free {stats['save_vs_paddingfree']*100:+.0f}%]")
    print(f"wrote stimulus, compressed streams, golden, a5_cfg.vh, a5_stats.json to {os.path.abspath(args.out_dir)}")


if __name__ == "__main__":
    main()
