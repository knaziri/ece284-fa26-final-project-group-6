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

    # ---- compressed mask + data streams -------------------------------------------------
    masks = np.zeros(len_nij, dtype=np.int64)              # NG-bit mask per vector
    groups = []                                           # non-zero group values, in (v, g) order
    for t in range(len_nij):
        m = 0
        for gq in range(NG):
            gval = (vec_int[t] >> (GW*gq)) & ((1 << GW) - 1)
            if gval != 0:
                m |= (1 << gq)
                groups.append(gval)
        masks[t] = m

    mask_words = (len_nij + P - 1)//P
    mwords = [0]*mask_words
    for t in range(len_nij):
        mwords[t//P] |= int(masks[t]) << (NG*(t % P))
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
        f.write(f"`define A5_MASK_BASE  {args.mask_base}\n")
        f.write(f"`define A5_DATA_BASE  {args.data_base}\n")
        f.write(f"`define A5_MASK_WORDS {mask_words}\n")
        f.write(f"`define A5_DATA_WORDS {data_words}\n")

    # ---- memory / sparsity stats -------------------------------------------------------
    uncompressed_bits = len_nij * WORDW
    ideal_bits = len_nij * NG + n_groups * GW          # tight: masks + non-zero groups
    stored_words = mask_words + data_words             # 32-bit SRAM words actually used
    stored_bits = stored_words * WORDW
    group_zero_frac = 1.0 - n_groups / (len_nij * NG)
    stats = {
        "grp": grp, "NG": NG, "GW": GW, "len_nij": len_nij, "n_groups_nonzero": n_groups,
        "group_zero_frac": group_zero_frac,
        "uncompressed_words": len_nij, "uncompressed_bits": uncompressed_bits,
        "compressed_words": stored_words, "compressed_bits": stored_bits,
        "ideal_bits": ideal_bits,
        "mask_words": mask_words, "data_words": data_words,
        "word_saving": 1.0 - stored_words/len_nij,
        "bit_saving_stored": 1.0 - stored_bits/uncompressed_bits,
    }
    json.dump(stats, open(p("a5_stats.json"), "w"), indent=2)
    print(f"grp={grp} NG={NG} nij={len_nij} non-zero groups={n_groups}/{len_nij*NG} "
          f"(group-zero {group_zero_frac*100:.1f}%)")
    print(f"activation memory: {len_nij} words ({uncompressed_bits} b) -> "
          f"{stored_words} words ({stored_bits} b)  [{stats['word_saving']*100:.0f}% fewer words, "
          f"{stats['bit_saving_stored']*100:.0f}% fewer bits]")
    print(f"wrote stimulus, compressed streams, golden, a5_cfg.vh, a5_stats.json to {os.path.abspath(args.out_dir)}")


if __name__ == "__main__":
    main()
