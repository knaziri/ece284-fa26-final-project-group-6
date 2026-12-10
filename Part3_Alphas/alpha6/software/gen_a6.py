"""Alpha 6 self-contained stimulus generator.

From one real features[27] layer (8->8 3x3 conv, pad 1, stride 1, 4x4 map) it writes
BOTH the weight-stationary (WS) and the output-stationary (OS) packed, headerless
stimulus for core_tb.v, so both modes run the IDENTICAL layer in one simulation.

  WS (Part 1 dataflow):
    ws_act.txt      36 uncompressed activation vectors (padded 6x6, 8 channels/word)
    ws_weight.txt   9 kij x 8 columns = 72 weight words
    ws_goldpsum.txt 9*36 = 324 psum words (128-bit)        ws_goldout.txt 16 ReLU words
  OS (im2col, rows=positions, cols=channels):
    os_xmem.txt     Mt*K  activation-stream words (K = Cin*9 = 72, Mt = ceil(16/8) = 2)
    os_wmem.txt     Nt*K  weight-stream words      (Nt = ceil(8/8) = 1)
    os_golden.txt   Mt*Nt*8 = 16 ReLU words (128-bit)

Regenerate for another image with:  gen_a6.py --act-npy <img>.npy --weight-npy <w>.npy
"""
import argparse, os, numpy as np

BW, PSUM_BW, PAD, STRIDE, K = 4, 16, 1, 1, 3

def b(v, n):
    return format(int(v) & ((1 << n) - 1), f"0{n}b")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--act-npy", required=True)       # uint8 [8,4,4]
    ap.add_argument("--weight-npy", required=True)    # int8  [8,8,9]
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    act = np.load(a.act_npy).astype(np.int64)
    w = np.load(a.weight_npy).astype(np.int64)        # w[oc][ic][kij]
    Cin, S, _ = act.shape
    Cout = w.shape[0]
    Spad = S + 2 * PAD
    len_nij = Spad * Spad                             # 36
    Sout = (Spad - K) // STRIDE + 1                   # 4
    len_onij = Sout * Sout                            # 16

    a_pad = np.zeros((Cin, Spad, Spad), np.int64)
    a_pad[:, PAD:PAD + S, PAD:PAD + S] = act
    a_flat = a_pad.reshape(Cin, -1)                   # [8, 36]

    # psum[c][nij][kij] and ReLU output per onij (WS golden)
    psum = np.zeros((Cout, len_nij, K * K), np.int64)
    for c in range(Cout):
        for t in range(len_nij):
            for kij in range(K * K):
                psum[c, t, kij] = sum(w[c, r, kij] * a_flat[r, t] for r in range(Cin))
    out = np.zeros((Cout, len_onij), np.int64)
    for o in range(len_onij):
        orow, ocol = o // Sout, o % Sout
        for kij in range(K * K):
            nij = (orow * STRIDE + kij // K) * Spad + (ocol * STRIDE + kij % K)
            out[:, o] += psum[:, nij, kij]
    relu = np.maximum(out, 0)

    os.makedirs(a.out_dir, exist_ok=True)
    p = lambda n: os.path.join(a.out_dir, n)
    hi = range(Cin - 1, -1, -1)
    def lines(path, L):
        open(p(path), "w", newline="\n").write("\n".join(L) + "\n")

    # ---- WS ----
    lines("ws_act.txt", ["".join(b(a_flat[r, t], BW) for r in hi) for t in range(len_nij)])
    lines("ws_weight.txt", ["".join(b(w[c, r, kij], BW) for r in hi)
                            for kij in range(K * K) for c in range(Cout)])
    lines("ws_goldpsum.txt", ["".join(b(psum[c, t, kij], PSUM_BW) for c in range(Cout - 1, -1, -1))
                              for kij in range(K * K) for t in range(len_nij)])
    lines("ws_goldout.txt", ["".join(b(relu[c, o], PSUM_BW) for c in range(Cout - 1, -1, -1))
                             for o in range(len_onij)])

    # ---- OS (im2col: A[P,Kc], W[Kc,Cout]) ----
    P, Kc = len_onij, Cin * K * K
    A = np.zeros((P, Kc), np.int64)
    for o in range(P):
        for kij in range(K * K):
            nij = (o // Sout) * STRIDE * Spad + (o % Sout) * STRIDE + (kij // K) * Spad + (kij % K)
            for ic in range(Cin):
                A[o, ic * K * K + kij] = a_flat[ic, nij]
    W = np.zeros((Kc, Cout), np.int64)
    for ic in range(Cin):
        for kij in range(K * K):
            W[ic * K * K + kij, :] = w[:, ic, kij]
    OUT = np.maximum(A @ W, 0)
    Mt, Nt = (P + 7) // 8, (Cout + 7) // 8
    lines("os_xmem.txt", ["".join(b(A[pt * 8 + r, k] if pt * 8 + r < P else 0, BW) for r in range(7, -1, -1))
                          for pt in range(Mt) for k in range(Kc)])
    lines("os_wmem.txt", ["".join(b(W[k, nt * 8 + c] if nt * 8 + c < Cout else 0, BW) for c in range(7, -1, -1))
                          for nt in range(Nt) for k in range(Kc)])
    lines("os_golden.txt", ["".join(b(OUT[pt * 8 + r, nt * 8 + c] if (pt * 8 + r < P and nt * 8 + c < Cout) else 0, PSUM_BW)
                                    for c in range(7, -1, -1))
                            for pt in range(Mt) for nt in range(Nt) for r in range(8)])
    print(f"WS: ws_act(36) ws_weight(72) ws_goldpsum(324) ws_goldout(16) | "
          f"OS: os_xmem({Mt*Kc}) os_wmem({Nt*Kc}) os_golden({Mt*Nt*8})  (P={P} K={Kc} Mt={Mt} Nt={Nt})")

if __name__ == "__main__":
    main()
