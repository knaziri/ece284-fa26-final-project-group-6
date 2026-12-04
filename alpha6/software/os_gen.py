"""Alpha 6 OS stimulus + golden generator.

Takes integer activations [Cin,H,W] (0..15) and weights [Cout,Cin,9] (-7..7) and
produces the output-stationary matmul stimulus for os_core_tb.v:

  im2col:  A[P, K]  (P = output positions, K = Cin*9)
           W[K, Cout]
           OUT[P, Cout] = A @ W   (exact int),  ReLU(OUT)

Tiling: rows (positions) and columns (channels) by 8. Files (binary, MSB=lane7):
  <out>/xmem.txt   Mtiles*K  words of 8 positions  (lane r = A[pt*8+r, k])
  <out>/wmem.txt   Ntiles*K  words of 8 channels   (lane c = W[k, nt*8+c], 4b two's-c)
  <out>/golden.txt (Mtiles*Ntiles*8) 128-bit words = ReLU(OUT) per position, 8 chans
  <out>/meta.txt   "P Cout Cin K Mtiles Ntiles Hout Wout"
Uses the same nij receptive-field index as software/dump_acts.py.
"""
import argparse, os, numpy as np

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--act-npy", required=True)
    ap.add_argument("--weight-npy", required=True)
    ap.add_argument("--pad", type=int, default=1)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    a = np.load(args.act_npy).astype(np.int64)          # [Cin,H,W] 0..15
    w = np.load(args.weight_npy).astype(np.int64)       # [Cout,Cin,9] -7..7
    Cin, H, Wd = a.shape
    Cout = w.shape[0]
    assert w.shape[1] == Cin and w.shape[2] == 9
    pad, stride = args.pad, args.stride
    Spad = H + 2*pad
    Hout = (H + 2*pad - 3)//stride + 1
    Wout = (Wd + 2*pad - 3)//stride + 1
    P = Hout*Wout
    K = Cin*9

    a_pad = np.zeros((Cin, Spad, Spad), np.int64)
    a_pad[:, pad:pad+H, pad:pad+Wd] = a
    a_flat = a_pad.reshape(Cin, -1)                      # [Cin, Spad*Spad]

    A = np.zeros((P, K), np.int64)
    for o in range(P):
        for kij in range(9):
            nij = (o//Wout)*stride*Spad + (o%Wout)*stride + (kij//3)*Spad + (kij%3)
            for ic in range(Cin):
                A[o, ic*9+kij] = a_flat[ic, nij]
    W = np.zeros((K, Cout), np.int64)
    for ic in range(Cin):
        for kij in range(9):
            W[ic*9+kij, :] = w[:, ic, kij]
    OUT = A @ W
    RELU = np.maximum(OUT, 0)

    Mt = (P + 7)//8
    Nt = (Cout + 7)//8
    os.makedirs(args.out_dir, exist_ok=True)

    def w32(lanes):      # 8 values (4b each), lane l in bits [4l+3:4l]
        word = 0
        for l in range(8):
            word |= (int(lanes[l]) & 0xF) << (4*l)
        return format(word, "032b")

    with open(os.path.join(args.out_dir, "xmem.txt"), "w") as f:
        for pt in range(Mt):
            for k in range(K):
                lanes = [A[pt*8+r, k] if pt*8+r < P else 0 for r in range(8)]
                f.write(w32(lanes) + "\n")
    with open(os.path.join(args.out_dir, "wmem.txt"), "w") as f:
        for nt in range(Nt):
            for k in range(K):
                lanes = [W[k, nt*8+c] if nt*8+c < Cout else 0 for c in range(8)]
                f.write(w32(lanes) + "\n")
    with open(os.path.join(args.out_dir, "golden.txt"), "w") as f:
        for pt in range(Mt):
            for nt in range(Nt):
                for r in range(8):
                    word = 0
                    for c in range(8):
                        v = RELU[pt*8+r, nt*8+c] if (pt*8+r < P and nt*8+c < Cout) else 0
                        word |= (int(v) & 0xFFFF) << (16*c)
                    f.write(format(word, "0128b") + "\n")
    with open(os.path.join(args.out_dir, "meta.txt"), "w") as f:
        f.write(f"{P} {Cout} {Cin} {K} {Mt} {Nt} {Hout} {Wout}\n")

    print(f"P={P} Cout={Cout} Cin={Cin} K={K} Mtiles={Mt} Ntiles={Nt} "
          f"-> {args.out_dir}  (OUT range {int(OUT.min())}..{int(OUT.max())})")

if __name__ == "__main__":
    main()
