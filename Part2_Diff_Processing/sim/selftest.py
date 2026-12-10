"""
Self-test for the Part 2 reference model and the generated files in this folder.

  1. Model vs PyTorch: the integer model's W x Xi must equal torch conv2d (float64) exactly,
     so the conv convention (kij order, padding, channel order) matches the Part 1 PyTorch model.
  2. Identities: X0 = 16*high + low, Y0 = 16*acc_high + acc_low, Yi = Y0 + dYi.
  3. Round trip: decode every generated text file back and compare with the model.

Run after gen_files.py, from this folder (Part2_Diff_Processing/sim):
    python gen_files.py
    python selftest.py             # should end with ALL PASS
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import ref_model as rm
from gen_files import DEFAULT_BATCH, DEFAULT_OUT, DEFAULT_WEIGHT_DIR, act_rows, file_stem

fails = 0


def check(cond: bool, msg: str):
    global fails
    print(("  PASS  " if cond else "  FAIL  ") + msg)
    fails += 0 if cond else 1


def read_words(path: Path, bits: int, lanes: int, signed: bool = True) -> np.ndarray:
    tokens = path.read_text().split()[3:]          # same as core_tb: skip three %s tokens
    rows = []
    for t in tokens:
        assert len(t) == bits * lanes, f"{path.name}: word length {len(t)} != {bits * lanes}"
        vals = []
        for lane in range(lanes):
            v = int(t[len(t) - bits * (lane + 1): len(t) - bits * lane], 2)
            if signed and v >= 1 << (bits - 1):
                v -= 1 << bits
            vals.append(v)
        rows.append(vals)
    return np.array(rows, dtype=np.int64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch-dir", default=str(DEFAULT_BATCH), help="folder with X0..X3.txt")
    ap.add_argument("--weight-dir", default=str(DEFAULT_WEIGHT_DIR), help="folder with weight_kij{0..8}.txt")
    ap.add_argument("--out", default=str(DEFAULT_OUT), help="folder with the files written by gen_files.py")
    args = ap.parse_args()

    out = Path(args.out)
    summary = json.loads((out / "summary.json").read_text())
    p, k, psum_bw, out_bw = summary["padding"], summary["k"], summary["psum_bw"], summary["out_bw"]

    frames = rm.load_frames(args.batch_dir)
    w = rm.load_weights_kij_files(args.weight_dir)
    r = rm.run(frames, w, padding=p, k=k)

    print("[1] model vs torch.nn.functional.conv2d")
    try:
        import torch
        import torch.nn.functional as F
        wt = torch.tensor(w, dtype=torch.float64)
        for i in range(rm.FRAMES):
            xt = torch.tensor(frames[i], dtype=torch.float64)[None]
            yt = F.conv2d(xt, wt, padding=p)[0].numpy()             # [oc, Ho, Wo]
            yt = np.rint(yt).astype(np.int64).reshape(rm.COL, -1).T  # [onij, oc]
            check(np.array_equal(yt, r["ref"][i]), f"W x X{i}: integer model == torch conv2d")
    except ImportError:
        print("  SKIP  torch not installed")

    print("[2] identities")
    check(np.array_equal(16 * r["acts"]["x0_hi"] + r["acts"]["x0_lo"], frames[0]), "X0 == 16*high + low")
    check(np.array_equal(r["y"][0], r["ref"][0]), "Y0 (two nibble passes) == W x X0 (8-bit)")
    for i in (1, 2, 3):
        check(np.array_equal(r["y"][i], r["y"][0] + r["dy"][i]), f"Y{i} == Y0 + dY{i}")
        if not r["delta_sat"][i].any() and k == 0:
            check(np.array_equal(r["y"][i], r["ref"][i]), f"Y{i} == W x X{i} (no saturation -> exact)")

    print("[3] file round trip")
    for name in rm.PASS_ORDER:
        signed = rm.PASS_MODE[name] == 1
        fn = f"{file_stem(name)}.txt"
        got = read_words(out / fn, 4, rm.C, signed=signed)
        check(np.array_equal(got, act_rows(rm.pad(r["acts"][name], p))), fn)
    for name, x in r["conv_acts"].items():
        fn = f"{file_stem(name)}.txt"
        got = read_words(out / fn, 4, rm.C, signed=False)
        check(np.array_equal(got, act_rows(rm.pad(x, p))), f"{fn} (conventional pass)")
    for i in range(rm.FRAMES):
        check(np.array_equal(read_words(out / f"y{i}.txt", out_bw, rm.COL), r["y"][i]), f"y{i}.txt")

    # psum_<pass>.txt: 9 kij blocks of nij lines each
    P = {n: read_words(out / f"psum_{file_stem(n)}.txt", psum_bw, rm.COL).reshape(rm.KIJ, -1, rm.COL)
         for n in rm.PASS_ORDER}
    for n in rm.PASS_ORDER:
        check(np.array_equal(P[n], r["psums"][n]), f"psum_{file_stem(n)}.txt (9 kij blocks)")
    # SFU replay from the psum files alone must give the expected outputs in y0..y3.txt
    acc = {n: rm.sfu_accumulate(P[n], r["nmap"]) for n in rm.PASS_ORDER}
    y0 = (acc["x0_hi"] << 4) + acc["x0_lo"]
    check(np.array_equal(y0, read_words(out / "y0.txt", out_bw, rm.COL)), "SFU replay from psum files -> y0.txt")
    for i in (1, 2, 3):
        check(np.array_equal(y0 + (acc[f"dx{i}"] << k), read_words(out / f"y{i}.txt", out_bw, rm.COL)),
              f"SFU replay from psum files -> y{i}.txt")

    print(f"\n{'ALL PASS' if fails == 0 else f'{fails} FAILED'}")
    raise SystemExit(1 if fails else 0)


if __name__ == "__main__":
    main()
