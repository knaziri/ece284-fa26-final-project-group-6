"""
Generate the Part 2 stimulus and expected-output files from X0..X3 and the weights, using ref_model.

Usage (from this folder, Part2_Diff_Processing/sim):
    python gen_files.py            # reads X0.txt..X3.txt and weight_kij0.txt..weight_kij8.txt here,
                                   # rewrites the text files below in place
    python selftest.py             # checks the model against PyTorch conv2d and reads every file back

Inputs (not rewritten):
    X0.txt .. X3.txt               provided frames, [8, 16, 16], unsigned 8-bit, one value per line
    weight_kij0.txt .. kij8.txt    Part 1 weights, one file per kernel position

Outputs (all read by ../verilog/core_tb.v, except summary.json):
    x0_high.txt, x0_low.txt        X0 split into two unsigned 4-bit nibbles
    dx1.txt, dx2.txt, dx3.txt      dXi = Xi - X0, signed 4-bit (saturated to [-8, 7])
    x1_high.txt .. x3_low.txt      X1..X3 nibbles, only for the conventional baseline run
    y0.txt .. y3.txt               expected outputs: Y0 = 16*(W x X0_high) + (W x X0_low), Yi = Y0 + W x dXi
    psum_<pass>.txt                expected raw array outputs of a differential pass
                                   (pass = x0_high, x0_low, dx1, dx2, dx3; 9 kij blocks of 324 lines)
    summary.json                   accuracy, saturation and bit-width statistics for the report

File format (same style as the course core_tb.v template):
    - 3 comment lines without spaces (core_tb skips them with three %s scans)
    - one binary word per line, MSB = highest index (ch7/oc7), LSB = index 0
      activation : one line per nij,  {ch7..ch0} x 4 bit   (nibbles unsigned, deltas 2's complement)
      weight     : one line per oc,   {ic7..ic0} x 4 bit   (2's complement), one file per kij
      psum       : one line per nij,  {oc7..oc0} x 16 bit  (2's complement)
      y          : one line per onij, {oc7..oc0} x 24 bit  (2's complement)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import ref_model as rm

HERE = Path(__file__).resolve().parent     # Part2_Diff_Processing/sim
DEFAULT_BATCH = HERE                       # X0.txt .. X3.txt
DEFAULT_WEIGHT_DIR = HERE                  # weight_kij0.txt .. weight_kij8.txt
DEFAULT_OUT = HERE                         # the generated text files are rewritten in place


def file_stem(name: str) -> str:
    """Model pass name (x0_hi, x0_lo, dx1, x2_hi, ...) -> file name stem (x0_high, x0_low, dx1, x2_high, ...)."""
    if name.endswith("_hi"):
        return name[:-3] + "_high"
    if name.endswith("_lo"):
        return name[:-3] + "_low"
    return name


# ----------------------------------------------------------------------------- writers
def to_bin(v: int, bits: int) -> str:
    lo, hi = -(1 << (bits - 1)), (1 << bits) - 1
    if not lo <= v <= hi:
        raise ValueError(f"value {v} does not fit in {bits} bits")
    return format(v & ((1 << bits) - 1), f"0{bits}b")


def write_words(path: Path, rows: np.ndarray, bits: int, comments: list[str], signed: bool = True):
    """rows: [n_lines, n_lanes]; lane 0 goes to the LSB end of each word."""
    rows = np.asarray(rows, dtype=np.int64)
    if signed:
        lim_lo, lim_hi = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
    else:
        lim_lo, lim_hi = 0, (1 << bits) - 1
    if rows.min() < lim_lo or rows.max() > lim_hi:
        raise ValueError(f"{path.name}: values [{rows.min()}, {rows.max()}] do not fit "
                         f"{'signed' if signed else 'unsigned'} {bits}-bit")
    assert len(comments) == 3 and all(" " not in c for c in comments)
    with open(path, "w", newline="\n") as f:
        f.write("\n".join(comments) + "\n")
        for r in rows:
            f.write("".join(to_bin(int(v), bits) for v in r[::-1]) + "\n")


def act_rows(x_pad: np.ndarray) -> np.ndarray:
    """[C, Hp, Wp] -> [nij, C]"""
    return x_pad.reshape(rm.C, -1).T


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--batch-dir", default=str(DEFAULT_BATCH), help="folder with X0..X3.txt (default: this folder)")
    ap.add_argument("--weight-dir", default=str(DEFAULT_WEIGHT_DIR),
                    help="folder with weight_kij{0..8}.txt (default: this folder)")
    ap.add_argument("--out", default=str(DEFAULT_OUT), help="output folder (default: this folder, files rewritten in place)")
    ap.add_argument("--padding", type=int, default=1, choices=[0, 1], help="conv zero padding (core_tb.v expects 1)")
    ap.add_argument("--k", type=int, default=0, help="delta scale 2^k before 4-bit saturation (0 = none)")
    ap.add_argument("--psum-bw", type=int, default=16, help="array psum width (mac_array psum_bw)")
    ap.add_argument("--out-bw", type=int, default=24, help="SFU accumulator / Y storage width per lane")
    args = ap.parse_args()

    frames = rm.load_frames(args.batch_dir)
    w = rm.load_weights_kij_files(args.weight_dir)
    if Path(args.weight_dir).resolve() == HERE:
        w_src = "Part 1 weight files: weight_kij0.txt..weight_kij8.txt"
    else:
        w_src = f"kij-files:{args.weight_dir}"

    r = rm.run(frames, w, padding=args.padding, k=args.k)
    p = args.padding

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)       # nothing is deleted: only the files below are (re)written
    written = []

    # ---------------- stimulus: activations (padded, one line per nij)
    # differential passes: x0_high, x0_low (unsigned), dx1..dx3 (signed)
    for name in rm.PASS_ORDER:
        signed = rm.PASS_MODE[name] == 1
        stem = file_stem(name)
        rows = act_rows(rm.pad(r["acts"][name], p))
        write_words(out / f"{stem}.txt", rows, 4,
                    [f"#{stem}_mode{rm.PASS_MODE[name]}_nij{len(rows)}_pad{p}",
                     "#each_line=one_nij",
                     "#ch7[msb]...ch0[lsb]_4bit_" + ("signed" if signed else "unsigned")],
                    signed=signed)
        written.append(f"{stem}.txt")

    # conventional baseline: every frame as two nibble passes (x0_high / x0_low are the files above)
    for name, x in r["conv_acts"].items():
        if name in rm.PASS_ORDER:
            continue
        stem = file_stem(name)
        rows = act_rows(rm.pad(x, p))
        write_words(out / f"{stem}.txt", rows, 4,
                    [f"#{stem}_mode0_nij{len(rows)}_pad{p}", "#each_line=one_nij",
                     "#ch7[msb]...ch0[lsb]_4bit_unsigned"], signed=False)
        written.append(f"{stem}.txt")

    # ---------------- expected outputs y0..y3
    ob = args.out_bw
    for i in range(rm.FRAMES):
        Y = r["y"][i]
        write_words(out / f"y{i}.txt", Y, ob,
                    [f"#y{i}_onij{len(Y)}_Ho{r['Ho']}_Wo{r['Wo']}", "#each_line=one_onij",
                     f"#oc7[msb]...oc0[lsb]_{ob}bit_signed"])
        written.append(f"y{i}.txt")

    # ---------------- expected raw array outputs (what the OFIFO emits), one file per differential pass:
    # kij0 block (one line per nij), then kij1, ..., kij8
    for name in rm.PASS_ORDER:
        stem = file_stem(name)
        P = r["psums"][name]                           # [kij, nij, oc]
        write_words(out / f"psum_{stem}.txt", P.reshape(-1, rm.COL), args.psum_bw,
                    [f"#psum_{stem}_kij0..kij{rm.KIJ - 1}_nij{P.shape[1]}_each",
                     "#each_line=one_nij,kij_blocks_in_order",
                     f"#oc7[msb]...oc0[lsb]_{args.psum_bw}bit_signed"])
        written.append(f"psum_{stem}.txt")

    # ---------------- summary
    def rng(a):
        return [int(np.min(a)), int(np.max(a))]

    widths = {
        "array_psum": rng(np.stack([r["psums"][n] for n in rm.PASS_ORDER])),
        "acc_x0_hi": rng(r["acc"]["x0_hi"]), "acc_x0_lo": rng(r["acc"]["x0_lo"]),
        "y0": rng(r["y"][0]), "dy": rng(np.stack([r["dy"][i] for i in (1, 2, 3)])),
        "y1_y3": rng(np.stack([r["y"][i] for i in (1, 2, 3)])),
    }
    widths = {k_: {"range": v, "signed_bits": rm.signed_bits(*v)} for k_, v in widths.items()}
    taps = rm.ROW * rm.KIJ
    worst = {   # data-independent bound with |W| <= 8
        "array_psum_one_kij": rm.signed_bits(-15 * 8 * rm.ROW, 15 * 8 * rm.ROW),
        "acc_nibble_pass": rm.signed_bits(-15 * 8 * taps, 15 * 8 * taps),
        "y0_any_8bit_input": rm.signed_bits(-255 * 8 * taps, 255 * 8 * taps),
        "dy": rm.signed_bits(-8 * 8 * taps << args.k, 8 * 8 * taps << args.k),
    }
    frames_stats = {}
    for i in (1, 2, 3):
        d, sat = r["delta_raw"][i], r["delta_sat"][i]
        frames_stats[f"frame{i}"] = {
            "delta_raw_range": rng(d), "delta_std": float(d.std()),
            "delta_zero_frac": float(np.mean(r["acts"][f"dx{i}"] == 0)),
            "saturation_frac": float(sat.mean()),
            "vs_full_8bit_ref": rm.error_stats(r["y"][i], r["ref"][i]),
        }
    summary = {
        "weight_source": w_src,
        "padding": p, "k": args.k, "psum_bw": args.psum_bw, "out_bw": ob,
        "shapes": {"input": [rm.C, rm.IN_H, rm.IN_W], "padded": [rm.C, r["Hp"], r["Wp"]],
                   "nij_per_pass": r["Hp"] * r["Wp"], "output": [rm.COL, r["Ho"], r["Wo"]],
                   "onij": r["Ho"] * r["Wo"]},
        "pass_order_per_kij": list(rm.PASS_ORDER), "pass_mode": rm.PASS_MODE,
        "passes": {"conventional": rm.FRAMES * 2, "differential": 2 + 3,
                   "reduction": 1 - 5 / 8, "ideal_speedup": 8 / 5},
        "y0_exact_vs_full_ref": bool(np.array_equal(r["y"][0], r["ref"][0])),
        "frames": frames_stats,
        "bit_widths_observed": widths,
        "bit_widths_worst_case": worst,
    }
    fits = widths["array_psum"]["signed_bits"] <= args.psum_bw and \
        max(v["signed_bits"] for k_, v in widths.items() if k_ != "array_psum") <= ob
    summary["fits_configured_widths"] = bool(fits)
    with open(out / "summary.json", "w", newline="\n") as f:
        f.write(json.dumps(summary, indent=2))
    written.append("summary.json")

    # ---------------- console report
    print(f"weights      : {w_src}")
    print(f"shape        : in {summary['shapes']['padded']} (pad {p}) -> out {summary['shapes']['output']}, "
          f"{summary['shapes']['nij_per_pass']} nij/pass, {summary['shapes']['onij']} onij")
    print(f"Y0 == W*X0   : {summary['y0_exact_vs_full_ref']}")
    for i in (1, 2, 3):
        s = frames_stats[f"frame{i}"]
        e = s["vs_full_8bit_ref"]
        print(f"frame {i}      : dX range {s['delta_raw_range']}, sat {s['saturation_frac']:.2%}, "
              f"zeros {s['delta_zero_frac']:.1%} | vs W*X{i}: max|err| {e['max_abs_err']}, "
              f"MSE {e['mse']:.3g}, SQNR {e['sqnr_db']} dB")
    print("bit widths   : " + ", ".join(f"{k_} {v['signed_bits']}b" for k_, v in widths.items()))
    print(f"worst case   : {worst}")
    print(f"fits psum_bw={args.psum_bw}, out_bw={ob}: {fits}")
    print(f"passes       : conventional 8, differential 5 (-37.5%, 1.6x ideal)")
    print(f"written to   : {out}")
    print(f"files        : {' '.join(written)}")


if __name__ == "__main__":
    main()
