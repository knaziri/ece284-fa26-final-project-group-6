"""Run Alpha 5 on several real features[27] test images and aggregate the results.

For each image it generates the compressed stimulus with ../software/gen_fine.py (into
runs/img<k>/ so nothing in the repo is overwritten), runs sim/core_a5_tb.v on the
unmodified Part 1 RTL, and records pass/fail, the measured cycle breakdown, and the
compressed-memory stats (words/bits, SRAM reads, non-zero groups).

    python run_images.py --acts-dir <dir-with-act_img*.npy-and-weight.npy> --grp 2
    python run_images.py --acts-dir <dir> --images 0 1 2 3 4 5 6 7 --grp 2

Produces runs/summary.json. The .npy inputs come from ../software/dump_acts.py.
"""
import argparse, glob, json, os, re, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
SIM = os.path.join(HERE, "sim")
SW = os.path.join(HERE, "..", "software")

PAT = {
    "feed_cycles":  r"activation feed \(decomp XMEM->L0\)\s*:\s*(\d+)",
    "exec_cycles":  r"execution \(\+array drain\)\s*:\s*(\d+)",
    "total_cycles": r"total simulated cycles\s*:\s*(\d+)",
}


def run(cmd, cwd):
    p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    if p.returncode != 0:
        sys.exit(f"FAILED ({cwd}): {' '.join(cmd)}\n{p.stdout}\n{p.stderr}")
    return p.stdout


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--acts-dir", required=True)
    ap.add_argument("--images", type=int, nargs="+", default=None)
    ap.add_argument("--grp", type=int, default=2)
    args = ap.parse_args()

    weight = os.path.join(args.acts_dir, "weight.npy")
    assert os.path.exists(weight), f"missing {weight} (run dump_acts.py first)"
    imgs = args.images
    if imgs is None:
        imgs = sorted(int(re.search(r"act_img(\d+)\.npy", f).group(1))
                      for f in glob.glob(os.path.join(args.acts_dir, "act_img*.npy")))

    results = []
    for k in imgs:
        d = os.path.join(HERE, "runs", f"img{k}")
        os.makedirs(d, exist_ok=True)
        run([sys.executable, os.path.join(SW, "gen_fine.py"),
             "--act-npy", os.path.join(args.acts_dir, f"act_img{k}.npy"),
             "--weight-npy", weight, "--grp", str(args.grp), "--out-dir", d], cwd=SW)
        # pass this image's config as -D macros (the TB then skips the a5_cfg.vh include),
        # so a stale a5_cfg.vh in sim/ can never shadow the per-image config
        defs = []
        for line in open(os.path.join(d, "a5_cfg.vh")):
            m = re.match(r"`define\s+(\S+)\s+(\S+)", line)
            if m:
                defs.append(f"-D{m.group(1)}={m.group(2)}")
        run(["iverilog", "-g2012", "-o", os.path.join(d, "a5.vvp"), *defs,
             "-c", os.path.join(SIM, "filelist"), os.path.join(SIM, "core_a5_tb.v")], cwd=SIM)
        log = run(["vvp", "-n", os.path.join(d, "a5.vvp")], cwd=d)
        open(os.path.join(d, "sim.log"), "w").write(log)
        stats = json.load(open(os.path.join(d, "a5_stats.json")))
        r = {"image": k, "pass": "No error detected" in log,
             "errors": int(re.search(r"errors=(\d+)", log).group(1)) if "errors=" in log else None}
        for key, pat in PAT.items():
            m = re.search(pat, log)
            r[key] = int(m.group(1)) if m else None
        r.update({k2: stats[k2] for k2 in ("n_real", "n_groups_nonzero", "real_groups_total",
                 "real_group_zero_frac", "compressed_words", "mask_words", "data_words",
                 "vanilla_words", "paddingfree_words")})
        results.append(r)
        print(f"img{k}: {'PASS' if r['pass'] else 'FAIL'}  "
              f"groups={r['n_groups_nonzero']}/{r['real_groups_total']} "
              f"(real group-zero {r['real_group_zero_frac']*100:.0f}%)  "
              f"words van {r['vanilla_words']} / pad-free {r['paddingfree_words']} / A5 {r['compressed_words']}  "
              f"feed={r['feed_cycles']} total={r['total_cycles']}", flush=True)

    n = len(results)
    agg = {k: sum(r[k] for r in results)/n for k in
           ("compressed_words", "n_groups_nonzero", "real_group_zero_frac",
            "feed_cycles", "total_cycles")}
    agg["vanilla_words"] = results[0]["vanilla_words"]
    agg["paddingfree_words"] = results[0]["paddingfree_words"]
    agg["save_vs_paddingfree"] = 1.0 - agg["compressed_words"] / agg["paddingfree_words"]
    print(f"\nmean over {n} images (grp={args.grp}): real group-zero {agg['real_group_zero_frac']*100:.1f}%  "
          f"words vanilla {agg['vanilla_words']} / padding-free {agg['paddingfree_words']} / "
          f"Alpha5 {agg['compressed_words']:.1f} (save vs padding-free {agg['save_vs_paddingfree']*100:+.0f}%)  "
          f"feed {agg['feed_cycles']:.0f} (vanilla 342)  total {agg['total_cycles']:.0f}")
    print("all PASS" if all(r["pass"] for r in results) else "SOME FAILED")
    json.dump({"grp": args.grp, "results": results, "mean": agg},
              open(os.path.join(HERE, "runs", "summary.json"), "w"), indent=2)
