"""Step 3: run a checkpoint through the unmodified Alpha 2 RTL/testbench, image by image.

    python run_hw.py --ckpt ../software/result/gl_0.01/checkpoint.pth.tar --tag gl_0.01 --images 0 1 2 3
    python run_hw.py --ckpt ../software/result/VGG16_quant_squeeze/model_best.pth.tar --tag baseline

For each image, ../software/gen_stimulus.py writes the stimulus into runs/<tag>/img<k>/ (so the
committed files in sim/ are never touched), and the design in verilog/ (unmodified Alpha 1 + 2 RTL,
testbench verilog/core_tb.v) runs there. Default config is the headline Alpha 1 + Alpha 2 design
(PIPE=1, FUSED_RELU=1). Results go to runs/<tag>/summary.json; results/ holds the committed copies.
"""
import argparse
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SIM = os.path.join(HERE, "sim")
SW = os.path.join(os.path.dirname(HERE), "software")

PATTERNS = {
    "nz_count": r"Zero-Vector Detector \(kij=0\): (\d+)/",
    "total_cycles": r"total simulated cycles\s*:\s*(\d+)",
    "exec_cycles": r"execution \(\+array drain\)\s*:\s*(\d+)",
    "sram_ops": r"Total on-chip dataflow SRAM ops\s*:\s*(\d+)",
    "pe_exec_slots": r"PE execute slots \(after zero-skip\)\s*:\s*(\d+)",
    "active_macs": r"Active non-zero MAC multiplies\s*:\s*(\d+)",
}


def run(cmd, cwd):
    p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    if p.returncode != 0:
        sys.exit(f"FAILED ({cwd}): {' '.join(cmd)}\n{p.stdout}\n{p.stderr}")
    return p.stdout


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--images", type=int, nargs="+", default=[0, 1, 2, 3, 4, 5, 6, 7])
    ap.add_argument("--pipe", type=int, default=1)
    ap.add_argument("--fused", type=int, default=1)
    args = ap.parse_args()

    ckpt = os.path.abspath(args.ckpt)
    rundir = os.path.join(HERE, "runs", args.tag)
    os.makedirs(rundir, exist_ok=True)
    vvp = os.path.join(rundir, "sim.vvp")
    run(["iverilog", "-o", vvp, "-c", "filelist", f"-DPIPE={args.pipe}",
         f"-DFUSED_RELU={args.fused}"], cwd=SIM)

    results = []
    for k in args.images:
        d = os.path.join(rundir, f"img{k}")
        os.makedirs(d, exist_ok=True)
        run([sys.executable, "gen_stimulus.py", "--ckpt", ckpt, "--out-dir", d, "--image", str(k)], cwd=SW)
        log = run(["vvp", "-n", vvp], cwd=d)
        open(os.path.join(d, "sim.log"), "w").write(log)
        r = {"image": k, "pass": "No error detected" in log}
        for key, pat in PATTERNS.items():
            m = re.search(pat, log)
            r[key] = int(m.group(1)) if m else None
        results.append(r)
        print(f"img{k}: {'PASS' if r['pass'] else 'FAIL'}  nz={r['nz_count']}/36  "
              f"cycles={r['total_cycles']}  exec={r['exec_cycles']}  sram={r['sram_ops']}  "
              f"activeMAC={r['active_macs']}", flush=True)

    n = len(results)
    mean = {key: sum(r[key] for r in results) / n for key in PATTERNS}
    print(f"mean over {n} images: " + "  ".join(f"{k}={v:.1f}" for k, v in mean.items()))
    print("all PASS" if all(r["pass"] for r in results) else "SOME FAILED")
    json.dump({"ckpt": ckpt, "pipe": args.pipe, "fused": args.fused, "results": results, "mean": mean},
              open(os.path.join(rundir, "summary.json"), "w"), indent=2)
