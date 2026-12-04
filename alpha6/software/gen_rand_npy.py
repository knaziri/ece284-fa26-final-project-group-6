"""Emit random integer act/weight .npy (same domain as the hardware) so WS
(gen_tiled.py --act-npy/--weight-npy) and OS (os_gen.py) run the identical layer."""
import argparse, numpy as np, os
ap = argparse.ArgumentParser()
ap.add_argument("--cin", type=int, required=True)
ap.add_argument("--cout", type=int, required=True)
ap.add_argument("--size", type=int, default=4)
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--out-dir", required=True)
a = ap.parse_args()
os.makedirs(a.out_dir, exist_ok=True)
rng = np.random.default_rng(a.seed)
act = rng.integers(0, 16, size=(a.cin, a.size, a.size)).astype(np.uint8)      # 0..15
wgt = rng.integers(-7, 8, size=(a.cout, a.cin, 9)).astype(np.int8)            # -7..7
np.save(os.path.join(a.out_dir, "act.npy"), act)
np.save(os.path.join(a.out_dir, "weight.npy"), wgt)
print(f"wrote act{list(act.shape)} weight{list(wgt.shape)} -> {a.out_dir}")
