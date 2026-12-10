"""Step 0: sparsity of the features[27] input over the whole CIFAR-10 test set (no training).

    python baseline_stats.py [--ckpt result/VGG16_quant_squeeze/model_best.pth.tar]
"""
import argparse
import json

import torch

from a3_common import loaders, load_model, evaluate, N_CORE

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="result/VGG16_quant_squeeze/model_best.pth.tar")
    ap.add_argument("--data-root", default="./data")
    ap.add_argument("--out", default=None, help="optional JSON file for the stats")
    args = ap.parse_args()

    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    _, testloader = loaders(args.data_root, train=False, workers=2)
    model, sd = load_model(args.ckpt)
    r = evaluate(model, testloader)
    r["ckpt"] = args.ckpt
    print(f"ckpt: {args.ckpt} (saved best_prec {float(sd['best_prec']):.2f}%)")
    print(f"test accuracy                         : {r['acc']:.2f}%")
    print(f"element zero fraction (core 4x4x8)    : {100 * r['elem_zero_frac']:.1f}%")
    print(f"non-zero vectors per image (of {N_CORE})   : {r['nz_count_mean']:.2f}")
    print(f"all-zero real vectors                 : {100 * r['zero_vec_frac_core']:.1f}%")
    print(f"histogram of nz_count (0..16)         : {r['nz_count_hist']}")
    print(f"active MACs per image (of 20,736)     : {r['active_macs_mean']:.0f}")
    print(f"weight zero fraction                  : {100 * r['w_zero_frac']:.1f}%")
    print(f"mean group norm sum_pos ||x_pos||_2    : {r['group_norm_mean']:.2f}")
    if args.out:
        json.dump(r, open(args.out, "w"), indent=2)
