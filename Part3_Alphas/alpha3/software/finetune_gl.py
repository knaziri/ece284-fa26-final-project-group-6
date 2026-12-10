"""Step 1: fine-tune the squeezed VGG16 with a group-lasso penalty on the features[27] input.

Each spatial position's 8-channel activation vector is one group, so the penalty pushes whole
vectors to zero -- the granularity Alpha 2's zero-vector skip can remove in hardware.

    python finetune_gl.py --lam 3e-3 [--epochs 30 --lr 5e-3]

Writes result/gl_<lam>/checkpoint.pth.tar (last epoch, same format as the original checkpoint,
so gen_stimulus.py --ckpt works on it) and result/gl_<lam>/history.json.
"""
import argparse
import json
import os
import time

import torch
import torch.nn as nn

from a3_common import (loaders, load_model, evaluate, InputCatcher, group_norm_penalty,
                       SQ, N_CORE)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--lam", type=float, required=True, help="group-lasso weight")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=5e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--ckpt", default="result/VGG16_quant_squeeze/model_best.pth.tar")
    ap.add_argument("--data-root", default="./data")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out = args.out or f"result/gl_{args.lam:g}"
    os.makedirs(out, exist_ok=True)

    torch.manual_seed(0)
    trainloader, testloader = loaders(args.data_root, train=True, workers=4)
    model, _ = load_model(args.ckpt)
    criterion = nn.CrossEntropyLoss()
    opt = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    hist = [{"epoch": 0, **evaluate(model, testloader)}]
    print(f"[lam={args.lam:g}] epoch 0: acc {hist[0]['acc']:.2f}%  "
          f"nz {hist[0]['nz_count_mean']:.2f}/{N_CORE}")

    for ep in range(1, args.epochs + 1):
        model.train()
        cat = InputCatcher(model.features[SQ])
        t0, ce_sum, gl_sum, nb = time.time(), 0.0, 0.0, 0
        for x, y in trainloader:
            x, y = x.cuda(non_blocking=True), y.cuda(non_blocking=True)
            ce = criterion(model(x), y)
            gl = group_norm_penalty(cat.x)
            loss = ce + args.lam * gl
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            ce_sum += ce.item(); gl_sum += gl.item(); nb += 1
        cat.remove()
        sched.step()
        r = evaluate(model, testloader)
        r.update(epoch=ep, train_ce=ce_sum / nb, train_gl=gl_sum / nb, sec=time.time() - t0)
        hist.append(r)
        print(f"[lam={args.lam:g}] epoch {ep}: acc {r['acc']:.2f}%  nz {r['nz_count_mean']:.2f}/{N_CORE}"
              f"  zero-vec {100 * r['zero_vec_frac_core']:.1f}%  activeMAC {r['active_macs_mean']:.0f}"
              f"  ce {r['train_ce']:.3f}  gl {r['train_gl']:.1f}  ({r['sec']:.0f}s)", flush=True)
        json.dump({"args": vars(args), "history": hist}, open(f"{out}/history.json", "w"), indent=2)

    torch.save({"epoch": args.epochs, "state_dict": model.state_dict(),
                "best_prec": hist[-1]["acc"], "lam": args.lam}, f"{out}/checkpoint.pth.tar")
    print(f"saved {out}/checkpoint.pth.tar")
