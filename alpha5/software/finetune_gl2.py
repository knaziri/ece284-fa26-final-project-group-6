"""Alpha 5: fine-tune the squeezed VGG16 with a FINE-GRAINED group-lasso penalty on the
features[27] input, so that 2-channel groups (not whole 8-channel vectors) go to zero --
the granularity Alpha 5's compressed activation memory exploits.

Alpha 3 groups all 8 channels of a spatial position (penalty pushes whole vectors to zero,
for the hardware zero-vector skip). Alpha 5 sets `--grp 2`: each spatial position is split
into 4 two-channel groups, and the penalty pushes individual groups to zero, which shrinks
the compressed activation footprint (see hardware/verilog/act_decompressor.v). `--grp 8`
reproduces the Alpha 3 penalty exactly.

    python finetune_gl2.py --lam 1e-2 --grp 2 [--epochs 30 --lr 5e-3]

Needs a GPU (and CIFAR-10 + the squeeze checkpoint), like Alpha 3. Writes
result/gl2_grp<grp>_<lam>/checkpoint.pth.tar in the same format as the squeeze checkpoint,
so dump_acts.py --ckpt <that> works for measuring the compressed-memory results. Reuses
Alpha 3's data/model/eval helpers unmodified.
"""
import argparse, json, os, sys, time

import torch
import torch.nn as nn

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "alpha3", "software"))     # reuse a3_common unmodified
from a3_common import loaders, load_model, evaluate, InputCatcher, SQ, N_CORE


def group_norm_penalty_g(x, grp, eps=1e-8):
    """Group lasso over each `grp`-channel group of every spatial position:
    sum_pos sum_group ||x[:, group, pos]||_2, averaged over the batch.
    x: [B, 8, 4, 4] float input of features[27]. grp=8 == the Alpha 3 penalty."""
    B, C, H, W = x.shape
    xg = x.reshape(B, C // grp, grp, H, W)                       # [B, groups, grp, H, W]
    return xg.pow(2).sum(dim=2).add(eps).sqrt().sum(dim=(1, 2, 3)).mean()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--lam", type=float, required=True, help="group-lasso weight")
    ap.add_argument("--grp", type=int, default=2, help="channels per group (divides 8)")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=5e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--ckpt", default="result/VGG16_quant_squeeze/model_best.pth.tar")
    ap.add_argument("--data-root", default="./data")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    assert 8 % args.grp == 0
    out = args.out or f"result/gl2_grp{args.grp}_{args.lam:g}"
    os.makedirs(out, exist_ok=True)

    torch.manual_seed(0)
    trainloader, testloader = loaders(args.data_root, train=True, workers=4)
    model, _ = load_model(args.ckpt)
    criterion = nn.CrossEntropyLoss()
    opt = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    hist = [{"epoch": 0, **evaluate(model, testloader)}]
    print(f"[grp={args.grp} lam={args.lam:g}] epoch 0: acc {hist[0]['acc']:.2f}%")

    for ep in range(1, args.epochs + 1):
        model.train()
        cat = InputCatcher(model.features[SQ])
        t0, ce_sum, gl_sum, nb = time.time(), 0.0, 0.0, 0
        for x, y in trainloader:
            x, y = x.cuda(non_blocking=True), y.cuda(non_blocking=True)
            ce = criterion(model(x), y)
            gl = group_norm_penalty_g(cat.x, args.grp)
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
        print(f"[grp={args.grp} lam={args.lam:g}] epoch {ep}: acc {r['acc']:.2f}%  "
              f"ce {r['train_ce']:.3f}  gl {r['train_gl']:.1f}  ({r['sec']:.0f}s)", flush=True)
        json.dump({"args": vars(args), "history": hist}, open(f"{out}/history.json", "w"), indent=2)

    torch.save({"epoch": args.epochs, "state_dict": model.state_dict(),
                "best_prec": hist[-1]["acc"], "lam": args.lam, "grp": args.grp},
               f"{out}/checkpoint.pth.tar")
    print(f"saved {out}/checkpoint.pth.tar  (dump_acts.py --ckpt {out}/checkpoint.pth.tar to measure)")
