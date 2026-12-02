"""Dump real integer features[27] activations and weights for Alpha 5.

Loads the squeezed 4-bit VGG16 checkpoint, captures the input of the squeezed 8x8
layer (features[27]) for several CIFAR-10 test images, converts to the exact
integer activations (0..15) and weights (-7..7) the hardware sees, and checks the
integer convolution against the next layer's prehooked input (err < 1e-3, the same
check as software/gen_stimulus.py).

Outputs (NumPy, so the stimulus generator gen_fine.py needs no torch):
    <out-dir>/weight.npy        int8  [8, 8, 9]   (oc, ic, kij)
    <out-dir>/act_img<k>.npy    uint8 [8, 4, 4]   (ic, 4, 4) integer activations
    <out-dir>/meta.json         scales + per-image max |err| from the check

Run (needs torch + torchvision + the checkpoint + CIFAR-10):
    python dump_acts.py --ckpt <path>/model_best.pth.tar --data-root <dir> \
                        --images 0 1 2 3 4 5 6 7 --out-dir <dir>
The model code is reused from the repository's software/ package (not duplicated).
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "software"))        # reuse models/ unmodified
from models.vgg_quant import VGG16_quant_squeeze
from models.quant_layer import QuantConv2d, act_quantization

SQ, NEXT = 27, 29
W_BIT, ACT_BIT = 4, 4


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data-root", default="./data")
    ap.add_argument("--images", type=int, nargs="+", default=[0, 1, 2, 3, 4, 5, 6, 7])
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--download", default="true", choices=["true", "false"],
                    help="download CIFAR-10 if absent (false = use an already-extracted copy)")
    ap.add_argument("--cifar-batch", default=None,
                    help="load images straight from a raw CIFAR-10 batch file (e.g. test_batch), "
                         "bypassing torchvision's dataset/integrity machinery")
    ap.add_argument("--out-dir", default="acts")
    args = ap.parse_args()

    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device("cpu")

    model = VGG16_quant_squeeze()
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    best = float(ckpt.get("best_prec", float("nan")))
    print(f"loaded {args.ckpt} (best_prec {best:.2f}%)")

    sq, nxt = model.features[SQ], model.features[NEXT]
    assert isinstance(sq, QuantConv2d) and sq.in_channels == 8 and sq.out_channels == 8
    assert isinstance(model.features[SQ + 1], nn.ReLU) and isinstance(nxt, QuantConv2d)

    if args.cifar_batch:                              # raw batch file -> same as ToTensor (no norm)
        import pickle
        with open(args.cifar_batch, "rb") as fh:
            d = pickle.load(fh, encoding="bytes")
        data = d[b"data"].reshape(-1, 3, 32, 32).astype("float32") / 255.0
        images = torch.from_numpy(data[:args.batch_size])
    else:
        test = torchvision.datasets.CIFAR10(args.data_root, train=False,
                                            download=(args.download == "true"),
                                            transform=transforms.ToTensor())
        loader = torch.utils.data.DataLoader(test, batch_size=args.batch_size, shuffle=False)
        images, _ = next(iter(loader))

    cap = {}
    h1 = sq.register_forward_pre_hook(lambda m, i: cap.__setitem__("sq", i[0].detach()))
    h2 = nxt.register_forward_pre_hook(lambda m, i: cap.__setitem__("next", i[0].detach()))
    with torch.no_grad():
        model(images.to(device))
    h1.remove(); h2.remove()
    x_sq, x_next = cap["sq"], cap["next"]                 # [B, 8, 4, 4]

    w_scale = (sq.weight_quant.wgt_alpha / (2 ** (W_BIT - 1) - 1)).detach()
    a_scale = (sq.act_alpha / (2 ** ACT_BIT - 1)).detach()
    with torch.no_grad():
        w_int = (sq.weight_q / w_scale).round()                       # [8, 8, 3, 3]
        a_int_all = (act_quantization(ACT_BIT)(x_sq, sq.act_alpha) / a_scale).round()
    assert w_int.min() >= -7 and w_int.max() <= 7
    assert a_int_all.min() >= 0 and a_int_all.max() <= 15

    # integer-conv check against the next layer's input, per requested image
    pad, stride = sq.padding[0], sq.stride[0]
    w_k = w_int.reshape(8, 8, -1)                                     # [oc, ic, kij]
    errs = {}
    os.makedirs(args.out_dir, exist_ok=True)
    np.save(os.path.join(args.out_dir, "weight.npy"), w_int.reshape(8, 8, 9).cpu().numpy().astype(np.int8))
    for k in args.images:
        a = a_int_all[k]                                             # [8, 4, 4]
        a_pad = torch.zeros(8, 4 + 2 * pad, 4 + 2 * pad)
        a_pad[:, pad:pad + 4, pad:pad + 4] = a
        Spad = a_pad.size(1)
        a_flat = a_pad.reshape(8, -1)                               # [8, 36]
        psum = torch.stack([w_k[:, :, kij] @ a_flat for kij in range(9)], -1)  # [8,36,9]
        out = torch.zeros(8, 16)
        for o in range(16):
            for kij in range(9):
                nij = (o // 4) * stride * Spad + (o % 4) * stride + (kij // 3) * Spad + kij % 3
                out[:, o] += psum[:, nij, kij]
        rec = torch.relu(out) * a_scale * w_scale
        ref = x_next[k].reshape(8, -1)
        err = (rec - ref).abs().max().item()
        errs[k] = err
        assert err < 1e-3, f"image {k}: integer model mismatch, err={err:.3e}"
        np.save(os.path.join(args.out_dir, f"act_img{k}.npy"), a.cpu().numpy().astype(np.uint8))
        print(f"image {k}: max|err|={err:.2e}  nonzero act elems={(a != 0).sum().item()}/128")

    json.dump({"ckpt": os.path.abspath(args.ckpt), "best_prec": best,
               "a_scale": float(a_scale), "w_scale": float(w_scale),
               "images": args.images, "max_err": errs},
              open(os.path.join(args.out_dir, "meta.json"), "w"), indent=2)
    print(f"wrote weight.npy + act_img*.npy for {len(args.images)} images to {os.path.abspath(args.out_dir)}")


if __name__ == "__main__":
    main()
