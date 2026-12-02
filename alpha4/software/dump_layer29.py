"""Alpha 4 - Task B: dump the REAL features[29] layer (8 -> 512) for one test image and
confirm the integer model matches PyTorch's conv output.

features[29] of the squeezed VGG16 is an 8->512 3x3 conv (pad 1, stride 1) on a 4x4 map,
so it maps onto the 8x8 array as Ti = 1 input tile and To = 64 output tiles -- exactly
Alpha 4's channel tiling. This writes the real integer weights/activations for gen_tiled.py
and checks int_conv * scales against torch.nn.functional.conv2d (err < 1e-3).

    python dump_layer29.py --ckpt <path>/model_best.pth.tar --image 0 --out-dir acts29
Outputs:  weight29.npy int8 [512,8,9],  act29_img<k>.npy uint8 [8,4,4],  meta.json
"""
import argparse, json, os, sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "software"))
from models.vgg_quant import VGG16_quant_squeeze
from models.quant_layer import QuantConv2d, act_quantization

L29 = 29
W_BIT, ACT_BIT = 4, 4


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data-root", default="./data")
    ap.add_argument("--cifar-batch", default=None, help="raw CIFAR batch file (offline)")
    ap.add_argument("--download", default="true", choices=["true", "false"])
    ap.add_argument("--image", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--out-dir", default="acts29")
    args = ap.parse_args()

    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False

    model = VGG16_quant_squeeze()
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    print(f"loaded {args.ckpt} (best_prec {float(ckpt.get('best_prec', float('nan'))):.2f}%)")

    layer = model.features[L29]
    assert isinstance(layer, QuantConv2d) and layer.in_channels == 8 and layer.out_channels == 512
    assert layer.bias is None, "conv has a bias; hardware models bias-free conv"

    if args.cifar_batch:
        import pickle
        with open(args.cifar_batch, "rb") as fh:
            d = pickle.load(fh, encoding="bytes")
        data = d[b"data"].reshape(-1, 3, 32, 32).astype("float32") / 255.0
        images = torch.from_numpy(data[:args.batch_size])
    else:
        test = torchvision.datasets.CIFAR10(args.data_root, train=False,
                                            download=(args.download == "true"),
                                            transform=transforms.ToTensor())
        images, _ = next(iter(torch.utils.data.DataLoader(test, batch_size=args.batch_size)))

    cap = {}
    h = layer.register_forward_pre_hook(lambda m, i: cap.__setitem__("x", i[0].detach()))
    with torch.no_grad():
        model(images)
    h.remove()
    x29 = cap["x"]                                              # [B, 8, 4, 4]

    a_scale = (layer.act_alpha / (2 ** ACT_BIT - 1)).detach()
    w_scale = (layer.weight_quant.wgt_alpha / (2 ** (W_BIT - 1) - 1)).detach()
    with torch.no_grad():
        x_q = act_quantization(ACT_BIT)(x29, layer.act_alpha)   # dequantized quantized input
        w_q = layer.weight_q                                    # dequantized quantized weight [512,8,3,3]
        a_int = (x_q / a_scale).round()
        w_int = (w_q / w_scale).round()
        # reference conv output PyTorch computes for this layer (pre-BN, bias-free)
        ref = F.conv2d(x_q, w_q, padding=1, stride=1)           # [B, 512, 4, 4]
        # integer conv recovered with the scales (what the hardware computes, rescaled)
        rec = F.conv2d(a_int, w_int, padding=1, stride=1) * a_scale * w_scale
    assert a_int.min() >= 0 and a_int.max() <= 15
    assert w_int.min() >= -7 and w_int.max() <= 7

    k = args.image
    err = (rec[k] - ref[k]).abs().max().item()
    print(f"image {k}: max |int-model*scales - torch conv2d| = {err:.3e} "
          f"(largest |conv| {ref[k].abs().max().item():.3f})")
    assert err < 1e-3, "integer model does not match PyTorch conv output"

    os.makedirs(args.out_dir, exist_ok=True)
    np.save(os.path.join(args.out_dir, "weight29.npy"),
            w_int.reshape(512, 8, 9).cpu().numpy().astype(np.int8))
    np.save(os.path.join(args.out_dir, f"act29_img{k}.npy"),
            a_int[k].cpu().numpy().astype(np.uint8))
    json.dump({"ckpt": os.path.abspath(args.ckpt), "image": k, "max_err": err,
               "a_scale": float(a_scale), "w_scale": float(w_scale),
               "nonzero_act": int((a_int[k] != 0).sum().item())},
              open(os.path.join(args.out_dir, "meta.json"), "w"), indent=2)
    print(f"wrote weight29.npy [512,8,9] + act29_img{k}.npy [8,4,4] to {os.path.abspath(args.out_dir)}")


if __name__ == "__main__":
    main()
