"""Shared helpers for Alpha 3 (hardware-aware group-sparsity fine-tuning).

The squeezed layer features[27] sees an [8, 4, 4] input, padded to 6x6 = 36 activation
vectors (one per nij, 8 channels = one 32-bit XMEM word = one array cycle). Alpha 2's
zero-vector skip removes a vector only if all 8 channels quantize to 0. The metrics here
mirror the counters printed by hardware/tb/core_alpha2_tb.v so Python numbers and simulation
numbers can be compared directly.
"""
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms

from models.vgg_quant import VGG16_quant_squeeze
from models.quant_layer import QuantConv2d, act_quantization  # 4-bit class (not the 2-bit one)

SQ, NEXT = 27, 29
W_BIT, ACT_BIT = 4, 4
N_CORE = 16                 # real (unpadded) 4x4 positions
N_PAD = 36                  # padded 6x6 positions = len_nij in the testbench
N_KIJ = 9
BASE_MACS = N_KIJ * N_PAD * 64   # 20,736: vanilla array execute slots


def loaders(data_root="./data", batch_size=128, workers=4, train=True):
    tf_test = transforms.ToTensor()   # no normalization: the checkpoint was trained this way
    test = torchvision.datasets.CIFAR10(data_root, train=False, download=False, transform=tf_test)
    testloader = torch.utils.data.DataLoader(test, batch_size=batch_size, shuffle=False,
                                             num_workers=workers, persistent_workers=workers > 0)
    if not train:
        return None, testloader
    tf_train = transforms.Compose([transforms.RandomCrop(32, padding=4),
                                   transforms.RandomHorizontalFlip(),
                                   transforms.ToTensor()])
    tr = torchvision.datasets.CIFAR10(data_root, train=True, download=False, transform=tf_train)
    trainloader = torch.utils.data.DataLoader(tr, batch_size=batch_size, shuffle=True,
                                              num_workers=workers, persistent_workers=workers > 0,
                                              drop_last=True)
    return trainloader, testloader


def load_model(ckpt, device="cuda"):
    model = VGG16_quant_squeeze()
    sd = torch.load(ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(sd["state_dict"])
    model.to(device)
    sq = model.features[SQ]
    assert isinstance(sq, QuantConv2d) and sq.in_channels == 8 and sq.out_channels == 8
    return model, sd


class InputCatcher:
    """Forward pre-hook that keeps (only) the latest input of a layer, with its graph."""
    def __init__(self, layer):
        self.x = None
        self.h = layer.register_forward_pre_hook(self)

    def __call__(self, module, inp):
        self.x = inp[0]

    def remove(self):
        self.h.remove()


def int_act(model, x):
    """4-bit integer activations (0..15) exactly as the hardware sees them."""
    sq = model.features[SQ]
    a_scale = sq.act_alpha / (2 ** ACT_BIT - 1)
    return (act_quantization(ACT_BIT)(x, sq.act_alpha) / a_scale).round()


def int_weight(model):
    sq = model.features[SQ]
    w_scale = sq.weight_quant.wgt_alpha / (2 ** (W_BIT - 1) - 1)
    return (sq.weight_quant(sq.weight) / w_scale).round()        # [oc, ic, 3, 3]


def group_norm_penalty(x, eps=1e-8):
    """Group lasso over the 8 channels of each spatial position: sum_pos ||x[:, pos]||_2,
    averaged over the batch. x: [B, 8, 4, 4] float input of features[27]."""
    return x.pow(2).sum(dim=1).add(eps).sqrt().sum(dim=(1, 2)).mean()


@torch.no_grad()
def sparsity_stats(a_int, w_int):
    """a_int: [B, 8, 4, 4] integer activations, w_int: [8, 8, 3, 3] integer weights.
    Returns per-image tensors matching the core_alpha2_tb.v counters."""
    B = a_int.size(0)
    nz_vec = (a_int != 0).any(dim=1)                       # [B, 4, 4]
    nz_count = nz_vec.flatten(1).sum(1)                    # non-zero vectors (padding never is)
    elem_zero = (a_int == 0).flatten(1).float().mean(1)
    # active (non-zero x non-zero) multiplies over 9 kij x 36 padded nij, as the TB counts them
    a_pad = torch.nn.functional.pad((a_int != 0).float(), (1, 1, 1, 1)).reshape(B, 8, N_PAD)
    wnz = (w_int != 0).float().reshape(8, 8, N_KIJ)        # [oc, ic, kij]
    active = torch.zeros(B, device=a_int.device)
    for k in range(N_KIJ):
        active += torch.einsum("oi,bin->b", wnz[:, :, k], a_pad)
    return {"nz_count": nz_count, "elem_zero": elem_zero, "active_macs": active}


@torch.no_grad()
def evaluate(model, testloader, device="cuda"):
    """Test accuracy plus per-image sparsity of the features[27] input over the whole test set."""
    model.eval()
    cat = InputCatcher(model.features[SQ])
    w_int = int_weight(model)
    correct, n = 0, 0
    nz, ez, am, gn = [], [], [], []
    for x, y in testloader:
        x, y = x.to(device), y.to(device)
        correct += (model(x).argmax(1) == y).sum().item()
        n += y.numel()
        a = int_act(model, cat.x)
        s = sparsity_stats(a, w_int)
        nz.append(s["nz_count"]); ez.append(s["elem_zero"]); am.append(s["active_macs"])
        gn.append(cat.x.pow(2).sum(1).sqrt().sum((1, 2)))
    cat.remove()
    nz, ez, am, gn = (torch.cat(t).float().cpu() for t in (nz, ez, am, gn))
    return {
        "acc": 100.0 * correct / n,
        "nz_count_mean": nz.mean().item(),
        "zero_vec_frac_core": 1 - nz.mean().item() / N_CORE,
        "nz_count_hist": torch.bincount(nz.long(), minlength=N_CORE + 1).tolist(),
        "elem_zero_frac": ez.mean().item(),
        "active_macs_mean": am.mean().item(),
        "group_norm_mean": gn.mean().item(),
        "w_zero_frac": (w_int == 0).float().mean().item(),
    }
