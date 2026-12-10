# Part1_Vanilla/software

Project Part 1, Step 1: quantization-aware training of VGG16 on CIFAR-10 with 4-bit weights and 4-bit activations, with one layer squeezed to 8 input and 8 output channels.

## Files

| File | Content |
|---|---|
| `VGG16_Quantization_Aware_Training.ipynb` | Training, evaluation and verification notebook |
| `VGG16_Quantization_Aware_Training.pdf` | The same notebook exported to PDF with its outputs |
| `models/vgg_quant.py` | `VGG16_quant_squeeze()`: the squeezed model |
| `models/quant_layer.py` | `QuantConv2d` with 4-bit weight and activation quantizers. The activation quantizer clips to [0, 1], so every conv input is an unsigned 4-bit integer (0 to 15) |
| `models/` (other files) | Unchanged course files that `from models import *` needs |
| `gen_stimulus.py` | Writes the text files in `../hardware/sim/` from the trained model |

## The squeezed model

- `features[24]`: 256 to 8 channels (conv, BN, ReLU)
- `features[27]`: 8 to 8 channels, conv then ReLU with no batch normalization. This is the layer that runs on the 8x8 array.
- `features[29]`: 8 to 512 channels (conv, BN, ReLU)

Inputs are not normalized (`transforms.ToTensor()` only) and the first layer's `act_alpha` is set to 1.0, so the first conv layer also sees unsigned 4-bit inputs.

## What the PDF shows

| Requirement | Value | Section of the notebook |
|---|---|---|
| Test accuracy above 90% | 92.15% | 4 |
| `print(model)` with the 8 to 8 layer and no BN after it | `(27): QuantConv2d(8, 8, ...)`, `(28): ReLU` | 1 |
| Error of `psum_recovered` (with ReLU) against the next layer's prehooked input, below 1e-3 | 3.815e-06 for image 0, 1.526e-05 over the batch of 128 | 9 |

The test accuracy is the value that `validate()` measured on the 10,000 CIFAR-10 test images during training (epoch 78). The training loop stores it in the checkpoint as `best_prec`, and section 4 prints it from there.

Sections 1 and 4 to 9 of the notebook were executed from the released checkpoint for this export. Sections 2 and 3 (initialization from the plain 4-bit model and 100 epochs of fine-tuning) were not run for it, and the training log of section 3 is left out of the notebook and the PDF.

## Checkpoint

Checkpoints are too large for git. They are GitHub Releases of this repository:

| Model | Release tag | Path the notebook expects |
|---|---|---|
| 4-bit VGG16 with the squeezed layer | `vgg16-squeeze8-v1` | `result/VGG16_quant_squeeze/model_best.pth.tar` |
| Plain 4-bit VGG16, starting point of the fine-tuning (section 2) | `vgg16-4bit-v1` | `result/VGG16_quant_4bit/model_best.pth.tar` |

```
gh release download vgg16-squeeze8-v1 -p "model_best.pth.tar" -D result/VGG16_quant_squeeze/
```

`data/` (CIFAR-10, downloaded by torchvision) and `result/` are not committed.

## Run

To reproduce the outputs of the export: open the notebook, run section 1, skip sections 2 and 3, then run sections 4 to 9. To retrain, download `vgg16-4bit-v1` as well and run every section in order.

Text files for the RTL simulation:

```
python gen_stimulus.py
```

This rewrites `activation.txt`, `weight_kij0.txt` to `weight_kij8.txt`, `psum.txt` and `out.txt` in `../hardware/sim/`. It uses image 0 of the first test batch, the same image as section 7 of the notebook, and stops if the integer model differs from the network by 1e-3 or more. Running it from the released checkpoint reproduces the committed files byte for byte.
