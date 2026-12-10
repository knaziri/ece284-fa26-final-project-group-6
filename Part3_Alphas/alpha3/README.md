# Alpha 3: Sparsity-Aware Training

## Idea

Alpha 2 skips an activation vector (one input pixel of `features[27]`: 8 channels, one 32-bit word, one array cycle) only when all 8 channels are zero. In the original model 52.8% of the real input values are zero, but only 2.7% of the real vectors are all-zero, so on every simulated image Alpha 2 skips only the 20 padding vectors.

We fine-tune the model with a group-lasso term in the loss. Each pixel's 8-channel vector is one group:

```
loss = CE + λ · mean_batch( Σ_pos ‖x[:, pos]‖₂ )      x = input of features[27]  [B, 8, 4, 4]
```

The gradient of each group term has unit norm, so the 8 channels of a vector shrink together. The ReLU before the layer and the 4-bit quantizer then turn whole vectors into exact zeros, and the unmodified Alpha 1 + 2 hardware skips them.

At λ = 1e-2 (30 epochs, 90.77% accuracy), 59% of the real vectors are all-zero. On the unmodified Alpha 1 + 2 RTL this cuts the layer's cycles by **20%** (1,451 → 1,164), on-chip SRAM operations by **50%** (408 → 204) and active MACs by **84%** (4,304 → 678). All outputs are bit-exact.

## Type

Both. The software part trains the model. The hardware part is the unmodified Alpha 1 + 2 design, run on the stimulus of the Alpha 3 model.

## Files

```
alpha3/
├── README.md
├── figs/          alpha3_tradeoff.png (sweep), alpha3_skipmap.png (image 0), alpha3_curve.png
├── software/
│   ├── a3_common.py       data, model loading, group-lasso penalty, sparsity counters (same counting as the testbench)
│   ├── finetune_gl.py     group-lasso fine-tuning (the loss above)
│   ├── baseline_stats.py  test-set accuracy and sparsity of one checkpoint
│   ├── summarize.py       sweep table and figs/alpha3_tradeoff.png
│   ├── poster_figs.py     figs/alpha3_skipmap.png and figs/alpha3_curve.png
│   ├── gen_stimulus.py    writes the testbench text files for one checkpoint and test image
│   └── models/            model definitions, copied from Part1_Vanilla/software, unchanged
└── hardware/
    ├── verilog/           Alpha 1 + 2 RTL (15 files, unchanged) + core_tb.v
    ├── sim/               filelist + text files of the λ = 1e-2 model, test image 0
    └── run_hw.py          runs any checkpoint on the RTL, image by image
```

Not committed (git-ignored, written by the commands below): `software/data/` (CIFAR-10), `software/result/` (checkpoints, training history, test-set stats) and `hardware/runs/` (per-image stimulus, logs and `summary.json`).

`hardware/verilog/core_tb.v` is the Alpha 2 testbench with two defaults changed: `PIPE=1` (Alpha 1 pipelining on) and `FUSED_RELU=1`. Nothing else in the RTL or the testbench changes.

## How to run

Hardware:

```
cd Part3_Alphas/alpha3/hardware/sim
iveri filelist      # iverilog -o compiled -c filelist
irun                # vvp compiled
```

It prints:

```
Hardware Zero-Vector Detector (kij=0): 8/36 non-zero, 28 skipped (77.8%)
psum check: 72/72 computed matched, 252/252 skipped verified zero
 1-th ... 16-th output featuremap Data matched! :D
stored ReLU outputs in PMEM: all 16 matched
total simulated cycles             :   1197
Total on-chip dataflow SRAM ops    :    227
Active non-zero MAC multiplies     :    504
No error detected
```

With the original model, the same image has 16 of 36 vectors non-zero and takes 1,451 cycles.

Software (needs PyTorch, torchvision and matplotlib). CIFAR-10 is downloaded to `software/data/` on first use. Start from the Part 1 checkpoint (GitHub Release `vgg16-squeeze8-v1`, see `Part1_Vanilla/software/README.md`):

```
cd Part3_Alphas/alpha3/software
gh release download vgg16-squeeze8-v1 -p "model_best.pth.tar" -D result/VGG16_quant_squeeze/

# 1. test-set accuracy and sparsity of the original model
python baseline_stats.py --out result/baseline_stats.json

# 2. fine-tune each λ (30 epochs, about 4 min per λ on one GPU) and measure it on the test set
for lam in 0.001 0.003 0.01 0.03; do
  python finetune_gl.py --lam $lam                                   # -> result/gl_<λ>/
  python baseline_stats.py --ckpt result/gl_$lam/checkpoint.pth.tar --out result/gl_$lam/stats.json
done

# 3. run every model on the RTL, test images 0 to 7 -> hardware/runs/<tag>/summary.json
cd ../hardware
python run_hw.py --ckpt ../software/result/VGG16_quant_squeeze/model_best.pth.tar --tag baseline
for lam in 0.001 0.003 0.01 0.03; do
  python run_hw.py --ckpt ../software/result/gl_$lam/checkpoint.pth.tar --tag gl_$lam
done

# 4. table and figures
cd ../software
python summarize.py        # sweep table, figs/alpha3_tradeoff.png
python poster_figs.py      # figs/alpha3_skipmap.png, figs/alpha3_curve.png

# 5. (optional) rewrite the text files in hardware/sim from the λ = 1e-2 model, test image 0
python gen_stimulus.py --ckpt result/gl_0.01/checkpoint.pth.tar
```

Fine-tuning uses SGD, lr 5e-3, cosine schedule, 30 epochs. The last epoch is always the one reported. Step 5 reproduces the committed `hardware/sim` files byte for byte from our λ = 1e-2 checkpoint. A retrained model can differ slightly (GPU nondeterminism), and then so do these files and the numbers below.

Where the numbers in the table come from: accuracy and all-zero vectors from `result/baseline_stats.json` and `result/gl_<λ>/stats.json` (printed by `summarize.py`); active MACs, cycles and SRAM ops from the `mean over 8 images` line that `run_hw.py` prints (also in `hardware/runs/<tag>/summary.json`).

## Result

Accuracy and sparsity: full CIFAR-10 test set, FP32 evaluation. RTL columns: mean over test images 0 to 7 on the Alpha 1 + 2 design. Every RTL run is bit-exact.

| Model | λ | Test acc | All-zero real vectors | Active MACs | Cycles | SRAM ops |
|---|---|---:|---:|---:|---:|---:|
| Alpha 1 + 2 | 0 | 91.91% | 2.7% | 4,304 | 1,451 | 408 |
| | 1e-3 | 91.74% | 20.2% | 2,422 | 1,408 | 378 |
| | 3e-3 | 91.35% | 38.5% | 1,363 | 1,287 | 291 |
| **Alpha 1 + 2 + 3** | **1e-2** | **90.77%** | **59.3%** | **678 (−84%)** | **1,164 (−20%)** | **204 (−50%)** |
| | 3e-2 | 87.11% | 79.2% | 331 | 1,042 | 117 |

![Trade-off](figs/alpha3_tradeoff.png)

λ = 1e-2 is the largest λ that keeps accuracy above 90%. At 192.83 MHz the layer takes 6.04 µs, 2.70× faster than vanilla (16.29 µs), compared with 2.17× for Alpha 1 + 2.