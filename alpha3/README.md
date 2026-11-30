# Alpha 3: Hardware-Aware Group-Sparsity Training

Fine-tuning the squeezed VGG16 with a group-lasso penalty shapes the activation sparsity of `features[27]` into whole zero vectors, the granularity Alpha 2's zero-vector skip removes in hardware. At λ = 1e-2 with 30 epochs (90.77% accuracy), 59% of the real activation vectors become all-zero. On the unmodified Alpha 1 + Alpha 2 RTL this cuts layer cycles by **20%** (`1,451 → 1,164`), on-chip SRAM ops by **50%** (`408 → 204`), and active MACs by **84%** (`4,304 → 678`). All RTL outputs are bit-exact. The hardware is unchanged; only the model changes.

## Motivation: Alpha 2 only skips padding

Alpha 2 skips an activation vector (one spatial position, 8 channels = one 32-bit word = one array cycle) only when all 8 channels are zero. On the original model:

| Input of `features[27]`, whole CIFAR-10 test set | Value |
|---|---:|
| Zero elements in the real 4×4×8 input | 52.8% |
| All-zero vectors among the 16 real positions | **2.7%** |
| Images with no all-zero real vector | 8,389 / 10,000 |

On every RTL-simulated image, the 20 skipped vectors are exactly the 20 padding positions (`nz_count = 16`). The zeros are scattered across channels, so the cycle-level skip never uses them; only Alpha 2's PE gating gets a power benefit from them.

## Method

Each spatial position's 8-channel vector is one group. During fine-tuning (`software/finetune_gl.py`), the loss becomes

```
loss = CE + λ · mean_batch( Σ_pos ‖x[:, pos]‖₂ )      x = input of features[27]  [B, 8, 4, 4]
```

The penalty drives whole vectors toward zero, and anything below `act_alpha / 30` quantizes to 0. Fine-tuning starts from the `vgg16-squeeze8-v1` checkpoint: SGD, lr 5e-3, cosine schedule, 30 epochs (about 4 minutes per λ on one GPU). The last epoch is always the one reported; no checkpoint is picked by test accuracy.

λ sets the trade-off. Larger λ zeroes more vectors and costs more accuracy. λ = 1e-2 is the largest value that stays above 90%, so it is the reported model.

Why 30 epochs: a first sweep at 15 epochs stopped while accuracy was still climbing after the early drop and training CE was still falling. At 30 epochs every λ ends with more all-zero vectors, and for λ ≤ 1e-2 accuracy stays the same or improves. For example, at λ = 1e-2 accuracy goes from 90.47% to 90.77% and all-zero vectors from 54.2% to 59.3%. The 15-epoch results are archived in `software/result/e15/`.

## Results

Accuracy and sparsity cover the full test set with TF32 off, the same setting as the verification notebook. RTL numbers are means over test images 0–7 on `hardware/tb/core_alpha2_tb.v` with `PIPE=1 FUSED_RELU=1` (Alpha 1 + Alpha 2), and every run passes the bit-exact checks.

| Model | λ | Test acc | All-zero real vectors | RTL active MACs | RTL cycles | RTL SRAM ops |
|---|---|---:|---:|---:|---:|---:|
| Alpha 1 + 2 baseline | 0 | 91.91% | 2.7% | 4,304 | 1,451 | 408 |
| | 1e-3 | 91.74% | 20.2% | 2,422 | 1,408 | 378 |
| | 3e-3 | 91.35% | 38.5% | 1,363 | 1,287 | 291 |
| **Alpha 1 + 2 + 3 (final)** | **1e-2** | **90.77%** | **59.3%** | **678 (−84%)** | **1,164 (−20%)** | **204 (−50%)** |
| | 3e-2 | 87.11% | 79.2% | 331 | 1,042 | 117 |

![Trade-off](figs/alpha3_tradeoff.png)

With the final model, layer latency is 1,164 cycles at 192.83 MHz = 6.04 µs. That is **2.70×** faster than vanilla (16.29 µs), up from 2.17× with Alpha 1 + 2.

Notes:
- Total cycles fall less than MACs because kernel loading, array drain and per-kij overhead do not depend on the number of vectors.
- At λ = 3e-2 the penalty dominates, and longer training trades accuracy for sparsity (88.04% → 87.11% from 15 to 30 epochs). That λ is too strong for this layer.
- Accuracy moves a few tenths of a point with TF32 on/off, because 4-bit rounding sits near decision boundaries. The table uses TF32 off, which matches CPU FP32 within 0.01 points (original model: 91.91% TF32 off, 91.92% CPU, 92.05% TF32 on). The 92.15% in Part 1 is the TF32 value saved at the end of training on a different GPU.
- The baseline's 4,304 active MACs differ from the Alpha 2 table's 3,142 because that table reports test image 0 only. Cycles and SRAM ops match (1,451 / 408) because, on the original model, every image skips exactly the 20 padding vectors (`nz_count = 16`). Active MACs also depend on element-level zeros inside the computed vectors, and those vary by image (2,705 to 5,988 on images 0–7).

## How to run

The CIFAR-10 copy (`software/data/`) and checkpoints (`software/result/`) are git-ignored. The original checkpoint goes to `software/result/VGG16_quant_squeeze/model_best.pth.tar`.

```bash
cd alpha3/software
python baseline_stats.py --out result/baseline_stats.json        # Step 0: test-set sparsity
python finetune_gl.py --lam 1e-2                                  # Step 1: final model (30 epochs) -> result/gl_0.01/
python baseline_stats.py --ckpt result/gl_0.01/checkpoint.pth.tar --out result/gl_0.01/stats.json

cd ../hardware                                                    # Step 3: unmodified Alpha 2 RTL
python run_hw.py --ckpt ../software/result/VGG16_quant_squeeze/model_best.pth.tar --tag baseline
python run_hw.py --ckpt ../software/result/gl_0.01/checkpoint.pth.tar --tag gl_0.01

cd ../software && python summarize.py                             # table + figs/alpha3_tradeoff.png
python poster_figs.py                                             # poster: figs/alpha3_skipmap.png, alpha3_curve.png
```

`summarize.py` and `poster_figs.py` read every `result/gl_<λ>/` and `hardware/runs/<tag>/`, so run Steps 1–3 for each λ in the sweep (1e-3, 3e-3, 1e-2, 3e-2) first.

`run_hw.py` writes each image's stimulus and log to `hardware/runs/<tag>/img<k>/`, so the files in the top-level `hardware/` are never overwritten.

## Files

| Path | What it is |
|---|---|
| `software/a3_common.py` | Data, model loading, group-lasso penalty, sparsity counters matching the Alpha 2 testbench |
| `software/baseline_stats.py` | Test-set accuracy and sparsity of one checkpoint |
| `software/finetune_gl.py` | Group-lasso fine-tuning |
| `software/summarize.py` | Sweep table and figure |
| `software/poster_figs.py` | Poster figures: skip map of test image 0, accuracy vs. zero-vector curve |
| `software/models/`, `gen_stimulus.py`, `VGGNet_Squeezed_8x8.ipynb` | Copied from `software/`, unchanged |
| `hardware/run_hw.py` | Stimulus generation plus RTL simulation per image |
