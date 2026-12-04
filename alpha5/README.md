# Alpha 5: Finer-Grained Sparsity with Compressed Activation Memory

At the poster session the professor pointed at the 8×8 array and asked (paraphrased): what happens
when sparsity is *finer than a whole 8-channel vector* — say two vertically adjacent zero entries in
one column and two in the next — and **how is memory handled for the rest**? Alpha 5 is a direct answer:
a **synthesizable activation decompressor** that stores each real activation vector as only its non-zero
**2-channel groups** plus a tiny bitmap, generates the padding border from address logic, and rebuilds
the exact vector in hardware before L0 — **one vector per cycle, bit-exact, with zero changes to any
existing file** (`corelet.v` and every array/FIFO/SRAM module are reused unmodified; the new work is one
decompressor module plus a thin core wrapper).

## The question, honestly: what a weight-stationary array can and cannot skip

Array mapping: **row = input channel, column = output channel, each PE holds a weight**. Two readings of
"two adjacent zeros per column":

1. **Weights (the literal picture).** Scattered zero PEs that differ column-to-column are *weight*
   sparsity. A weight-stationary array can only **gate** them (Alpha 2's `zero_gate` already does — a
   power saving, no cycles); the array shape is fixed, so there is no cycle or geometry win.
2. **Activations (the memory angle).** Within one 8-channel activation vector only some channel groups
   are zero. This is the Alpha 2/3 lineage and the one with a payoff on the *memory* side.

**What a WS array fundamentally cannot do:** turn sub-vector activation sparsity into fewer *array*
cycles — all 8 input channels of a position enter in one shared time-step. So Alpha 5 is a **memory /
SRAM-traffic** optimization, not a cycle one; Alpha 1/2/3 own the cycle/compute side.

## Compressed memory format (grp = 2), padding excluded

`features[27]` is a 4×4 map padded to 6×6, i.e. **16 real positions and a 20-position zero border**. A
real design does not store the border — it generates it from address logic — so Alpha 5 does the same:
the decompressor emits a zero vector for every padding `(r,c)` with no mask and no stored data, and only
the 16 interior positions carry a mask + data. Each real vector is 8 channels × 4 bits = one 32-bit word
split into `NG = 4` groups of `grp = 2` channels (`GW = 8` bits). Two word-aligned streams live in the
(reused) 32-bit activation SRAM:

```
 real position -> 4-bit non-zero-group bitmap + only its non-zero 8-bit groups
   vector with groups {0,3} non-zero  ->  mask = 1001 ,  data = g0(8b), g3(8b)

   mask stream :  8 masks / 32-bit word   (16 real positions -> 2 words)
   data stream :  4 groups / 32-bit word  (non-zero groups only)
```

`act_decompressor.v` walks `(r,c)`: padding → zero vector; real → it pops `popcount(mask)` groups from a
two-word data buffer and a small mux places them into the set slots, filling the rest with zeros. It
emits **one reconstructed vector per cycle** (masks preload while the leading padding emits; the data
buffer is topped up by one pipelined SRAM read per cycle), so the feed is no slower than the vanilla
XMEM→L0 stage. Output is bit-identical to the uncompressed activation, so every psum is bit-exact.
`core_a5.v` splices it into the XMEM→L0 path; with `act_decomp = 0` it is byte-for-byte the vanilla
`core.v` (verified).

## Results on real `features[27]` activations

Measured by `hardware/run_images.py` on **8 real CIFAR-10 test images** (activations dumped from the
squeezed checkpoint, `best_prec 92.15%`), **all bit-exact, 0 errors**. Baselines: *vanilla* stores all 36
vectors including the zero border; *padding-free* stores only the 16 interior vectors (border from
address logic) — the fair baseline a real design uses; *Alpha 2* already skips the padding/zero vectors
on **reads** but still stores the full 36.

**Group-zero fraction over the 16 real positions only** (mean over 8 images) — padding excluded:

| grp | real group-zero | note |
|---|---:|---|
| 1 (per channel) | 45.7% | catches scattered element zeros, but 8 mask bits/position |
| 2 (the "two adjacent" grain) | **22.1%** | the granularity the group-lasso below targets |
| 4 | 3.1% | a 4-channel group is almost never fully zero |

**Activation storage (32-bit words), mean over 8 images:**

| | vanilla | padding-free | Alpha 2 (store / read) | Alpha 5 grp 1 / 2 / 4 |
|---|---:|---:|---:|---:|
| words stored | 36 | 16 | 36 / — | **13.2 / 14.9 / 16.5** |
| words read per kij | 36 | 16 | — / 16 | 13.2 / 14.9 / 16.5 |
| saving vs **vanilla** | — | 56% | — | 63% / 59% / 54% |
| saving vs **padding-free** | — | — | — | **+17% / +7% / −3%** |
| feed cycles (9 kij) | 342 | — | — | **342 (= vanilla)** at every grp |

**Reading these numbers honestly.** Against a real **padding-free** baseline the saving on the *current*
(non-retrained) model is small: **+17% at grp 1, +7% at grp 2, and grp 4 is actually larger** than
padding-free because a 4-channel group is essentially never all-zero and the bitmap is pure overhead. The
large "−50%+" looking figures are only against vanilla, i.e. they come almost entirely from **not storing
the padding border**, which a real design would not store anyway. Alpha 5's distinctive property is that
it is the only option that compresses *storage* below padding-free (Alpha 2 shrinks reads but still
stores 36), and it does so at **no extra feed cycles** (one vector per cycle). Array compute is bit-exact
and unchanged. This is the un-retrained picture; with the grp-2 group-lasso model (trained below) the
footprint collapses to **3.6 words (+77% vs padding-free)** — the regime where Alpha 5 clearly wins.

> **The grp-2 group-lasso model delivers the real-data saving (now trained).** On the baseline model only
> 22.1% of 2-channel groups are zero, so grp-2 compression barely beats padding-free. The win grows when
> training concentrates the sparsity into whole 2-channel groups. `software/finetune_gl2.py` extends Alpha
> 3's group-lasso to a 2-channel-group penalty; we fine-tuned the squeezed checkpoint on a Colab T4 GPU (30
> epochs/run, λ ∈ {1e-3, 3e-3, 1e-2, 3e-2}, plus a grp-8 run reproducing Alpha 3) and measured every
> checkpoint on the **full 10k test set** for accuracy and group-zero (`software/results.json`), then the
> same `dump_acts.py --ckpt <ckpt>` + `run_images.py` 8-image flow for the hardware footprint. The largest
> grp-2 λ that holds test accuracy ≥ 90% is **λ = 1e-2**:
>
> | model | λ | test acc | grp-2 group-zero (real) | Alpha 5 words (of 16 real) | saving vs padding-free |
> |---|---|---:|---:|---:|---:|
> | squeeze baseline (measured) | — | 91.93% | 22.1% | 14.9 | +7% |
> | Alpha 3 (grp-8 lasso) model | 1e-2 | 90.48% | 83.6% | 5.0 | **+69%** |
> | **Alpha 5 grp-2 lasso** | **1e-2** | **90.01%** | **91.8%** | **3.6** | **+77%** |
>
> With the grp-2 lasso the 2-channel group-zero rate jumps from 22.1% to **91.8%** (test accuracy 91.93% →
> 90.01%, both measured by `run_images.py`/`results.json`), and Alpha 5's footprint drops from 14.9 to
> **3.6 of 16 real words — a +77% saving over a padding-free design** — still bit-exact and still one vector
> per cycle (feed 342 = vanilla). The grp-2 penalty beats the grp-8 (Alpha 3) penalty at the same λ (3.6 vs
> 5.0 words) because it concentrates zeros at exactly the 2-channel grain the compressor exploits.
> (Group-zero here is the 8-image `run_images` figure, matching the baseline row; the full-10k rates in
> `results.json` are 90.3% / 84.5% / 28.7%. Larger λ compresses further but costs accuracy: λ=3e-2 reaches
> 97% grp-2-zero at only 66.9% accuracy.)
>
> The Alpha 3 row is our **re-run** of the grp-8 lasso (λ=1e-2) on a Colab T4; `alpha3/README` reports
> 90.77% from the original run — the difference is run-to-run variation.
>
> The grp-2 model also drives **67.3% of whole 8-channel vectors to zero** (`results.json`), more than the
> grp-8 re-run's 60.1%, so it helps **Alpha 2's whole-vector skipping** too, not just Alpha 5's sub-vector
> compression.

## Verification

- **Bit-exact, 0 errors** on all 8 real test images at `grp ∈ {1, 2, 4}` (`run_images.py`): raw psum
  SRAM (324 words), the 16 SFU outputs, and the stored ReLU outputs all match the exact-integer golden,
  and the feed is **342 cycles = vanilla** at every grp.
- **Decompressor unit test** (`sim/decomp_tb.v`): all 36 vectors (16 real + 20 generated padding)
  reconstructed bit-exact in 36 cycles, on synthetic and real stimulus.
- **`act_decomp = 0` ≡ vanilla**: `./run_a5.sh bypass` reproduces the Part 1 golden exactly (total 2078).
- **Regressions all pass, unchanged** (Alpha 5 adds only new files): `hardware/core_tb.v`, Alpha 1
  (`tb/alpha1_cfg.v`), Alpha 2 (`tb/core_alpha2_tb.v`), Alpha 4 (`run_tiled.sh` 8×8/16×16/20×12/32×32),
  and the Part 2 regression.
- **Group-lasso training measured** (`software/finetune_gl2.py`, Colab T4, 30 epochs/run): the chosen
  grp-2 model (λ=1e-2) and the grp-8 model are **bit-exact at grp ∈ {1, 2, 4}** on all 8 images, feed 342.
  Full per-model accuracy and group-zero over the 10k test set are in `software/results.json`.

## Limitations

- **No array-cycle win from sub-vector sparsity** — fundamental to a weight-stationary array.
- On the un-retrained model the footprint saving over a padding-free baseline is small (≤17%); it becomes
  substantial only with the grp-2 group-lasso model (trained on a Colab T4), which lifts it to **+77%** at
  ≥90% test accuracy — see the results table above.
- Only the activation path is compressed; weights are loaded as in Part 1.
- FPGA Fmax/area/power are those of Part 1 for `corelet` (unchanged); the new logic is a small
  decompressor FSM outside the array (not synthesized through Quartus here).

## Files

| Path | What it is |
|---|---|
| `hardware/verilog/act_decompressor.v` | Synthesizable decompressor: padding from (r,c), bitmap + non-zero groups → exact vector, one per cycle (param `grp`). |
| `hardware/verilog/core_a5.v` | Part 1 core with the decompressor in the XMEM→L0 path (`act_decomp`; reuses `corelet` unmodified). |
| `hardware/sim/core_a5_tb.v` | Alpha 5 testbench; `-DA5_BYPASS` gives the vanilla regression. |
| `hardware/sim/decomp_tb.v` | Decompressor unit test (reconstruction vs. uncompressed). |
| `hardware/sim/run_a5.sh`, `filelist` | `./run_a5.sh {synthetic|real|bypass} ...` — generate + compile + simulate. |
| `hardware/run_images.py` | Real-image sweep; aggregates group-zero, footprint (vs vanilla / padding-free) and cycles. |
| `software/gen_fine.py` | NumPy-only: uncompressed + padding-free compressed streams + exact-integer golden + stats. |
| `software/dump_acts.py` | Dumps real integer `features[27]` activations/weights (torch), with the err < 1e-3 check. |
| `software/finetune_gl2.py` | Fine-grained (`grp`-channel) group-lasso fine-tuning, extending Alpha 3 (GPU). |

## How to run

```bash
# synthetic bring-up (no torch needed)
cd alpha5/hardware/sim && ./run_a5.sh synthetic 1 0.6 2      # -> "No error detected", feed = 342
./run_a5.sh bypass                                           # act_decomp=0 == vanilla

# real features[27] activations (needs torch + the squeeze checkpoint + CIFAR-10)
cd alpha5/software && python dump_acts.py --ckpt <path>/model_best.pth.tar --out-dir acts
cd ../hardware && python run_images.py --acts-dir ../software/acts --grp 2
```
