# Alpha 5: Finer-Grained Sparsity with Compressed Activation Memory

At the poster session the professor pointed at the 8×8 array and asked (paraphrased): what happens
when sparsity is *finer than a whole 8-channel vector* — say two vertically adjacent zero entries in
one column and two in the next — and **how is memory handled for the rest**? He called it a hard
question. Alpha 5 is a direct, honest answer: a **real RTL activation decompressor** that stores each
activation vector as only its non-zero **2-channel groups** plus a tiny bitmap, and rebuilds the exact
vector in hardware before L0. On real `features[27]` activations it cuts the activation memory footprint
and XMEM read traffic in half, bit-exact, with **zero changes to any existing file** — `corelet.v` and
every array/FIFO/SRAM module are reused unmodified; the new work is one decompressor module plus a thin
core wrapper.

## The question, honestly: what a weight-stationary array can and cannot skip

Array mapping: **row = input channel, column = output channel, each PE holds a weight**. Two readings of
"two adjacent zeros per column":

1. **Weights (the literal picture).** Scattered zero PEs that differ column-to-column are *weight*
   sparsity. A weight-stationary array can only **gate** them (Alpha 2's `zero_gate` already does — a
   power saving, no cycles), because the array shape is fixed and weights are stationary. There is no
   cycle or geometry win to be had here.
2. **Activations (the memory angle).** Within one 8-channel activation vector, only some channel groups
   are zero. This is the Alpha 2/3 lineage and the one with a real payoff — on the *memory* side.

**What a WS array fundamentally cannot do:** turn sub-vector activation sparsity into fewer *array*
cycles. All 8 input channels of a spatial position enter the array in **one shared time-step**; you
cannot present "6 of 8 rows" in a cycle. So partial-channel zeros never shorten the array. Alpha 2
already removes the only cycle win available (skipping a vector when *all* 8 channels are zero).

**What it can do — the professor's "memory for the rest":** store the activations **compressed** and
decompress them in hardware just before L0. The compression tracks sparsity at a **2-channel** grain
(his "two adjacent entries"), so it shrinks memory and SRAM traffic with the sub-vector sparsity that
the array itself cannot exploit. That is exactly Alpha 5.

## Compressed memory format (grp = 2)

Each spatial vector is 8 channels × 4 bits = one 32-bit word, split into `NG = 4` groups of `grp = 2`
channels (`GW = 8` bits each). A vector keeps a 4-bit **non-zero-group bitmap** and only the data of its
non-zero groups. Two word-aligned streams live in the (reused) 32-bit activation SRAM:

```
 uncompressed (vanilla): every vector is one stored word, zeros included
   word = [ g3=ch7,ch6 | g2=ch5,ch4 | g1=ch3,ch2 | g0=ch1,ch0 ]            32 b, always

 compressed (Alpha 5): bitmap + only the non-zero groups
   vector with groups {0,3} non-zero  ->  mask=1001 ,  data = g0(8b), g3(8b)

   mask stream :  8 masks / 32-bit word   | m0 m1 m2 m3 m4 m5 m6 m7 | m8 ... |
   data stream :  4 groups / 32-bit word  | g  g  g  g | g  g  g  g | ...    |   (non-zero groups only)
```

`act_decompressor.v` walks the masks; for each set group it pulls the next data group and places it at
its channels, filling the rest with zeros, and emits the **bit-identical** 32-bit vector with an L0
write strobe. Because L0 and the array see exactly the vanilla vectors, every psum is **bit-exact**. The
decompressor keeps only two one-word buffers (O(1) state), so it is cheap and scales to any layer.

`core_a5.v` splices the decompressor into the XMEM→L0 path of the Part 1 core. With `act_decomp = 0`
it is byte-for-byte the vanilla `core.v` (verified); with `act_decomp = 1`, pulsing `a5_start` makes the
decompressor drive the XMEM reads and feed L0.

## What it saves (and what it costs)

Measured by `hardware/run_images.py` on **8 real CIFAR-10 test images** (features[27] activations dumped
from the squeezed checkpoint, `best_prec 92.15%`), `grp = 2`, **all bit-exact, 0 errors**:

| Metric (per layer, mean over 8 images) | Vanilla | Alpha 5 (grp 2) | Change |
|---|---:|---:|---:|
| Activation storage (32-bit words) | 36 | **17.9** | **−50.3%** |
| Activation storage (bits) | 1152 | **572** | **−50.3%** |
| XMEM reads for the activation feed (per kij) | 36 | **17.9** | **−50.3%** |
| Non-zero 2-channel groups (of 144) | 144 | **50** | 65% are zero |
| Array execute + psum/ReLU result | baseline | **identical** | **bit-exact** |
| Activation-feed cycles (per layer, 9 kij) | 342 | 1148 | +806 (see below) |

**The honest cost:** the reference decompressor is *serial* — it places one group and does one SRAM read
per cycle — so the XMEM→L0 **feed stage** takes longer even though it issues half as many SRAM reads.
This is controller overhead in the feed stage only; it never touches the array's critical path, the
decoder has O(1) state, and in a pipelined controller the feed overlaps the previous kij's
execute/drain/SFU. The contribution is a **memory + SRAM-traffic** optimization (the professor's
question), not a cycle optimization — Alpha 1/2/3 already own the cycle/compute side.

### Group size is a knob; grp = 2 is the memory sweet spot

Mean over the same 8 real images (all bit-exact):

| grp | 2-ch/1-ch/4-ch group-zero | stored words (of 36) | memory saving | feed cycles |
|---|---:|---:|---:|---:|
| 1 (per channel) | 75.9% | 18.2 | 49.4% | 1334 |
| **2 (the professor's "two adjacent")** | **65.4%** | **17.9** | **50.3%** | 1148 |
| 4 | 56.9% | 18.5 | 48.6% | 994 |

Finer groups (grp 1) catch more zeros but pay a bigger bitmap; coarser groups (grp 4) need fewer control
cycles but a group is zero less often. **grp = 2 minimizes the stored footprint** — the professor's
"two vertically adjacent entries" is, empirically, the best granularity for this layer.

Per-image footprint (grp 2): non-zero groups range 37–60 / 144 and stored words 15–20 / 36, tracking each
image's activation sparsity (44–97 of 128 real activations non-zero).

## Verification

- **Bit-exact, 0 errors** on all 8 real test images at `grp ∈ {1, 2, 4}` (`run_images.py`): the raw psum
  SRAM (324 words), the 16 SFU outputs, and the stored ReLU outputs all match the exact-integer golden.
- **Decompressor unit test** (`sim/decomp_tb.v`): all 36 vectors reconstructed bit-exact from the
  compressed streams, on both synthetic and real stimulus.
- **`act_decomp = 0` ≡ vanilla**: `./run_a5.sh bypass` feeds uncompressed activations through `core_a5`
  and reproduces the Part 1 golden exactly — the wrapper changes nothing when disabled.
- **Regressions all pass, unchanged** (Alpha 5 adds only new files): `hardware/core_tb.v`, Alpha 1
  (`tb/alpha1_cfg.v`), Alpha 2 (`tb/core_alpha2_tb.v`), Alpha 4 (`run_tiled.sh` 8×8/16×16/20×12/32×32),
  and the Part 2 regression (`part2/.../run_part1_regression.sh`).

## Fine-grained group-lasso (software side)

`software/finetune_gl2.py` extends Alpha 3's group-lasso to a `--grp`-channel group penalty
(`sum_pos sum_group ‖x[:, group, pos]‖₂`); `--grp 8` reproduces the Alpha 3 penalty exactly, `--grp 2`
drives *2-channel* groups to zero, which directly shrinks the compressed footprint above. The training
harness (data, model, eval) is reused from `alpha3/software` unmodified, and it writes a checkpoint in
the squeeze format so `dump_acts.py --ckpt <ckpt>` + `run_images.py` measure the resulting footprint and
accuracy with the same flow used above.

> **Status.** Per the agreed split, the RTL and the bit-exact memory results above are complete and
> measured here. The group-lasso *accuracy vs. footprint* sweep (keeping accuracy ≥ 90%, and the run on
> the Alpha 3 group-8 model) requires GPU training and is produced with `finetune_gl2.py` on the training
> machine; drop its `acc` / `group_zero_frac` rows into the table below when available:
>
> | model | λ | test acc | 2-ch group-zero | stored words (of 36) | memory saving |
> |---|---|---|---|---|---|
> | squeeze baseline (measured) | — | 92.15% | 65.4% | 17.9 | 50.3% |
> | Alpha 3 (grp-8 lasso) model | 1e-2 | _run_ | _run_ | _run_ | _run_ |
> | Alpha 5 grp-2 lasso | _sweep_ | _≥90%_ | _higher_ | _lower_ | _higher_ |

## Limitations

- **No array-cycle win from sub-vector sparsity** — fundamental to a weight-stationary array (shared
  row time-step). Alpha 5 is a memory/traffic optimization; the feed stage costs extra controller cycles.
- The reference decompressor is serial (one group/one SRAM read per cycle). A prefetching variant that
  emits one vector per cycle would bring the feed cycles back near vanilla; it is left as future work.
- Only the activation path is compressed; weights are loaded as in Part 1.
- FPGA Fmax/area/power are those of Part 1 for `corelet` (unchanged); the new logic is a small
  decompressor FSM outside the array.

## Files

| Path | What it is |
|---|---|
| `hardware/verilog/act_decompressor.v` | Synthesizable decompressor: bitmap + non-zero groups → exact vector (param `grp`). |
| `hardware/verilog/core_a5.v` | Part 1 core with the decompressor spliced into XMEM→L0 (`act_decomp`, reuses `corelet` unmodified). |
| `hardware/sim/core_a5_tb.v` | Alpha 5 testbench over the unmodified core; `-DA5_BYPASS` gives the vanilla regression. |
| `hardware/sim/decomp_tb.v` | Decompressor unit test (reconstruction vs. uncompressed). |
| `hardware/sim/run_a5.sh`, `filelist` | `./run_a5.sh {synthetic|real|bypass} ...` — generate + compile + simulate. |
| `hardware/run_images.py` | Runs the real-image sweep and aggregates footprint / cycles / pass-fail. |
| `software/gen_fine.py` | NumPy-only: uncompressed + compressed streams + exact-integer golden + memory stats. |
| `software/dump_acts.py` | Dumps real integer `features[27]` activations/weights (torch), with the err < 1e-3 check. |
| `software/finetune_gl2.py` | Fine-grained (`grp`-channel) group-lasso fine-tuning, extending Alpha 3. |

## How to run

```bash
# synthetic bring-up (no torch needed)
cd alpha5/hardware/sim && ./run_a5.sh synthetic 1 0.6 2      # -> "No error detected"
./run_a5.sh bypass                                           # act_decomp=0 == vanilla

# real features[27] activations (needs torch + the squeeze checkpoint + CIFAR-10)
cd alpha5/software
python dump_acts.py --ckpt <path>/model_best.pth.tar --out-dir acts      # 8 images
cd ../hardware && python run_images.py --acts-dir ../software/acts --grp 2
```
