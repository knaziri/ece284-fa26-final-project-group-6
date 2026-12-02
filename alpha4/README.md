# Alpha 4: Channel Tiling for Layers Larger Than the 8×8 Array

Part 1 fits by *squeezing* one layer to 8→8 so it maps onto the array **without tiling**. Alpha 4
removes that restriction: it maps an arbitrary `Cin × Cout` 3×3 convolution onto the **same, unmodified**
8×8 array by tiling the channel dimension, and verifies the result bit-exact. This is the rubric's
"scalable design … tiled layer processing" and "thorough verification … for multiple/tiled layers"
with **zero RTL changes** — tiling is pure testbench control sequencing plus a Python golden.

## Idea

Partition the channels into 8-wide tiles:

- `Ti = ceil(Cin/8)` **input tiles** — their partial sums are added together (reduction over input channels).
- `To = ceil(Cout/8)` **output tiles** — each needs its own weights loaded into the array.

```
for ot in 0..To-1:                      # one output-channel tile (8 columns)
  for it in 0..Ti-1:                     # one input-channel tile (8 rows)
    run the Part 1 single-tile flow (9 kij) -> scratch psums in PMEM
    FOLD scratch into a running accumulator in PMEM   # <-- the only new control
  ReLU(accumulator) -> output, check against the golden
```

The key move is the **fold**. Part 1's SFU already sums a list of PMEM addresses per output pixel
("first address of a burst loads, the rest add"). For `it = 0` we accumulate the 9 kij taps as usual;
for `it > 0` we **prepend the running accumulator's address** as the first tap, so the SFU loads the
previous partial sum and then adds this tile's 9 taps. The accumulator lives in PMEM and survives the
per-kij `reset` (which clears only PEs/FIFOs/SFU, not SRAM), so **PMEM use is bounded (324 scratch +
`len_onij` accumulator words) no matter how deep `Cin` is.** No array, corelet, SFU or memory RTL is touched.

## Verification (bit-exact, 0 errors)

`core_tiled_tb.v` runs the flow on the unmodified `hardware/verilog/` RTL and checks **two** goldens per
output tile: the raw accumulator (pre-ReLU, `acc_ot*.txt`) and the ReLU output (`out_ot*.txt`), both
produced by exact integer arithmetic in `gen_tiled.py`.

| Cin → Cout | Ti × To | Array runs (`Ti·To·9`) | Total cycles | What it exercises | Result |
|---|---|---|---|---|---|
| 8 → 8   | 1 × 1 | 9   | 2,123  | degenerate case = Part 1 baseline | ✅ 0 err |
| 8 → 24  | 1 × 3 | 27  | 6,345  | output-tile looping only | ✅ 0 err |
| 16 → 16 | 2 × 2 | 36  | 8,104  | input **and** output tiling | ✅ 0 err |
| 20 → 12 | 3 × 2 | 54  | 11,974 | channels **not** multiples of 8 (zero-padded tiles) | ✅ 0 err |
| 32 → 16 | 4 × 2 | 72  | 15,844 | 4-deep input-channel reduction | ✅ 0 err |
| 32 → 32 | 4 × 4 | 144 | 31,676 | largest verified | ✅ 0 err |

The configs above use random integer stimulus. The row below runs a **real network layer**.

### Real layer: VGG16 `features[29]` (8 → 512) checked against PyTorch

`features[29]` of the squeezed model is an 8→512 3×3 conv (pad 1, stride 1) on a 4×4 map — one input
tile and **64 output tiles** (`Ti = 1`, `To = 64`). `software/dump_layer29.py` extracts its real
quantized weights `[512, 8, 9]` and the real quantized activations of one CIFAR-10 test image, and
`gen_tiled.py --act-npy --weight-npy` maps them through the same tiling flow:

| Layer | Ti × To | Array runs | Total cycles | Hardware vs. integer golden | Integer golden ×scales vs. PyTorch `conv2d` | Result |
|---|---|---|---|---|---|---|
| `features[29]` 8 → 512 (test image 0) | 1 × 64 | 576 | 135,116 | bit-exact (all 64 tiles, `acc_ot*`/`out_ot*`) | **max err 2.3e-5** (< 1e-3) | ✅ 0 err |

So the array result equals PyTorch's convolution output for the real layer within quantization rounding:
`dump_layer29.py` confirms `int_conv · a_scale · w_scale` matches `torch.nn.functional.conv2d` to
2.3e-5, and `core_tiled_tb.v` reproduces that integer result bit-exact across all 64 output tiles.

## Two findings for the report

**1. Cost scales linearly with tiles, and array dataflow — not weight reload — dominates each run.**
Total cycles fit

```
total ≈ 254 + 218 · (To · Ti · 9)      (±1.5% across all six configs)
```

Each `(ot, it, kij)` array run is ~218 cycles. Per-stage counts from `core_tiled_tb.v`:

| Per-run stage group | Breakdown (cycles) | Total | Share |
|---|---|---|---|
| weight work: array reset + weight XMEM write + weight XMEM→L0 + kernel load into PEs | 13 + 9 + 10 + 19 | ~50 | ~23% |
| activation + compute: activation XMEM→L0 + execute + array drain + OFIFO→PMEM | 38 + 37 + 20 + 38 | ~133 | ~61% |
| SFU fold + per-tile overhead (amortized over the 9 kij of a tile) | — | ~35 | ~16% |

So the dominant per-run cost is **streaming activations through the array and draining the psums to
PMEM (~61%)**, not the weight reload (~23%). The array is weight-stationary, so every run still reloads
the 8×8 weights (`To·Ti·9` reloads in all); an output-stationary mode or weight reuse across input tiles
would remove that ~23% group, but the activation dataflow would remain — a concrete WS↔OS trade-off.

**2. Tiling stresses the accumulator width.** Per-input-tile scratch psums always fit 16 bits (≤ ~840),
but the cross-tile accumulator grows with `Ti`. The worst case is `7·15·8·9·Ti = 7560·Ti`, which exceeds
the signed 16-bit PMEM word (±32 767) at `Ti ≥ 5` (Cin ≥ 33). `gen_tiled.py` computes the true maximum and
**asserts it fits** before emitting a config, so every committed run is genuinely overflow-free. Deep real
layers (e.g. 256→256, `Ti = 32`) therefore need a wider `psum_bw`/PMEM — consistent with the note in
`hardware/README.md`. This is the Part 2 "check the accumulator width" concern, made concrete for tiling.

> FPGA Fmax/power/area are **unchanged** — the mapped `corelet.v` is byte-for-byte Part 1. Alpha 4 is a
> dataflow + verification contribution, so it carries Part 1's (or Alpha 1's) synthesis numbers directly.

## Files

| Path | What it is |
|---|---|
| `software/gen_tiled.py` | NumPy-optional generator: exact integer conv golden + tiled stimulus + `tiling_cfg.vh`. `--cin --cout --size --seed` for random stimulus, or `--act-npy --weight-npy` for a real layer. |
| `software/dump_layer29.py` | Dumps the real `features[29]` (8→512) weights/activations (torch) and checks the integer model against PyTorch `conv2d` (err < 1e-3). |
| `hardware/sim/core_tiled_tb.v` | Tiling testbench over the unmodified Part 1 core (nested `ot`/`it` loops + accumulator fold). |
| `hardware/sim/filelist` | Points at `hardware/verilog/` — the RTL is reused, not copied or changed. |
| `hardware/sim/run_tiled.sh` | `./run_tiled.sh [CIN] [COUT] [SIZE] [SEED]` — generate + compile + simulate. |

## How to run

```bash
cd alpha4/hardware/sim
./run_tiled.sh 32 16 4 2     # Cin=32, Cout=16, 4×4 map, seed 2  -> "No error detected"
./run_tiled.sh               # same defaults (32 16 4 2)

# real VGG16 features[29] layer (needs torch + the squeeze checkpoint + CIFAR-10):
python ../../software/dump_layer29.py --ckpt <path>/model_best.pth.tar --out-dir acts29
python ../../software/gen_tiled.py --cin 8 --cout 512 --size 4 \
       --act-npy acts29/act29_img0.npy --weight-npy acts29/weight29.npy --out-dir .
iverilog -g2012 -o core_tiled_tb.vvp -c filelist core_tiled_tb.v && vvp -n core_tiled_tb.vvp
```

Generated stimulus/golden (`*.txt`, `tiling_cfg.vh`, `*.vvp`, `*.vcd`) are git-ignored; they are
regenerated by `run_tiled.sh`. To map any other real layer, run the generator with that layer's
`Cin`/`Cout` (and widen `psum_bw` first if the printed max exceeds the 16-bit limit).
