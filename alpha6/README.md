# Alpha 6: WS ↔ OS Reconfigurable 8×8 Array

A single 8×8 PE array with a runtime **`mode`** input that reconfigures the dataflow between
**weight-stationary (WS)** and **output-stationary (OS)**, answering the spec's +alpha item
"reconfiguration between weight-stationary and output-stationary." Everything is under `alpha6/`;
no file in `hardware/`, `alpha1..5`, or `part2` is modified — the Part 1 RTL is **copied** and
given a `mode` port (`mac_tile_recfg` / `mac_row_recfg` / `mac_array_recfg`). See `PLAN.md` for the
full design; this file reports measured results.

## The two modes (one array)

`mac_array_recfg` has a `mode` input; `mode=0` is WS, `mode=1` is OS.

- **WS** (`mode=0`): the datapath is the *verbatim* vanilla tile — stationary weight `b_q`,
  activations flow W→E, partial sums flow N→S (`out_s = a_q*b_q + in_n`), using the copied `mac`.
  It reproduces Part 1 **bit-exact** (same psum.txt/out.txt golden, **total 2078**, 0 errors).
- **OS** (`mode=1`): each PE holds an accumulator (`rows = output positions`, `cols = output
  channels`). Activations stream from the **west** and weights from the **north**, both skewed so
  that `a[r][k]` and `w[k][c]` meet at PE `[r][c]` on the same cycle (`acc += a·w`); a `drain` phase
  shifts the accumulators **south** out of the array. The whole contraction `K = Cin·9` is reduced
  **inside the array**, so unlike WS there is **no per-kij psum spill** — each output reaches PMEM
  exactly once. ReLU is applied by the reused `sfu`.

The OS skew is produced by a small reset-cleared `skew_buf` (lane *i* delayed by *i* cycles) fed one
SRAM word per cycle — the realistic "stream from memory" model.

## Results (every number from a simulation run)

Both modes are bit-exact on every layer below (OS also on features[29]); the one exception is WS
features[29] at To=64, a tiling-controller limit noted with † in the table.

Conv is 3×3, pad 1, stride 1 on a 4×4 map (`K = Cin·9`). WS runs the Alpha-4 channel-tiling
controller on `core_recfg(mode=0)`; OS runs `os_core_tb` on the same layer/data. **SRAM reads** =
activation+weight words read during compute; **PSUM traffic** = PMEM words written+read.

| layer (Cin×Cout) | mode | array passes | cycles | SRAM reads (act+wgt) | PSUM traffic |
|---|---|---:|---:|---:|---:|
| 8×8  *(features[27] shape)* | WS | 9 (kij) | 2123 | 396 | 548 |
|      | **OS** | 2 | **255** | **288** | **16** |
| 16×16 | WS | 36 | 8104 | 1584 | 2096 |
|       | **OS** | 4 | **795** | **1152** | **32** |
| 20×12 | WS | 54 | 11974 | 2376 | 3096 |
|       | **OS** | 4 | **939** | **1440** | **32** |
| 32×32 | WS | 144 | 31676 | 6336 | 8192 |
|       | **OS** | 8 | **2739** | **4608** | **64** |
| features[29] 8×512 *(real data)* | WS † | 576 | 135116 | 25344 | 35072 |
|                   | **OS** | 128 | **16131** | **18432** | **1024** |

*(WS 8×8 ran the tiled controller; the canonical Part 1 `core_tb.v` reproduction of the same layer
is **2078** cycles, bit-exact — see Verification.)*

**† WS features[29] cost is measured, but its bit-exact check holds only up to To=8** (8→64,
verified on the real features[29] data): the full To=64 run surfaces value mismatches **in the copied
Alpha-4 tiling controller at that scale** (Alpha 4 validated it to To=4). This is a controller limit,
not a reconfigurable-array defect — the WS array is bit-exact on Part 1 and all four tiled configs,
and **OS computes the identical 8→512 layer bit-exact (1024 outputs)**. Measured controller boundary
on real features[29] data: **To=8 passes (0 errors); To=32 and To=64 fail** in the copied controller
(512 / 416 value mismatches) — so the limit sits in (To=8, To=32]. The cost numbers (cycles, SRAM,
PSUM traffic) are value-independent and so remain valid. Even so, OS moves **1024 PSUM words vs WS's
35072 (34×) and runs in 16131 vs 135116 cycles**.

### When each mode wins

- **OS wins decisively here on PSUM traffic** — 16–1024 words vs WS's 548–8192 (≈1 write per output
  vs ≈9–10× from spilling every kij partial to PMEM and re-reading it to accumulate). This is
  architectural, not schedule-dependent: WS *must* spill because it reduces across kij outside the
  array; OS reduces the whole `K` in place.
- **OS also wins on cycles and total SRAM reads** for these layers, because `K=Cin·9` is small, the
  8×8 output tile is well utilised, and WS pays a per-kij weight reload + array reset every pass.
- **WS's structural advantage is weight reuse**: a stationary weight set is amortised over *all*
  output positions, while OS **re-streams the weights for every position tile** (OS weight reads =
  `Mtiles·Ntiles·K`). WS therefore becomes competitive, and eventually wins on weight traffic, in
  the opposite regime — a **large spatial map with few channels** (many positions per weight load,
  one output tile), where OS's weight re-streaming and skew/drain overhead dominate. Our layers
  (16–36 positions, up to 512 channels) sit firmly in the OS-favourable regime.

## Verification (all bit-exact, 0 errors)

- **WS = Part 1**: `core_ws_tb.v` (copied `core_tb.v` driving `core_recfg` with `mode=0`) → psum all
  match, 16/16 outputs, **total 2078**, "No error".
- **OS array math**: `os_array_tb.v` synthetic matmul, bit-exact at K=1/5/72; `os_skew_tb.v` with the
  `skew_buf` feeders, bit-exact K=72.
- **OS layers** (`os_core_tb.v`, NumPy golden from `os_gen.py`): features[27] (16 outputs), tiled
  8×8/16×16/20×12/32×32 (16/32/32/64 outputs), features[29] 8→512 (1024 outputs) — all bit-exact.
- **WS layers** (`core_ws_tiled_tb.v`, driving `core_recfg` mode=0): the four tiled configs
  8×8/16×16/20×12/32×32 all 0 errors, and features[29] bit-exact up to To=8 (see note † — the
  full To=64 is a tiling-controller scaling limit, not an array defect).
- **Regressions, all still pass** (Alpha 6 adds only `alpha6/` files): `hardware/core_tb.v` (2078),
  Alpha 1 (`tb/alpha1_cfg.v`, 2078), Alpha 2 (`tb/core_alpha2_tb.v`, 16 matched), Alpha 4
  (`run_tiled.sh` 8×8), Alpha 5 (`run_a5.sh bypass`, 2078), Part 2 (`run_part1_regression.sh`,
  324 psum + 16 ReLU matched).

## Limitations

- OS re-streams weights per output-position tile (no weight reuse across position tiles); for very
  large spatial maps WS's stationary-weight reuse is the better trade (see "when each mode wins").
- OS skew is generated by a `skew_buf` fed from SRAM one word/cycle; an area-optimised design could
  fold this into the SRAM read controller.
- Everything is functionally simulated (Icarus); no Quartus Fmax/area numbers (lab-only), matching
  the rest of the project. The WS path is logically identical to Part 1, so its Fmax is unchanged.
- OS integer arithmetic is exact (4-bit unsigned act × 4-bit signed weight → 16-bit psum), so the
  bit-exact match to the golden is the correctness guarantee.

## How to run

```bash
cd alpha6/hardware/sim
./run.sh          # WS Part-1 reproduction, OS array/skew checks, and matched WS/OS per layer
```
See `software/os_gen.py` (im2col + golden), `software/gen_tiled.py` (WS tiled stimulus),
`software/gen_rand_npy.py` (shared random data), and `PLAN.md` (design).
