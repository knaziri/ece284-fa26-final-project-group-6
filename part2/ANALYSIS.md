# Part 2 Analysis: Delta Generation, Cost, and Accuracy

This covers Part 2, Step 4 (where ΔXi is generated and its cost) and Step 6 (accuracy and
saturation). Every number below is cited to the file it comes from:
`out/summary.json`, `hardware/sim/diff.log`, or `hardware/sim/conv.log`.

## Delta generation: host, not RTL

**Choice: ΔXi = Xi − X0 is computed on the host (Python), not in RTL.** The hardware only
consumes the already-differenced, signed 4-bit activations (`pass_mode` `dx1`/`dx2`/`dx3` run
with `mode=1` in `out/summary.json`), so no subtractor was added to the datapath.

**Cost.** Each frame is `[8, 16, 16] = 2048` activations (`shapes.input` in `out/summary.json`),
so differencing frames 1–3 against X0 is **3 × 2048 = 6144 subtractions on the host**, done once,
off the critical path of the array. This is the price of keeping the RTL change small; it is work
the host/DRAM side already does when it streams frames.

**Gain.**

- **Half the activation data for frames 1–3.** Frames 1–3 are shipped as signed 4-bit ΔX instead
  of 8-bit pixels — half the bits per element for those three of the four frames.
- **Fewer activation SRAM writes.** `L1 (XMEM) writes, act + weight` drops from **2674**
  (`conv.log`) to **1702** (`diff.log`), a saving of **972 cycles (≈36%)**. The same line is the
  `l1_write` field of each `RESULT` line (`l1_write=1702` in `diff.log` vs `l1_write=2674` in
  `conv.log`).
- **Fewer passes.** 5 passes per weight set instead of 8 (`passes.differential`/`passes.conventional`
  in `out/summary.json`; `reduction` 0.375, `ideal_speedup` 1.6).

## Passes and cycles: conventional vs. differential

From the `RESULT` lines of each log:

| Metric | Conventional (`conv.log`) | Differential (`diff.log`) | Speed-up |
|---|---|---|---|
| Passes per weight set | 8 | 5 | 1.60× |
| Array cycles | 81,162 | 50,868 | 1.60× |
| SFU cycles | 21,504 | 15,360 | 1.40× |
| L1 (XMEM) writes | 2,674 | 1,702 | 1.57× |
| Total simulated cycles | 105,356 | 67,946 | 1.55× |

Both runs pass with `errors=0`, and both match the Python reference and golden outputs
(`psum check`, `sfp_out check`, and `stored outputs in PMEM` lines in each log).

## Accuracy and saturation (per frame)

From `out/summary.json`, each differenced frame compared against the full 8-bit reference
`W×Xi` (`frames.frameN.vs_full_8bit_ref`):

| Frame | Max abs error | MSE | SQNR | Saturation fraction |
|---|---|---|---|---|
| 1 | 0 | 0.0 | ∞ (exact) | 0.0 |
| 2 | 0 | 0.0 | ∞ (exact) | 0.0 |
| 3 | 0 | 0.0 | ∞ (exact) | 0.0 |

**The result is exact.** For every frame, `delta_raw_range` is `[-7, 7]` — fully inside the signed
4-bit range `[-8, 7]` — so `saturation_frac` is `0.0` and nothing is clipped. Because no ΔX
saturates, Yi = Y0 + W×ΔXi reproduces the full 8-bit reference bit-for-bit (`exact: true` per
frame, `y0_exact_vs_full_ref: true`). MSE is therefore 0 and SQNR is infinite (reported as
`Infinity` in `summary.json`).

The margin is comfortable, not a coincidence of these exact frames: per-frame `delta_std` is ≈2.9
and `delta_zero_frac` is ≈0.22–0.24 (`out/summary.json`), i.e. most deltas are near zero and well
within ±7. Frames with faster motion could exceed ±7 and begin to saturate; here they do not, so
the differential path costs nothing in accuracy for this clip.
