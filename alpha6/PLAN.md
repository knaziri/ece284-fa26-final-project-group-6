# Alpha 6 — WS ↔ OS Reconfigurable 8×8 Array: Design & Plan

**Goal (from the spec's +alpha list):** one 8×8 PE array with a runtime **mode** input that
reconfigures between **weight-stationary (WS)** and **output-stationary (OS)** dataflow.

- **WS mode** must be behaviourally identical to `hardware/verilog` — it reproduces the Part 1
  `core_tb.v` result **bit-exact** (same psum.txt / out.txt golden, same 2078-cycle schedule).
- **OS mode**: each PE holds one output's accumulator — **rows = output positions, columns = output
  channels**. Activations stream from the **west**, weights from the **north**, both skewed; the
  per-PE accumulators are **drained** south at the end; ReLU via the same SFU.

Everything new lives in `alpha6/`. We never edit `hardware/`, `alpha1..5`, or `part2`; the WS RTL is
**copied** into `alpha6/hardware/verilog/` and parameterized with a `mode` input there.

---

## 1. Baseline WS recap (what we must reproduce)

8×8 array (`row=8`, `col=8`), `bw=4` (act unsigned 0..15, weight signed −7..7), `psum_bw=16`.

```
WS dataflow (weight stationary):
  weights preloaded into each PE (b_q), stay put
  activations enter WEST, one input-channel per row, flow EAST (a_q -> out_e)
  partial sums flow NORTH->SOUTH down each column (in_n + a*b), top in_n = 0
  column c sums over rows (input channels) -> output channel c
  one spatial position (nij) enters per cycle; its 8-channel psum exits the
  bottom `row` cycles later; OFIFO collects, SFU accumulates the 9 kij passes.

        in_w (act, per row)                 north in_n = 0
          │  r0 ─► PE─►PE─►PE ... ─► out_e        │  │  │  (psum flows down)
          │  r1 ─► PE─►PE─►PE ...                 ▼  ▼  ▼
          ...                                 out_s (col c = out-channel c) ─► OFIFO ─► SFU ─► PMEM
```

Per layer the WS schedule (see `hardware/core_tb.v`) is, for each of 9 `kij`: reset → write 8 weight
words to XMEM → load to L0 → load into PEs (8 cyc) → write `nij` activations to L0 → execute `nij`
→ drain → OFIFO→PMEM (`nij` words at `kij*nij+nij`). Then the SFU accumulates the 9 psum words per
output position and applies ReLU. **PSUM is written and re-read once per kij** (9× the output volume).

Key reused modules (copied verbatim, only the PE/array/corelet gain a `mode` port): `mac.v`, `l0.v`,
`ofifo.v`, `fifo_depth64.v`, `fifo_mux_*.v`, `sfu.v`, `sram_32b_w2048.v`, `sram_128b_w2048.v`.

---

## 2. OS dataflow

OS computes a matmul **`OUT[M×N] = A[M×K] · W[K×N]`** output-stationary, with the conv expressed as
im2col: for an output tile, **M = output positions (≤8, mapped to rows)**, **N = output channels
(≤8, mapped to columns)**, **K = contraction = Cin·9 (streamed in time)**.

```
OS dataflow (output stationary):
                 weights from NORTH (one out-channel per column, skewed by column)
                   w[k][c0] w[k][c1] ...  (col c delayed by c)
                      │        │
  act from WEST    ┌──▼──┐  ┌──▼──┐
  a[r][k] (row r   │PE   │─►│PE   │─►  (a flows EAST, delayed by column)
  delayed by r) ─► │ acc+│  │ acc+│      each PE: acc += a_q * w_q   (w flows SOUTH)
                   └──┬──┘  └──┬──┘
                      ▼        ▼
                   (weights flow south; accumulators stay in place)

  Skew: a[r][k] presented at west edge at cycle k+r; w[k][c] at north edge at k+c.
  They meet at PE[r][c] at cycle k+r+c, so every PE accumulates the matching k.

  Drain phase: switch PEs to "shift south"; each column becomes an 8-deep shift
  register of accumulators; one output position (8 channels) exits the bottom per
  cycle, into the same OFIFO -> SFU(ReLU) -> PMEM path. K is fully reduced in the
  array, so there is NO per-kij psum spill — PMEM sees each output exactly once.
```

### PE (`mac_tile_recfg`) — adds OS without disturbing WS
- **Ports added:** `mode` (0=WS,1=OS), north weight in/out `in_n_w`/`out_s_w` (`bw` wide), and the
  OS phase is encoded on the existing `inst_w` (`[1]=execute`, `[0]=load`) plus a new `drain` line.
- **mode=0 (WS):** the datapath is the *unmodified* original (`a_q`, `b_q` load, combinational
  `mac_out = a_q*b_q + in_n`, `out_s=mac_out`). `in_n_w`/`out_s_w` dangle. → provably WS-identical.
- **mode=1 (OS):**
  - *exec*: `a_q <= in_w` (→ `out_e`, east); `w_q <= in_n_w` (→ `out_s_w`, south);
    `acc_q <= acc_q + a_q*w_q`.
  - *drain*: `acc_q <= in_n` (16-bit psum bus from the PE above); `out_s = acc_q`. Top-row `in_n`=0.
  - `acc_q` is cleared by `reset` between output tiles (weights are re-streamed each tile, so unlike
    WS, reset between tiles is free — there is no stationary weight to preserve).

### Feeders
- **West (activations):** reuse `l0` (already skews one row per cycle — exactly the `+r` row skew).
- **North (weights):** new `l0n` = a per-**column** transpose of `l0` (copy of `l0.v`/`fifo_depth64`
  wired across columns) to produce the `+c` column skew. Lives only in the OS path.
- **Drain → OFIFO → SFU → PMEM:** reuse `ofifo`/`sfu` unchanged; in OS the SFU runs a 1-cycle
  acc-load burst per word purely for ReLU (`relu_off=0`), no cross-kij accumulation.

### Tiling (OS)
`M>8` positions or `N>8` channels ⇒ tile into ⌈M/8⌉×⌈N/8⌉ array passes; `K` streamed per pass.
- features[27]: M=16 real (or 36 incl. pad), N=8, K=8·9=72 → 2 (or 5) position tiles × 1 channel tile.
- Alpha-4 random layers Cin×Cout (8..32): M=positions of the tiled map, N=Cout tiled by 8, K=Cin·9.
- features[29]: Cin=8, Cout=512, K=72, N tiled by 8 → 64 channel tiles × ⌈positions/8⌉.

---

## 3. Cost / benefit (to be filled with measured numbers in README)

| | WS | OS |
|---|---|---|
| weight loads | once per kij (stationary, reused across all positions) | **re-streamed every position-tile** (K words × passes) |
| activation reads | streamed once per kij | streamed once per position-tile (im2col, K per row) |
| **PSUM traffic** | **heavy**: OFIFO→PMEM `nij` words ×9 kij, then 9×re-read to accumulate | **light**: each output drained to PMEM exactly once (K reduced in-array) |
| SFU use | accumulate 9 kij + ReLU | ReLU only |
| best when | high output reuse per weight load (few channels, many positions) | large K / avoid psum spills; output tile fits the array |

Expected: **OS wins on PSUM traffic** (≈1× vs WS's ≈9–10×) for these 9-tap layers; **WS wins on
weight traffic** when a weight set is reused across many positions. Cycle totals depend on the
tile/skew overhead — reported per layer from real runs.

---

## 4. Verification plan (every number from a run)

1. **WS bit-exact:** copied `core_tb.v` driving the `mode=0` core reproduces Part 1 — psum.txt all
   match, out.txt 16/16 match, total 2078, "No error".
2. **OS bit-exact**, against a NumPy integer golden (same quantized int domain as `dump_acts.py`):
   - features[27] (8→8, 16 real positions, 9 kij).
   - Alpha-4 random tiled layers 8×8, 16×16, 20×12, 32×32 (reuse alpha4's generator → im2col).
   - real features[29] (8→512) from alpha4's dumped activations/weights.
   OS testbench drains to PMEM; compare PMEM (raw) and post-ReLU against the golden, 0 mismatches.
3. **Measurement harness** prints, per layer per mode: total cycles; XMEM reads/writes (act, weight);
   PMEM reads/writes; PSUM words moved. Collated in `software/measure.py` → README table.
4. **Regressions unchanged (all must still pass):** `hardware/core_tb.v`, Alpha 1 (`tb/alpha1_cfg.v`),
   Alpha 2 (`tb/core_alpha2_tb.v`), Alpha 4 (`run_tiled.sh` 8×8/16×16/20×12/32×32), Alpha 5
   `run_a5.sh bypass`, and the Part 2 regression — Alpha 6 only adds files under `alpha6/`.

## 5. Build order (commit at each step)
1. This PLAN.md. 2. Copy WS RTL into `alpha6/hardware/verilog`, add `mode` ports (WS path identical),
WS testbench → reproduce 2078 bit-exact. 3. OS PE/array + `l0n` feeder + drain; OS features[27]
testbench + NumPy golden → bit-exact. 4. Generalize to tiled layers + features[29]; measurement
harness. 5. Regressions; README with measured tables. 6. Push branch, open PR (no merge).
