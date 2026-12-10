# Alpha 6: WS ↔ OS Reconfigurable 8×8 Array

A single 8×8 PE array with a runtime **`mode`** input that reconfigures the dataflow between
**weight-stationary (WS)** and **output-stationary (OS)**, the spec's +alpha "reconfiguration
between weight-stationary and output-stationary." Both modes run through the **same mapped core**
(`core_recfg` → `corelet_recfg` → `mac_array_recfg`), selected by `mode`. Everything is under
`alpha6/`; no file in `hardware/`, `alpha1..5`, or `part2` is modified: the Part 1 RTL is copied
and given a `mode` port. See `PLAN.md` for the design.

## The two modes (one core, mode-switched)

- **WS** (`mode=0`): the datapath is the *verbatim* vanilla path: stationary weight `b_q`,
  activations W→E, partial sums N→S (`out_s = a_q*b_q + in_n`) via the copied `mac`, then
  `L0 → array → OFIFO → SFU → PMEM`. It reduces to exactly the Part 1 corelet and reproduces
  `core_tb.v` **bit-exact (total 2078, 0 errors)**.
- **OS** (`mode=1`): each PE holds an accumulator (`rows = output positions`, `cols = output
  channels`). The activation stream (from `xmem`) and weight stream (from `wmem`) go through the
  in-core `skew_buf` feeders into the array's **west** / **north** edges, skewed so `a[r][k]` and
  `w[k][c]` meet at PE `[r][c]` on the same cycle (`acc += a·w`); a `drain` phase shifts the
  accumulators **south**, which are ReLU'd by the **same `sfu`** and written to PMEM. The whole
  contraction `K = Cin·9` reduces **inside the array**, so unlike WS there is **no per-kij PSUM
  spill**: each output reaches PMEM exactly once.

## Fair-comparison ground rules

1. **Same core, mode-switched.** OS is integrated into `corelet_recfg`/`core_recfg`; it is not a
   harness around a bare array. (`mode=0` is byte-identical to Part 1, still 2078.)
2. **im2col is host-side, and its storage is charged as an OS cost.** The OS activation stream is the
   im2col expansion `A[P×K]`; an on-chip address generator is *not* feasible under this mapping
   (rows = positions need 8 different `nij` per cycle, a transpose of the native 8-channel/word
   layout), so we keep host im2col and report its footprint (table below): OS stores ≈**3–4× the
   native activation words** (`Mtiles·K` vs `Ti·36`).
3. **Ports.** WS uses one 32-bit read port (`xmem`). OS uses **two** read ports: `xmem` (activations)
   + a second `wmem` (weights north), reported here as the **OS extra-port hardware cost**.
4. **Cycle accounting is identical:** every cycle count **includes the clocked SRAM memory-load**
   (both modes load their SRAMs by clocked writes before compute), plus feed, array, drain and SFU.

## Results: measured, every layer bit-exact in both modes

Conv 3×3, pad 1, stride 1 on a 4×4 map (`K = Cin·9`). Matched random data per layer (features[29]
is real dumped data). WS = `core_ws_tiled_tb` on `core_recfg` mode=0; OS = `os_core_tb` on
`core_recfg` mode=1. **Reads** = streaming activation+weight SRAM reads; **load** = clocked SRAM
preload words; **PSUM traffic** = PMEM words written+read.

| layer (Cin×Cout) | mode | passes | cycles (incl load) | stream reads (act+wgt) | load words | **PSUM traffic** |
|---|---|---:|---:|---:|---:|---:|
| 8×8 *(features[27] shape)* | WS | 9 | 2123 | 396 | 108 | 548 |
|  | **OS** | 2 | **403** | 288 | 145 | **16** |
| 16×16 | WS | 36 | 8104 | 1584 | 432 | 2096 |
|  | **OS** | 4 | **1085** | 1152 | 289 | **32** |
| 20×12 | WS | 54 | 11974 | 2376 | 648 | 3096 |
|  | **OS** | 4 | **1301** | 1440 | 361 | **32** |
| 32×32 | WS | 144 | 31676 | 6336 | 1728 | 8192 |
|  | **OS** | 8 | **3889** | 4608 | 1153 | **64** |
| features[29] 8×512 *(real)* | WS | 576 | 135116 | 25344 | 6912 | 35072 |
|  | **OS** | 128 | **20617** | 18432 | 4609 | **1024** |

**Activation storage (words), the im2col cost (rule 2):**

| | 8×8 | 16×16 | 20×12 | 32×32 | features[29] |
|---|---:|---:|---:|---:|---:|
| WS native (`Ti·36`) | 36 | 72 | 108 | 144 | 36 |
| OS im2col (`Mtiles·K`) | 144 | 288 | 360 | 576 | 144 |

### When each mode wins

- **OS wins decisively on PSUM traffic**: 16–1024 words vs WS's 548–35072 (≈**1 write/output** vs WS's
  ≈9–10× spill). This is the real architectural result and it is **not** an accounting choice: WS must
  spill every kij partial to PMEM and re-read it to accumulate, because it reduces across kij *outside*
  the array; OS reduces the whole `K` in place. features[29]: **34× less PSUM traffic**.
- **OS also wins cycles here** (3–7×), because `K=Cin·9` is small, the 8×8 output tile is well used,
  and WS pays a per-kij weight reload + array reset each of its 9–576 passes. This holds even though
  OS cycles now include the im2col/weight preload.
- **WS's structural advantage is weight reuse and native (un-expanded) activation storage.** A
  stationary weight set is amortised over *all* output positions, and WS needs no im2col blow-up or
  second read port. WS therefore wins in the opposite regime, a **large spatial map with few
  channels** (many positions per weight load, one output tile), where OS re-streams weights for every
  position tile and pays the 4× im2col storage. Our layers (16–36 positions, up to 512 channels) sit
  in the OS-favourable regime.

## Verification (all bit-exact, 0 errors, each sim run in its own directory)

- **WS = Part 1**: `core_ws_tb.v` (copied `core_tb.v` on `core_recfg` mode=0) → psum all match,
  16/16 outputs, total **2078**.
- **OS array math**: `os_array_tb.v` (K=1/5/72), `os_skew_tb.v` with `skew_buf` feeders (K=72).
- **OS layers through the integrated core** (`os_core_tb.v`, NumPy golden from `os_gen.py`):
  features[27], tiled 8×8/16×16/20×12/32×32, **features[29] 8→512 (1024 outputs)**, all bit-exact.
- **WS layers** (`core_ws_tiled_tb.v` on `core_recfg` mode=0): all five configs incl. **features[29]
  8→512, 0 errors** (run sequentially in an isolated directory; an earlier "failure" was a
  parallel-sims-in-one-folder artifact, not a real mismatch).
- **Regressions, all still pass** (Alpha 6 adds only `alpha6/` files): `hardware/core_tb.v` (2078),
  Alpha 1 (2078), Alpha 2 (16 matched), Alpha 4 (`run_tiled.sh` 8×8), Alpha 5 (`run_a5.sh bypass`,
  2078), Part 2 (`run_part1_regression.sh`, 324 psum + 16 ReLU).

## Limitations

- OS needs a **second read port** and **~4× im2col activation storage** (charged above); a hardware
  im2col/address generator folding this into the native layout is left as future work.
- OS re-streams weights per output-position tile (no weight reuse across position tiles); for very
  large spatial maps WS's stationary-weight reuse is the better trade (see "when each mode wins").
- Functional simulation only (Icarus); no Quartus Fmax/area (lab-only). The WS path is logically
  identical to Part 1, so its Fmax is unchanged; the OS additions (skew buffers, drain mux, second
  port) are not synthesised here.

## How to run

```bash
cd alpha6/hardware/sim
./run.sh                                          # WS Part-1 repro + OS array/skew checks
PYTHON=<python-with-numpy> ./run.sh sweep <act.npy> <weight.npy> <cin> <cout>   # one matched layer
```
`software/os_gen.py` (im2col + golden), `gen_tiled.py` (WS tiled stimulus, reused from alpha4/software),
`gen_rand_npy.py` (shared random data), `PLAN.md` (design).
