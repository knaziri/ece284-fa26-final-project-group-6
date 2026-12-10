# Part2_Diff_Processing

Project Part 2: differential input processing for video frames, on the 8x8 weight-stationary
array of Part 1 with the same weights (`features[27]`).

## What the design computes

All passes use the same weights W. They are loaded into the PEs once per kernel position (kij)
and kept for every pass of that kernel position.

1. **Y0 = W x X0** at 8-bit precision, in two passes: Y0 = 16 x (W x X0_high) + (W x X0_low).
   The nibbles are unsigned 4-bit activations.
2. **dXi = Xi - X0** for i = 1, 2, 3, one pass each. dXi is a signed 4-bit activation.
3. **Yi = Y0 + W x dXi**: the raw convolution outputs (psums), with no ReLU.

The conventional method needs 2 passes per 8-bit frame (8 passes for 4 frames). The differential
method needs 2 passes for X0 and 1 per delta frame (5 passes).

Frames are `[8, 16, 16]` (channel, row, column), zero padded to 18 x 18 (324 nij per pass). The
output is 8 channels x 16 x 16 (256 output positions per frame).

## RTL changes versus Part 1

| File | Change |
|---|---|
| `mac.v` | New `mode` input: the activation is zero-extended (`mode=0`, X0 nibbles) or sign-extended (`mode=1`, dX) |
| `mac_tile.v`, `mac_row.v`, `mac_array.v` | Pass `mode` down to every PE |
| `sfu.v` | Accumulator width `acc_bw` (24 bits, Y0 needs 19) and a `shift` input (adds `psum << 4` for the high-nibble pass) |
| `corelet.v` | `inst` widened to 43 bits; OFIFO psums are sign-extended to `acc_bw` before going to PMEM |
| `core.v` | Larger SRAMs: XMEM 32b x 4096, PMEM 192b x 32768 (through `sram_param.v`) |
| `sram_param.v` (new) | Parameterized SRAM, same interface and timing as the Part 1 `sram_*_w2048.v` |

The other files (`l0.v`, `ofifo.v`, `fifo_depth64.v`, `fifo_mux_*.v`) are unchanged copies.

New `inst` bits (all zero = Part 1 behaviour): `[36]` mode, `[37]` sfu_shift, `[38]` A_xmem[11],
`[42:39]` A_pmem[14:11].

The SFU flow reuses the Part 1 rule "the first cycle of an acc burst loads" and the `sfu_wb`
store-back:

- Y0 = one burst of 18 PMEM reads (9 high-nibble psums with `shift`, 9 low-nibble psums), stored
  back to PMEM.
- Yi = one burst of 10 reads (the stored Y0 first, then the 9 dXi psums), stored back to PMEM.

## Where dXi is computed

dXi = Xi - X0 is computed **on the host side, in Python (`sim/gen_files.py`), not in RTL**. The
testbench plays the role of the host or DRAM: it reads `dx1.txt` to `dx3.txt` and writes them to
the activation SRAM. The hardware only receives signed 4-bit activations and runs those passes
with `mode=1`, so no subtractor was added to the datapath.

Cost: each frame has 8 x 16 x 16 = 2048 activations, so the host does 3 x 2048 = 6144
subtractions, once. Gain: frames 1 to 3 are sent as 4-bit values instead of 8-bit values, and the
activation SRAM (L1) is written 1702 times instead of 2674 (see the cycle table below).

## Files

`verilog/`: the full design (14 files, see the section above) and the testbench `core_tb.v`.
Nothing outside this folder is needed.

`sim/`:

| File | Meaning | Read by `core_tb.v` |
|---|---|---|
| `filelist` | The 15 Verilog files, as paths relative to `sim/` | |
| `X0.txt` to `X3.txt` | Provided frames, 2048 unsigned 8-bit values each, one per line | no (input of `gen_files.py`) |
| `weight_kij0.txt` to `weight_kij8.txt` | Weights W, one file per kernel position: 8 lines (output channels) of 8 x 4-bit signed. Copies of the Part 1 weight files | yes |
| `x0_high.txt`, `x0_low.txt` | High and low nibble of X0, unsigned 4-bit | yes |
| `dx1.txt`, `dx2.txt`, `dx3.txt` | dXi = Xi - X0, signed 4-bit | yes |
| `x1_high.txt`, `x1_low.txt`, `x2_high.txt`, `x2_low.txt`, `x3_high.txt`, `x3_low.txt` | Nibbles of X1 to X3, used only by the conventional baseline run | yes |
| `y0.txt` | Expected Y0 | yes |
| `y1.txt`, `y2.txt`, `y3.txt` | Expected reconstructed Y1 to Y3 (Yi = Y0 + W x dXi) | yes |
| `psum_x0_high.txt`, `psum_x0_low.txt`, `psum_dx1.txt`, `psum_dx2.txt`, `psum_dx3.txt` | Expected raw array outputs of each differential pass, for the intermediate check of the psum SRAM | yes |
| `summary.json` | Accuracy, saturation and bit-width statistics for the report | no |
| `gen_files.py` | Reads `X0.txt` to `X3.txt` and `weight_kij*.txt`, writes every file from `x0_high.txt` down to `summary.json` | |
| `ref_model.py` | Bit-exact integer model of the hardware, pass by pass | |
| `selftest.py` | Checks the model against PyTorch `conv2d` and reads every generated file back | |

File format: three comment lines without spaces, then one binary word per line, most significant
lane first.

- Activation files (`x*_high`, `x*_low`, `dx*`): 324 lines, one per nij of the padded frame,
  `{ch7, ..., ch0}` x 4 bits.
- `y*.txt`: 256 lines, one per output position, `{oc7, ..., oc0}` x 24 bits, signed.
- `psum_*.txt`: 9 blocks (kij 0 to 8) of 324 lines, one per nij, `{oc7, ..., oc0}` x 16 bits,
  signed.

## How to run

```
cd Part2_Diff_Processing/sim
iverilog -o compiled -c filelist
vvp compiled
```

No other flag is needed. The simulation is slow: our run took 9 min 10 s for the two methods
together. It prints one progress line after every kernel position (9 per run, 18 in total). To
dump waveforms, add a `+define+VCD` line to `filelist` (the dump is large).

To regenerate the text files (optional, they are committed):

```
cd Part2_Diff_Processing/sim
python gen_files.py      # rewrites the stimulus, expected outputs and summary.json in place
python selftest.py       # should end with ALL PASS
```

## What the testbench does

One simulation runs both methods back to back on the same hardware and weights: first the
differential method (5 passes per kernel position), then the conventional baseline (8 passes).
Each of the two runs starts from the same state as a fresh simulation: the control signals are
idle, the testbench wipes both SRAMs so that the second run cannot pass on data left by the first,
and the global reset is applied. Each run has its own cycle count.

Checks, in each of the two runs:

| Printed line | Meaning |
|---|---|
| `psum check: all N psum words matched` | Raw array outputs in the psum SRAM equal `psum_*.txt`. N = 14580 in the differential run (9 kij x 5 passes x 324 nij) and 5832 in the conventional run (only its two X0 passes have expected files) |
| `Y0 Data matched` to `Y3 Data matched` | The SFU output `sfp_out` of every output position equals `y0.txt` to `y3.txt` exactly (256 words per frame) |
| `sfp_out check: all 1024 outputs (y0..y3) matched` | Same check, total of the 4 frames |
| `stored outputs in PMEM: all 1024 matched` | Y0 to Y3 stored back in the psum SRAM equal `y0.txt` to `y3.txt` |
| `RESULT method=... passes=... array=... sfu=... l1_write=... total=... errors=...` | Pass and cycle counts of that run |

The run ends with a `COMPARE` line (passes and total cycles of both methods), `TOTAL ERRORS = 0`
and `No error detected`. If anything differs, the lines say `ERROR` and the error count is not 0.

## Pass and cycle counts from the simulation

Printed by the run described above:

```
RESULT method=differential passes=5 array=50868 sfu=15360 l1_write=1702 total=67946 errors=0
RESULT method=conventional passes=8 array=81162 sfu=21504 l1_write=2674 total=105356 errors=0
COMPARE passes conventional=8 differential=5 | total cycles conventional=105356 differential=67946 | cycles saved=37410 (35.5 %), speed-up 1.55x
TOTAL ERRORS = 0
```

| | Conventional | Differential | Ratio |
|---|---|---|---|
| Passes per kernel position | 8 | 5 | 1.60 |
| Array cycles (kernel load, XMEM to L0, execution, OFIFO to PMEM, per-kij reset) | 81,162 | 50,868 | 1.60 |
| SFU cycles (accumulation and store-back) | 21,504 | 15,360 | 1.40 |
| L1 (XMEM) write cycles (activations and weights from the host) | 2,674 | 1,702 | 1.57 |
| Total simulated cycles | 105,356 | 67,946 | 1.55 |

Each total also contains 16 cycles that belong to none of the three groups (initial reset and
flush cycles). The idle cycles between the two runs are not counted in either run. These numbers
are the same as in the team's development runs, where the two methods were separate simulations.

## Accuracy

`summary.json` (written by `gen_files.py`) compares each reconstructed Yi with W x Xi computed
from the full 8-bit Xi. For all three frames dX stays within [-7, 7], so no value saturates at
4 bits, the maximum error is 0 and the MSE is 0. [`ANALYSIS.md`](ANALYSIS.md) has the full analysis:
where dXi is generated and what it costs, the pass and cycle comparison, and accuracy and
saturation.
