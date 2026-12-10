# Alpha 6: Reconfigurable WS/OS Array

## Idea

One 8x8 PE array with a runtime **`mode`** input reconfigures the dataflow between **weight-stationary
(WS)** and **output-stationary (OS)**, the rubric's "WS <-> OS reconfiguration". Both modes run through
the SAME mapped core (`core_recfg` -> `corelet_recfg` -> `mac_array_recfg`); `mode` selects the path.

- **WS** (`mode=0`): the verbatim Part 1 datapath, stationary weight `b_q`, activations west->east,
  partial sums north->south. It reproduces the Part 1 result bit-exact, 2,078 cycles.
- **OS** (`mode=1`): each PE holds one output's accumulator (rows = output positions, columns = output
  channels). The activation stream (from `xmem`) and the weight stream (from a second port `wmem`) go
  through in-core `skew_buf` feeders into the west and north edges, skewed so `a[r][k]` and `w[k][c]`
  meet at PE `[r][c]` on the same cycle; the whole contraction `K = Cin*9` reduces **inside the array**
  (no per-kij psum spill); a `drain` phase shifts the accumulators south and the same SFU applies ReLU.

The fixed check runs **both modes on the same `features[27]` layer (real image 0) in one simulation**
and shows each is bit-exact. The point of OS is PSUM traffic: it writes each output to PMEM once (about
1 word per output) where WS spills every kij partial and re-reads it (about 9-10x); on the larger
`features[29]` 8->512 layer that is 1,024 vs 35,072 PMEM words.

## Type

Hardware (one reconfigurable core, mode-switched) plus software (stimulus generators).

## Files

```
alpha6/
├── README.md
├── PLAN.md                  design, dataflow diagrams, cost/benefit, verification plan
├── hardware/
│   ├── verilog/   core_recfg + corelet_recfg + mac_{array,row,tile}_recfg + skew_buf + sram_32b_os
│   │              + 10 unmodified Part 1 modules + core_tb.v
│   └── sim/       filelist + packed WS and OS stimulus/golden read by bare name
└── software/      gen_a6.py (WS+OS stimulus for one layer), os_gen.py (general OS im2col sweeps)
```

- `verilog/mac_tile_recfg.v`: the PE. `mode=0` is the verbatim WS tile; `mode=1` adds a north->south
  weight register, a per-PE accumulator, and a south drain shift.
- `verilog/corelet_recfg.v`, `core_recfg.v`: route the WS path or the OS feeders/drain by `mode`; OS
  adds a second 32-bit read port (`wmem`) for the weight stream.
- `verilog/core_tb.v`: Phase 1 runs the WS Part 1 flow (checks 324 psum + 16 outputs, 2,078 cycles);
  Phase 2 runs OS on the same layer (drain -> SFU ReLU -> PMEM, checks 16 outputs). Reads seven
  headerless files with `$readmemb` (`ws_*` and `os_*`).
- `software/gen_a6.py`: writes both the WS and OS packed stimulus from one `features[27]` image.

## How to run

```
cd Part3_Alphas/alpha6/hardware/sim
iveri filelist      # iverilog -o compiled -c filelist
irun                # vvp compiled
```

Regenerate the committed stimulus (or use another image):

```
cd Part3_Alphas/alpha6/software
python gen_a6.py --act-npy <img>.npy --weight-npy <w>.npy --out-dir ../hardware/sim
```

`os_gen.py` generates OS im2col stimulus for arbitrary `Cin x Cout` sweeps (e.g. the `features[29]`
PSUM-traffic numbers above).

## Result

End of the `irun` output:

```
WS PASS: Part 1 layer bit-exact (324 psum + 16 outputs), 2078 cycles
OS PASS: same layer bit-exact (16 outputs), output-stationary
ALPHA6 PASS: one reconfigurable core, WS and OS both bit-exact on features[27]
```

The one reconfigurable core computes the `features[27]` layer bit-exact in **both** modes: WS in 2,078
cycles (identical to Part 1), OS output-stationary. OS's architectural win is PSUM traffic, about one
PMEM word per output versus WS's per-kij spill (`features[29]`: 1,024 vs 35,072 words); it also wins
total cycles when the contraction `K` is small. WS's structural advantage is weight reuse and native
(un-expanded) activation storage, which wins for large spatial maps with few channels.

## Limitations

- OS needs **host-side im2col** of the activations (about 4x the native activation words) and a
  **second weight read port** (`wmem`); both are charged as OS costs in `PLAN.md`.
- OS re-streams weights per output-position tile (no weight reuse across position tiles).
- FPGA numbers are those of Part 1 for the WS path; the OS additions are not synthesized here.
