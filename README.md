# ECE 284 FA26: Final Project (Group 6)

VGG16 (4-bit) on an 8×8 weight-stationary systolic array, CIFAR-10, mapped for Cyclone IV GX.
A group project by the 7 members of Group 6; each section below has its own README with full detail.

## Submission layout (course template)

Everything to be graded is in these four folders. Each one has a README with the details.

| Folder | Content | Status |
|---|---|---|
| [`Part1_Vanilla/`](Part1_Vanilla/README.md) | Part 1, Steps 1 to 4: `software/` (training notebook, PDF export, model files) and `hardware/` (`verilog/`, `sim/`) | In place |
| [`Part2_Diff_Processing/`](Part2_Diff_Processing/README.md) | Part 2: `verilog/` and `sim/` | In place |
| [`Part3_Alphas/`](Part3_Alphas/README.md) | Part 1, Step 6: one folder per alpha | `alpha1/` and `alpha3/` in place, `alpha2/` and `alpha4/` to `alpha6/` not moved yet |
| [`Part4_docs/`](Part4_docs/README.md) | FPGA report, poster, progress report, final report | Final report not finished (draft in `Part4_docs/src/report/`) |

Every hardware folder runs on its own, from its `sim/` folder, with no other flags:

```
cd Part1_Vanilla/hardware/sim          # or Part2_Diff_Processing/sim, Part3_Alphas/alpha1/hardware/sim, Part3_Alphas/alpha3/hardware/sim
iveri filelist                         # iverilog -o compiled -c filelist
irun                                   # vvp compiled
```

| Run | Result printed by the simulation |
|---|---|
| `Part1_Vanilla/hardware/sim` | 324 of 324 psum words and 16 of 16 outputs matched, 2,078 cycles, no error |
| `Part2_Diff_Processing/sim` | Both methods in one run, Y0 to Y3 matched in each. Differential: 5 passes, 67,946 cycles. Conventional: 8 passes, 105,356 cycles (1.55x). No error. The run takes about 10 minutes |
| `Part3_Alphas/alpha1/hardware/sim` | Same checks with the three pipeline registers on, array latency 54 cycles (51 without), no error |
| `Part3_Alphas/alpha3/hardware/sim` | Alpha 1 + 2 design on the Alpha 3 model (λ = 1e-2), test image 0: 8 of 36 vectors non-zero, psums and 16/16 outputs matched, 1,197 cycles (1,451 with the original model), no error |

## Development tree (original layout)

The folders `hardware/`, `software/`, `alpha3/` to `alpha6/` and `figs/` are the layout the team worked in. They stay here until every part has been moved into the folders above.

Index of the development tree: every number below is taken from the linked doc (run the command to reproduce):

| Spec item | Folder | Doc | Verify command | Headline result |
|---|---|---|---|---|
| **Part 1** (Steps 1–5): squeezed `features[27]` 8→8 on the array | `hardware/`, `software/` | [hardware/README.md](hardware/README.md), [software/README.md](software/README.md) | `cd hardware && iverilog -g2012 -o sim.vvp -c filelist core_tb.v && vvp sim.vvp` | 324 psum + 16/16 output maps match golden, **2078 cycles, 0 errors**; model `best_prec 92.15%` |
| **Part 2**: differential video-frame processing | `hardware/part2/`, `software/part2/` | [hardware/part2/README.md](hardware/part2/README.md), [hardware/part2/ANALYSIS.md](hardware/part2/ANALYSIS.md) | `cd software/part2 && python gen_files.py && cd ../../hardware/part2/sim && ./run_sim.sh both` | **5 passes vs 8**; total **67,946 vs 105,356 cycles (1.55×)**, bit-exact (0 errors) |
| **Alpha 1**: pipelining | `hardware/` (`tb/alpha1_cfg.v`) | [hardware/Alpha1-Pipelining.md](hardware/Alpha1-Pipelining.md) | `cd hardware && iverilog -o c -c filelist core_tb.v tb/alpha1_cfg.v && vvp c` | Fmax **127.57 → 192.83 MHz (+51%)**, +2% LEs, bit-exact |
| **Alpha 2**: two-level activation/weight sparsity | `hardware/` (`tb/core_alpha2_tb.v`) | [hardware/Alpha2-Sparsity.md](hardware/Alpha2-Sparsity.md) | `cd hardware && iverilog -g2012 -o s.vvp -c filelist tb/core_alpha2_tb.v && vvp s.vvp` | active MACs **−84.8%**, cycles **2078 → 1451 (1.43×)**; with A1, latency **16.29 → 7.52 µs (2.17×)**; 0 errors |
| **Alpha 3**: group-lasso sparsity training | `alpha3/` | [alpha3/README.md](alpha3/README.md) | `cd alpha3/hardware && python run_hw.py --ckpt ../software/result/gl_0.01/checkpoint.pth.tar --tag gl_0.01` (checkpoint from training; see alpha3/README.md) | λ=1e-2, **90.77%** acc, 59% all-zero vectors → cycles **1451 → 1164 (−20%)**, bit-exact (RTL unchanged) |
| **Alpha 4**: channel tiling (scalable, multi-layer) | `Part3_Alphas/alpha4/` | [README](Part3_Alphas/alpha4/README.md) | `cd Part3_Alphas/alpha4/hardware/sim && iverilog -o compiled -c filelist && vvp compiled` | 16×16 tiled (Ti=2, To=2) **bit-exact**, **8,104 cycles**; real `features[29]` 8→512 (576 runs) **max err 2.3e-5** |
| **Alpha 5**: compressed activation memory | `Part3_Alphas/alpha5/` | [README](Part3_Alphas/alpha5/README.md) | `cd Part3_Alphas/alpha5/hardware/sim && iverilog -o compiled -c filelist && vvp compiled` | grp-2 trained image 0 through the decompressor, **324 psum + 16 outputs bit-exact**; stores 4 of 16 words (**−75%**; −77% over the full set) |
| **Alpha 6**: WS↔OS reconfigurable array | `Part3_Alphas/alpha6/` | [README](Part3_Alphas/alpha6/README.md), [PLAN](Part3_Alphas/alpha6/PLAN.md) | `cd Part3_Alphas/alpha6/hardware/sim && iverilog -o compiled -c filelist && vvp compiled` | one mode-switched core: WS = Part 1 (**2,078**) + OS, both **bit-exact**; OS PSUM traffic ≈1 word/output vs WS ≈9–10× (`features[29]` **1024 vs 35072**) |

Trained checkpoints are GitHub Releases (see [software/README.md](software/README.md)); `result/` dirs are git-ignored.
