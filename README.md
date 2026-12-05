# ECE 284 FA26: Final Project (Group 6)

VGG16 (4-bit) on an 8×8 weight-stationary systolic array, CIFAR-10, mapped for Cyclone IV GX.
A group project by the 7 members of Group 6; each section below has its own README with full detail.

Index for graders: every number below is taken from the linked doc (run the command to reproduce):

| Spec item | Folder | Doc | Verify command | Headline result |
|---|---|---|---|---|
| **Part 1** (Steps 1–5): squeezed `features[27]` 8→8 on the array | `hardware/`, `software/` | [hardware/README.md](hardware/README.md), [software/README.md](software/README.md) | `cd hardware && iverilog -g2012 -o sim.vvp -c filelist core_tb.v && vvp sim.vvp` | 324 psum + 16/16 output maps match golden, **2078 cycles, 0 errors**; model `best_prec 92.15%` |
| **Part 2**: differential video-frame processing | `part2/` | [part2/README.md](part2/README.md), [part2/ANALYSIS.md](part2/ANALYSIS.md) | `cd part2/hardware/sim && ./run_sim.sh both` | **5 passes vs 8**; total **67,946 vs 105,356 cycles (1.55×)**, bit-exact (0 errors) |
| **Alpha 1**: pipelining | `hardware/` (`tb/alpha1_cfg.v`) | [hardware/Alpha1-Pipelining.md](hardware/Alpha1-Pipelining.md) | `cd hardware && iverilog -o c -c filelist core_tb.v tb/alpha1_cfg.v && vvp c` | Fmax **127.57 → 192.83 MHz (+51%)**, +2% LEs, bit-exact |
| **Alpha 2**: two-level activation/weight sparsity | `hardware/` (`tb/core_alpha2_tb.v`) | [hardware/Alpha2-Sparsity.md](hardware/Alpha2-Sparsity.md) | `cd hardware && iverilog -g2012 -o s.vvp -c filelist tb/core_alpha2_tb.v && vvp s.vvp` | active MACs **−84.8%**, cycles **2078 → 1451 (1.43×)**; with A1, latency **16.29 → 7.52 µs (2.17×)**; 0 errors |
| **Alpha 3**: group-lasso sparsity training | `alpha3/` | [alpha3/README.md](alpha3/README.md) | `cd alpha3/hardware && python run_hw.py --ckpt ../software/result/gl_0.01/checkpoint.pth.tar --tag gl_0.01` (checkpoint from training; see alpha3/README.md) | λ=1e-2, **90.77%** acc, 59% all-zero vectors → cycles **1451 → 1164 (−20%)**, bit-exact (RTL unchanged) |
| **Alpha 4**: channel tiling (scalable, multi-layer) | `alpha4/` | [alpha4/README.md](alpha4/README.md) | `cd alpha4/hardware/sim && ./run_tiled.sh 32 32 4 1` | arbitrary Cin×Cout **bit-exact** (8×8…32×32); real `features[29]` 8→512 (576 runs) **max err 2.3e-5**, 0 errors |
| **Alpha 5**: compressed activation memory | `alpha5/` | [alpha5/README.md](alpha5/README.md) | `cd alpha5/hardware/sim && ./run_a5.sh bypass` | padding-free, **one vector/cycle (feed 342 = vanilla)**; grp-2 lasso **−77% activation memory vs padding-free**, bit-exact |
| **Alpha 6**: WS↔OS reconfigurable array | `alpha6/` | [alpha6/README.md](alpha6/README.md), [alpha6/PLAN.md](alpha6/PLAN.md) | `cd alpha6/hardware/sim && ./run.sh` | one mode-switched core: WS = Part 1 (**2078**), OS bit-exact; OS PSUM traffic ≈1 word/output vs WS ≈9–10× (`features[29]` **1024 vs 35072**) |

Trained checkpoints are GitHub Releases (see [software/README.md](software/README.md)); `result/` dirs are git-ignored.
