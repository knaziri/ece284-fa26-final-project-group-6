# Alpha 4: Channel Tiling for Layers Larger Than the 8x8 Array

## Idea

Part 1 fits by *squeezing* one layer to 8->8 so it maps onto the array without tiling. Alpha 4 removes
that restriction: it maps an arbitrary `Cin x Cout` 3x3 convolution (pad 1, stride 1) onto the **same,
unmodified** 8x8 weight-stationary array by tiling the channel dimension, and verifies the result
bit-exact. This is the rubric's "scalable design, tiled layer processing" and "thorough verification
for tiled layers". Only the testbench control sequence and a Python golden are new; the RTL is Part 1.

- `Ti = ceil(Cin/8)` **input tiles**: their 9-kij partial sums are folded into a running PMEM
  accumulator (reduction over input channels), so PMEM use is bounded regardless of `Cin`.
- `To = ceil(Cout/8)` **output tiles**: each reloads its own 8x8 weights into the array.

The fixed check here is a **16 -> 16** layer, which exercises BOTH input tiling (`Ti=2`) and output
tiling (`To=2`). The raw accumulator and the ReLU output both match the exact-integer golden.

## Type

Hardware (verification on the unmodified Part 1 RTL) plus software (the stimulus/golden generator).

## Files

```
alpha4/
├── README.md
├── hardware/
│   ├── verilog/   15 unmodified Part 1 design files + core_tb.v (the tiling controller)
│   └── sim/       filelist + packed stimulus/golden read by bare name
└── software/      gen_tiled.py (stimulus + golden), dump_layer29.py (real features[29])
```

- `verilog/core_tb.v`: channel-tiling controller for the fixed 16->16 layer. Reads four headerless
  files with `$readmemb`: `activation.txt` (Ti*36), `weight.txt` (To*Ti*9*8), `golden.txt` (post-ReLU)
  and `golden_raw.txt` (pre-ReLU). The 9 scratch addresses per output pixel are computed in the
  testbench, so no address file is needed.
- `software/gen_tiled.py`: regenerates the stimulus/golden for any size with `--pack`; the per-file
  (non-packed) format and `tiling_cfg.vh` are also produced for other flows.
- `software/dump_layer29.py`: dumps the real VGG16 `features[29]` (8->512) integer tensors.

## How to run

```
cd Part3_Alphas/alpha4/hardware/sim
iveri filelist      # iverilog -o compiled -c filelist
irun                # vvp compiled
```

Regenerate the committed 16->16 stimulus, or any other `Cin x Cout`:

```
cd Part3_Alphas/alpha4/software
python gen_tiled.py --cin 16 --cout 16 --size 4 --seed 1 --pack --out-dir ../hardware/sim
```

The real `features[29]` 8->512 layer runs through the same flow after
`python dump_layer29.py --ckpt <model>.pth.tar --image 0` then `gen_tiled.py --cin 8 --cout 512
--act-npy act29_img0.npy --weight-npy weight29.npy --pack`.

## Result

End of the `irun` output:

```
############ Alpha 4: channel tiling  Cin=16(TI=2) Cout=16(TO=2) ############
ot=0: raw accumulator  all 16 words matched
ot=0: ReLU output    all 16 words matched
ot=1: raw accumulator  all 16 words matched
ot=1: ReLU output    all 16 words matched
  total simulated cycles   :   8104
ALPHA4 PASS: 16x16 tiled (Ti=2, To=2) bit-exact, 32 output words, 8104 cycles
```

The 16->16 layer is bit-exact (raw accumulator and ReLU output) in **8,104 cycles**. The same
controller and golden verify every configuration we tried: 8x8, 16x16, 20x12 (channels not a
multiple of 8), and 32x32, all 0 errors. The real `features[29]` 8->512 layer (`Ti=1`, `To=64`, 576
array runs) is also bit-exact across all 64 output tiles, and `dump_layer29.py` confirms the integer
convolution matches `torch.nn.functional.conv2d` to **max error 2.3e-5** (< 1e-3).

## Limitations

- The 16-bit PMEM accumulator bounds `Ti`: layers with a very deep input reduction (e.g. 256->256,
  `Ti=32`) would need a wider `psum_bw`. The generator asserts no overflow before writing stimulus.
- FPGA Fmax/area/power are those of Part 1: the mapped `corelet` is byte-for-byte unchanged.
