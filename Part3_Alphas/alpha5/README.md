# Alpha 5: Compressed Activation Memory

## Idea

At the poster session the professor asked what happens when sparsity is *finer than a whole
8-channel vector*, and how memory is handled for the rest. Alpha 5 answers with a **synthesizable
activation decompressor**: each real `features[27]` activation vector is stored as only its non-zero
**2-channel groups** plus a 4-bit bitmap; the padding border is not stored at all. `act_decompressor.v`
walks the `(r,c)` positions, emits a zero vector for every padding position from address logic, and
for each real position pops `popcount(mask)` groups from a two-word data buffer and a small mux places
them into the set slots, filling the rest with zeros. It rebuilds the exact uncompressed vector **one
per cycle** before L0, so every psum is bit-exact. `corelet.v` and every array/FIFO/SRAM module are
reused unmodified; only `core_a5.v` (a thin wrapper that splices the decompressor into the XMEM->L0
path) and `act_decompressor.v` are new.

The fixed check is **CIFAR-10 test image 0 of the grp-2 group-lasso trained model** (Alpha 3's idea
extended to a 2-channel penalty, in `software/finetune_gl2.py`). On this image 92.2% of the 2-channel
groups are zero, so the layer stores only **4 words (2 mask + 2 data)** instead of the 16 a
padding-free design would store, a **-75% activation footprint**, while the decompressed psums and
outputs stay bit-exact.

## Type

Hardware (decompressor + wrapper, Part 1 `corelet` reused) plus software (group-lasso training and the
stimulus generator).

## Files

```
alpha5/
├── README.md
├── hardware/
│   ├── verilog/   act_decompressor.v + core_a5.v + 14 unmodified Part 1 modules + core_tb.v
│   └── sim/       filelist + packed mask/data/weight/golden read by bare name
└── software/      gen_fine.py (stimulus), dump_acts.py (real activations), finetune_gl2.py (training)
```

- `verilog/act_decompressor.v`: the one-vector-per-cycle decompressor (bitmap + non-zero groups ->
  exact vector, padding from `(r,c)`).
- `verilog/core_a5.v`: Part 1 core with the decompressor in the XMEM->L0 path (`act_decomp=1`).
- `verilog/core_tb.v`: writes the compressed mask/data streams to XMEM, lets the decompressor drive
  the L0 writes, runs 9 kij, and checks 324 psum words and 16 ReLU outputs against the golden. Reads
  five headerless files with `$readmemb`: `mask.txt`, `data.txt`, `weight.txt`, `golden_psum.txt`,
  `golden_out.txt`.
- `software/gen_fine.py`: builds the compressed streams + golden from integer activations/weights;
  `--pack` writes the headerless files above. `finetune_gl2.py` produces the grp-2 trained model.

## How to run

```
cd Part3_Alphas/alpha5/hardware/sim
iveri filelist      # iverilog -o compiled -c filelist
irun                # vvp compiled
```

Regenerate the committed stimulus for any image/model/grp:

```
cd Part3_Alphas/alpha5/software
python gen_fine.py --act-npy <img>.npy --weight-npy <w>.npy --grp 2 --pack --out-dir ../hardware/sim
```

(`<img>.npy`/`<w>.npy` come from `dump_acts.py --ckpt <model>.pth.tar`; the grp-2 model from
`finetune_gl2.py`.)

## Result

End of the `irun` output:

```
psum check: all 324 psum words matched
stored ReLU outputs: all 16 matched
############ Alpha 5: compressed activation memory (grp-2, trained image 0) ############
  stored words: 2 mask + 2 data = 4 (vs 16 padding-free); total simulated cycles 2046
ALPHA5 PASS: decompressed path bit-exact (324 psum + 16 outputs), 0 errors
```

The compressed path is bit-exact: the decompressor rebuilds every vector so all 324 psum words and 16
ReLU outputs match the uncompressed golden. On the grp-2 trained model this image stores **4 of 16
words (-75%)**. Over the full test set the grp-2 model averages a **-77% activation footprint vs a
padding-free baseline**; on the untrained model only 22.1% of 2-channel groups are zero, so the saving
there is small. The saving therefore comes from the group-lasso model, not the decompressor alone.

## Limitations

- The decompressor holds the mask stream in registers and is sized for the **16 real positions** of
  `features[27]`; a larger map would need a wider mask buffer or a streaming reload.
- Only the activation path is compressed; weights are loaded as in Part 1.
- The footprint saving depends on the grp-2 group-lasso model; without it the compression barely beats
  a padding-free design.
