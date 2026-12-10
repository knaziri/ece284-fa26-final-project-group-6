# Part3_Alphas

Project Part 1, Step 6: +alpha. One folder per alpha, each with a README (Idea, Type, Files, How to run, Result).

| Alpha | Folder here | Status |
|---|---|---|
| 1: Pipelining | [`alpha1/`](alpha1/README.md) | In place. Hardware only, runs on its own |
| 2: Sparsity-aware acceleration | `alpha2/` | Not moved yet. Currently in `hardware/` (`hardware/Alpha2-Sparsity.md`) |
| 3: Sparsity-aware training | [`alpha3/`](alpha3/README.md) | In place. Software (group-lasso fine-tuning) and hardware (unmodified Alpha 1 + 2 RTL on the Alpha 3 model), runs on its own |
| 4: Tiling | [`alpha4/`](alpha4/README.md) | In place. Hardware (tiling on the unmodified Part 1 RTL) + software (generator), runs on its own |
| 5: Compressed activation memory | [`alpha5/`](alpha5/README.md) | In place. Hardware (decompressor + Part 1 corelet reused) + software (generator, group-lasso training), runs on its own |
| 6: Reconfigurable WS/OS array | [`alpha6/`](alpha6/README.md) | In place. Hardware (one mode-switched core) + software (generators), runs on its own |

## Layout of an alpha folder

```
alphaN/
├── README.md        Idea, Type, Files, How to run, Result
├── software/        notebooks and scripts, each notebook with a PDF export (delete if hardware only)
└── hardware/        delete if software only
    ├── verilog/     every design file + core_tb.v
    └── sim/         filelist (paths like ../verilog/core.v) + every text file the testbench reads
```

A hardware folder must work on its own, with no file from another part of the repository. The TAs run exactly this, with no other flags:

```
cd Part3_Alphas/alphaN/hardware/sim
iveri filelist      # iverilog -o compiled -c filelist
irun                # vvp compiled
```

So the testbench is named `core_tb.v`, opens its text files by bare name, compiles without `-g2012` and without `-D`, and does the whole check in one run. `alpha1/` is a working example.

Alphas added after the poster session must be named explicitly in the report.
