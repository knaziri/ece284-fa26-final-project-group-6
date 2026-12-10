# Part1_Vanilla/hardware

Project Part 1, Steps 2 to 4: an 8x8 weight-stationary systolic array for 4-bit signed weights and 4-bit unsigned activations, with its testbench and verification files.

```
hardware/
├── verilog/     15 design files + core_tb.v
├── sim/         filelist and the text files the testbench reads
└── quartus/     FPGA project for corelet and its reports (Step 5, see Part4_docs)
```

## Run

```
cd Part1_Vanilla/hardware/sim
iveri filelist      # iverilog -o compiled -c filelist
irun                # vvp compiled
```

No other flag is needed. Expected output (the 16 per-pixel lines are shortened here):

```
############ psum check: all 324 psum words Data matched (reference model) #############
############ psum check: all 324 psum words Data matched (psum.txt) #############
############ Verification Start during accumulation #############
 1-th output featuremap Data matched! :D
 ...
16-th output featuremap Data matched! :D
############ output check: all 16 outputs Data matched (out.txt) #############
############ stored ReLU outputs in PMEM: all 16 Data matched #############

############ Cycle count (all 9 kij) ############
  L1 (XMEM) writes, act + weight     :    118
  kernel XMEM -> L0                  :     90
  kernel loading to PEs (+intermiss.) :    171
  activation XMEM -> L0              :    342
  execution (+array drain)           :    513
  OFIFO -> PMEM                      :    342
  per-kij reset                      :    117
  SFU accumulation + store back      :    243
  SFU ReLU + store back              :     64
  total simulated cycles             :   2078

############ No error detected ##############
########### Project Completed !! ############
```

To dump waveforms, add a line `+define+VCD` to `sim/filelist`. The run then writes `core_tb.vcd`.

## Hierarchy

```
core.v            top level seen by the testbench: corelet + XMEM + PMEM
├─ sram_32b_w2048.v    XMEM: activation and weight SRAM (L1 scratchpad)
├─ sram_128b_w2048.v   PMEM: psum SRAM, 8 columns x 16 bits
└─ corelet.v           the part that is mapped to the FPGA
   ├─ l0.v             8 row FIFOs at the west side: weights and activations both enter here
   ├─ mac_array.v      8x8 array (mac_row.v, mac_tile.v, mac.v)
   ├─ ofifo.v          8 column FIFOs that collect the psums
   └─ sfu.v            special function unit: accumulation and ReLU, one per column
```

`sfu.v` is the SFP of the project description. There is no IFIFO. `fifo_depth64.v` and `fifo_mux_*.v` are the FIFO building blocks. The SRAMs are outside `corelet.v`.

The parameters `pipe_l0`, `pipe_mac` and `pipe_ofifo` of `core` and `corelet` belong to Alpha 1 (`Part3_Alphas/alpha1`). They default to 0, and with 0 no pipeline register is generated. This parameterized RTL with the defaults is the design that was mapped to the FPGA for the vanilla numbers.

## Testbench stages

`core_tb.v` starts from the course template and acts as the controller. For each of the 9 kernel positions it runs stages 1 to 5, then stages 6 and 7 once:

1. Write the activations (once) and the weights of this kernel position into XMEM.
2. Move the weights from XMEM into L0, then load them into the PE registers.
3. Move the activations from XMEM into L0.
4. Execute: stream the 36 input vectors through the array.
5. Move the psums from OFIFO into PMEM (36 words per kernel position, address `kij*36 + nij`).
6. Accumulate the 9 psums of each output pixel in the SFU and store the sum back to PMEM.
7. Apply ReLU in the SFU and store the result back to PMEM.

## Text files in `sim/`

| File | Lines of data | Content |
|---|---|---|
| `activation.txt` | 36 x 32 bits | Padded 6x6 input, one line per position `nij`, rows 7 to 0 (4 bits each, unsigned) |
| `weight_kij0.txt` to `weight_kij8.txt` | 8 x 32 bits | One line per array column (output channel), rows 7 to 0 (4 bits each, two's complement) |
| `psum.txt` | 324 x 128 bits | Expected array output before accumulation, order `[kij][nij]`, columns 7 to 0 (16 bits each) |
| `out.txt` | 16 x 128 bits | Expected output after accumulation and ReLU, one line per output pixel, columns 7 to 0 |

Every file starts with three comment lines, as in the course files. Array row r is input channel r, and column c is output channel c. The files are written by `../software/gen_stimulus.py`.

## What the testbench checks

1. **Psums**: the 324 words in PMEM after stage 5.
2. **Output after accumulation and ReLU**: the 16 words on `sfp_out` during stage 6.
3. **Stored outputs**: the 16 ReLU words read back from PMEM after stage 7.

Each check is made against a reference model inside the testbench. The model computes the expected psums and outputs from the values the testbench reads from `activation.txt` and `weight_kij*.txt`. The accumulation addresses are also computed in the testbench, so no address file is needed.

Checks 1 and 2 are made a second time against the files:

- `psum.txt` with 324 words is compared with the psums. If it has 16 words instead, it is compared with the final outputs (with and without ReLU).
- `out.txt` is compared with the final outputs if it is present.

So the run still reports a result when only the input files are replaced, or when `psum.txt` holds the final output:

- If `psum.txt` agrees but `out.txt` does not, `out.txt` was written for other inputs. The run prints a note and still ends with "No error detected".
- If the hardware agrees with the reference model but `psum.txt` does not, the run says so instead of printing "No error detected".
- If the hardware differs from the reference model, the run prints the number of errors.

We tested this with random activations and weights (weights from -8 to 7) and with a `psum.txt` computed by a separate Python script in each of the three forms: 324 psums, 16 outputs after ReLU and 16 outputs before ReLU. All three were reported as matched.

## Instruction word `inst[35:0]`

Bits 33 to 0 are the ones of the course template. Bits 34 and 35 were added to store SFU results back to PMEM.

| Bits | Field | Meaning |
|---|---|---|
| 35 | `relu_off` | 0: `sfp_out` is ReLU of the accumulated sum. 1: raw accumulated sum |
| 34 | `sfu_wb` | PMEM write data. 0: OFIFO output. 1: SFU output |
| 33 | `acc` | SFU accumulate. The first cycle of a burst loads, later cycles add |
| 32, 31, 30:20 | `CEN_pmem`, `WEN_pmem`, `A_pmem` | psum SRAM |
| 19, 18, 17:7 | `CEN_xmem`, `WEN_xmem`, `A_xmem` | activation and weight SRAM |
| 6 | `ofifo_rd` | |
| 5, 4 | `ififo_wr`, `ififo_rd` | not used (weight-stationary) |
| 3, 2 | `l0_rd`, `l0_wr` | |
| 1, 0 | `execute`, `load` | |

## FPGA mapping

`quartus/setup.tcl` creates the project with `corelet` as the top level (Cyclone IV GX EP4CGX150DF31I7AD, Quartus Prime 19.1, 8.000 ns clock constraint, 20% input toggle rate). The reports of the run are in `quartus/output_files/`.

```
cd Part1_Vanilla/hardware/quartus
quartus_sh -t setup.tcl
quartus_sh --flow compile corelet
```

Result: Fmax 127.57 MHz at the slow 1200 mV 100 C corner, 17,325 logic elements, 12,099 registers, 298.93 mW core dynamic power. The full table is in the FPGA report in `Part4_docs`.
