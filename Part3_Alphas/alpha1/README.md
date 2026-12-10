# Alpha 1: Pipelining the MAC array

## Idea

The vanilla design has two critical paths of about 7.8 ns, and each one does too much in a single cycle:

1. L0 read mux (64:1) to the activation and weight register of the first tile.
2. Bottom-row tile: multiply, add, then OFIFO write.

Three pipeline registers cut these paths. Each cut was chosen from the timing report of the previous step. The slow-corner Fmax rises from 127.57 MHz to 192.83 MHz (+51%) for 2% more logic elements, and the outputs stay bit-exact.

![Where the pipeline registers go](figs/alpha1_pipeline_stages.png)

| Register | Where | Parameter of `core` and `corelet` |
|---|---|---|
| R1 | between the L0 read mux and the array west input | `pipe_l0` |
| R2 | between multiplier and adder, in every MAC tile | `pipe_mac` |
| R3 | between the array south output and the OFIFO | `pipe_ofifo` |

Key logic (`corelet.v`, `mac_tile.v`, `mac_array.v`):

```verilog
l0_out_q, inst_q   <= l0_out, {execute, load};   // R1: data and its flags move together
p_q                <= act * weight;              // R2: stage 1 of the MAC
out_s               = p_q + psum_from_row_above; //     stage 2 of the MAC
valid_q            <= valid;                     //     valid follows R2
ofifo_in, ofifo_wr <= array_out, valid_q;        // R3: psum and its write enable
```

R2 delays every row by the same cycle, so the psum from the row above still meets the product of the same input. The whole array is only 3 cycles later (one per register), not one cycle per row. The control sequence of the testbench does not change.

## Type

Hardware only. There is no `software/` folder: the text files are the Part 1 ones.

## Files

```
alpha1/
├── README.md
├── figs/                    figures used below, and alpha1_figs.py that draws them
└── hardware/
    ├── verilog/             15 design files + core_tb.v
    ├── sim/                 filelist and the text files the testbench reads
    └── quartus/             FPGA project for the pipelined corelet and its reports
```

- `verilog/corelet.v`: R1 (generate block `l0_pipe`) and R3 (generate block `ofifo_pipe`).
- `verilog/mac_tile.v`: R2, the product register between multiplier and adder (generate block `mac_pipe`).
- `verilog/mac_array.v`: delays the valid flags by one cycle so that they follow R2 (generate block `valid_pipe`).
- `verilog/mac_row.v`, `core.v`: pass the parameters down.
- `verilog/core_tb.v`: the Part 1 testbench with `PIPE_L0`, `PIPE_MAC` and `PIPE_OFIFO` set to 1 and an array latency monitor. Stimulus, checks and control sequence are the Part 1 ones.
- The other design files and the text files in `sim/` are the same as in `Part1_Vanilla/hardware`. The folder runs on its own.

All three RTL parameters default to 0. With the defaults no register is generated and the design is the vanilla one.

## How to run

```
cd Part3_Alphas/alpha1/hardware/sim
iveri filelist      # iverilog -o compiled -c filelist
irun                # vvp compiled
```

To simulate the unpipelined core with the same testbench, set `PIPE_L0`, `PIPE_MAC` and `PIPE_OFIFO` to 0 at the top of `verilog/core_tb.v`.

FPGA mapping (Quartus Prime 19.1, `corelet` as top level, the three parameters set to 1, 5.250 ns clock constraint):

```
cd Part3_Alphas/alpha1/hardware/quartus
quartus_sh -t setup.tcl
quartus_sh --flow compile corelet
```

The reports of our run are in `hardware/quartus/output_files/`. Figures: `python figs/alpha1_figs.py`.

## Result

Simulation with the three registers on (end of the `irun` output):

```
############ psum check: all 324 psum words Data matched (reference model) #############
############ psum check: all 324 psum words Data matched (psum.txt) #############
############ output check: all 16 outputs Data matched (out.txt) #############
############ stored ReLU outputs in PMEM: all 16 Data matched #############
  total simulated cycles             :   2078
############ Alpha 1: pipeline registers  R1 (L0 -> array) = 1, R2 (multiply | add) = 1, R3 (array -> OFIFO) = 1
############ Alpha 1: array latency, first execute -> last OFIFO write (36 inputs) = 54 cycles
############ No error detected ##############
```

With the three parameters at 0 the same testbench prints 51 cycles. All 8 on/off combinations of the three registers pass with no error, and each register adds one cycle of latency. The total stays at 2,078 cycles because the testbench waits a fixed 20 cycles for the array to drain, which covers both cases.

FPGA, Cyclone IV GX EP4CGX150DF31I7AD, slow 1200 mV 100 C corner. Each column is a run that meets its own clock constraint:

| | Vanilla | Pipelined |
|---|---|---|
| Fmax | 127.57 MHz | **192.83 MHz** |
| Clock constraint, setup slack | 8.00 ns, +0.161 ns | 5.25 ns, +0.064 ns |
| Throughput (128 operations x Fmax) | 16.3 GOPs/s | 24.7 GOPs/s |
| Total power at the constrained clock | 619.40 mW at 125 MHz | 759.06 mW at 190.5 MHz |
| Core dynamic power at the constrained clock | 298.93 mW | 414.23 mW |
| TOPs/W (GOPs/s at Fmax / core dynamic power in mW) | 0.0546 | 0.0596 |
| Throughput per total power, both at the constrained clock | 25.8 GOPs/s/W | 32.1 GOPs/s/W |
| Logic elements | 17,325 | 17,735 |
| Registers | 12,099 | 12,839 |
| Array latency (first execute to last OFIFO write, 36 inputs) | 51 cycles | 54 cycles |

Fmax after each register was added:

![Fmax after each pipeline stage](figs/alpha1_fmax.png)

| Registers on | none | R1 | R1 + R3 | R1 + R2 + R3 |
|---|---|---|---|---|
| Fmax (MHz) | 127.57 | 130.91 | 147.82 | 192.83 |

R1 alone gains only 3%, because the second vanilla path is just as long. With R3 added, the limit moves to the multiply and add inside the tiles, and R2 removes it. Reports are kept for the first and the last column (`Part1_Vanilla/hardware/quartus` and `hardware/quartus` here). The two intermediate values come from the same flow with one or two parameters set.

![Pipelined against vanilla](figs/alpha1_cost_benefit.png)

Notes:

- Power is a vectorless estimate with a 20% input toggle rate. Quartus rates its confidence as low.
- The pipelined critical path is inside the FIFOs (L0 read pointer through the 64:1 read mux to R1, then the OFIFO pointer logic). The array is no longer the bottleneck, so a further gain needs a different FIFO.
