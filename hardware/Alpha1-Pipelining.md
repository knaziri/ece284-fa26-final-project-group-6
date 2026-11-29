# Alpha 1: Pipelining the MAC array

Three pipeline registers raise the slow-corner Fmax of the 8x8 array from **127.57 MHz to 192.83 MHz (+51%)** for 2% more logic elements. The outputs are bit-exact and `core_tb.v` runs unmodified.

## Idea

The vanilla design has two critical paths of about 7.8 ns each. Each one does too much in a single cycle:

1. L0 read mux (64:1) → activation/weight register of the first tile.
2. Bottom-row tile: multiply → add → OFIFO write.

We cut both paths with registers, picking each cut from the timing report of the previous step.

![Where the pipeline registers go](../figs/alpha1_pipeline_stages.png)

| Register | Where | Parameter of `corelet` |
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

R2 delays every row by the same cycle, so the psum from the row above still meets the product of the same input. The whole array is only 3 cycles later (one per register), not one per row.

All three parameters default to 0. With the defaults the design is the vanilla one: Quartus gives the same 127.57 MHz, 17,325 logic elements and 619.40 mW as before.

## Results

Cyclone IV GX EP4CGX150DF31I7AD, Quartus Prime 19.1, Slow 1200mV 100C corner. Every number comes from a run that meets its clock constraint.

![Fmax after each pipeline stage](../figs/alpha1_fmax.png)

R1 alone gains only 3%, because the second baseline path is just as long. With R3 added, the limit moves to the multiply-add inside the tiles, and R2 removes it.

![Pipelined vs. baseline](../figs/alpha1_cost_benefit.png)

| | Baseline | Pipelined |
|---|---|---|
| Fmax (Slow 1200mV 100C) | 127.57 MHz | **192.83 MHz** |
| Clock constraint, setup slack | 8.00 ns, +0.161 ns | 5.25 ns, +0.064 ns |
| Throughput (128 ops x Fmax) | 16.3 GOPS | 24.7 GOPS |
| Total power at the constrained clock | 619.40 mW at 125 MHz | 759.06 mW at 190.5 MHz |
| Energy efficiency | 25.8 GOPS/W | 32.1 GOPS/W |
| Total power at 125 MHz | 619.40 mW | 608.82 mW |
| Logic elements | 17,325 | 17,735 |
| Registers | 12,099 | 12,839 |
| Array latency (execute → last OFIFO write, 36 inputs) | 51 cycles | 54 cycles |

- Efficiency improves because static and I/O power are spread over more operations per second.
- Power is a vectorless estimate with 20% input toggle rate (Quartus confidence: low).
- The pipelined critical path is now inside the FIFOs (64:1 read mux and pointer logic). The array is no longer the bottleneck, so going further means redesigning the FIFO.

## How to run

Simulation, from `hardware/`. `tb/alpha1_cfg.v` only sets the three parameters; the testbench and data files are the vanilla ones.

```bash
iverilog -o compiled -c filelist core_tb.v tb/alpha1_cfg.v && vvp compiled
```

Result: 324/324 psum words, 16/16 outputs and 16/16 stored ReLU outputs match. All 8 on/off combinations of the three registers pass, and so does `tb/core_smoke_tb.v`.

FPGA mapping, from `hardware/quartus_alpha1/`:

```bash
quartus_sh -t setup.tcl
quartus_sh --flow compile corelet
```

Figures, from the repository root: `python figs/alpha1_figs.py`.
