# Alpha 2: Two-Level Sparsity Exploitation (Zero-Vector Skipping + PE Zero-Gating)

Exploiting activation and weight sparsity in the real 4-bit VGG16 `features[27]` layer cuts active MAC multiplications by **84.8%** (`20,736 → 3,142`), pipelined product-register switching by **67.6%**, on-chip dataflow SRAM accesses by **48.5%** (`792 → 408`), and total layer cycles by **30.2%** (`2,078 → 1,451`, **1.43×**; **1.71×** on compute/dataflow stages). Combined with Alpha 1's 192.83 MHz clock, end-to-end layer latency drops from **16.29 µs to 7.52 µs (2.17×)**. All outputs are bit-exact (`0 errors`) and both vanilla `core_tb.v` and Alpha 1 run unmodified.

## Motivation: Measured Sparsity of VGG16 `features[27]`

Because `features[24]` ends with ReLU and `features[27]` uses `padding=1` on a `4×4` feature map (`6×6` padded), most MAC work in the vanilla array multiplies by zero:

| Quantity (`features[27]`, test image 0) | Zeros / Total | Sparsity |
|---|---:|---:|
| Padded input activations (`6×6×8`) | 238 / 288 | **82.6%** |
| Unpadded core activations (`4×4×8`, pure ReLU) | 78 / 128 | **60.9%** |
| All-zero activation vectors (`nij` with all 8 rows = 0) | 20 / 36 | **55.6%** |
| Quantized 4-bit weights (`8×8×9`) | 81 / 576 | **14.1%** |
| Total MAC operations with `a == 0` or `w == 0` | 17,594 / 20,736 | **84.8%** |

## Architecture

We add two orthogonal, parameter-gated RTL mechanisms (`zero_skip` and `zero_gate`, both default `0` = vanilla design):

![Two-level sparsity architecture](../figs/alpha2_arch.png)

### Level 2: Hardware Zero-Vector Skipping (`zero_skip = 1` in `corelet.v`)
- Reuses `inst[4]` (`skip_en`, unused in weight-stationary mode, `0` in vanilla `core_tb.v`).
- On `kij = 0`, activations stream from XMEM through a 32-bit zero-vector comparator (`l0_in == 0`). All-zero vectors are gated out before entering L0 (`l0_wr_eff = 0`), while `corelet.zero_skip_unit` records a 64-bit hardware non-zero bitmap (`nz_bitmap_q`) and count (`nz_count_q = 16`).
- On `kij = 1..8`, only the 16 non-zero activations are fetched from XMEM. Across all 9 kernel positions, the array executes **16 cycles instead of 36**, OFIFO writes **144 psums instead of 324** (`-55.6%`), and SFU accumulation skips every zero-vector tap (**100 PMEM reads instead of 144**, `-30.6%`).

### Level 1: Fine-Grained PE Zero-Gating (`zero_gate = 1` in `mac_tile.v`)
Even inside the 16 non-zero vectors, **65.9%** of MAC operations still have `a == 0` or `w == 0`. Inside every PE (`mac_tile.v`):

```verilog
wire mul_en = inst_q[1] & (|a_q) & (|b_q);
wire signed [bw:0]   a_iso  = mul_en ? {1'b0, a_q} : 0; // isolate activation only
wire signed [bw-1:0] b_s    = b_q;                      // keep stationary weight un-gated!
wire signed [2*bw:0] prod_w = a_iso * b_s;
// When pipe=1 (Alpha 1 + Alpha 2):
always @(posedge clk) if (mul_en) p_q <= prod_w;        // clock-enable gated product reg
assign mac_out = nz_q ? (p_q + c_s) : c_s;              // zero-bypass around psum adder
```

- **Key WS design insight:** gating the stationary weight `b_q` to `0` on `a == 0` would *increase* weight-input toggling (`2,330 → 6,720` transitions) because `b_q` otherwise stays constant for the entire `kij`. Isolating only `a_iso` while keeping `b_s = b_q` stationary cuts total multiplier input toggles by **49.6%** (`a_iso` alone by **59.2%**).
- **Zero extra latency:** composes cleanly with both `pipe = 0` (vanilla) and `pipe = 1` (Alpha 1).

## Results (Real VGG16 `features[27]`, Bit-Exact 0 Errors)

![Stage-by-stage cycle breakdown](../figs/alpha2_breakdown.png)

![Sparsity-aware vs. baseline](../figs/alpha2_cost_benefit.png)

| Metric | Vanilla | Alpha 1 (Pipe) | Alpha 2 (Sep. ReLU) | Alpha 1 + Alpha 2 (Fused ReLU) | Improvement vs. Vanilla |
|---|---:|---:|---:|---:|---:|
| Active MAC multiplies | 20,736 | 20,736 | **3,142** | **3,142** | **-84.8%** |
| Multiplier input toggles (`a + b`) | 14,306 | 14,306 | **7,216** | **7,216** | **-49.6%** |
| Product reg (`p_q`) toggles | — | 24,018 | — | **7,774** | **-67.6% vs. A1** |
| MAC output (`mac_out`) toggles | 77,764 | 77,764 | **45,740** | **45,740** | **-41.2%** |
| On-chip dataflow SRAM accesses | 792 | 792 | **408** | **408** | **-48.5%** |
| Compute & dataflow cycles | 1,504 | 1,504 | **941** | **877** | **-41.7% (1.71×)** |
| Total simulated cycles | 2,078 | 2,078 | **1,515** | **1,451** | **-30.2% (1.43×)** |
| End-to-end layer latency* | 16.29 µs | 10.78 µs | 11.88 µs | **7.52 µs** | **2.17× faster** |

*\*Wall-clock latency uses the Quartus Slow 1200mV 100C Fmax (`127.57 MHz` vanilla, `192.83 MHz` Alpha 1 pipelined). Switching activity is measured directly as exact bit-toggles across all 64 MAC tiles from the real-weight VCD dumps.*

## How to Run

All commands run from `hardware/`:

```bash
# 1. Vanilla and Alpha 1 regression (unmodified core_tb.v)
iverilog -g2012 -o sim.vvp -c filelist core_tb.v && vvp sim.vvp
iverilog -g2012 -o sim.vvp -c filelist core_tb.v tb/alpha1_cfg.v && vvp sim.vvp

# 2. PE zero-gating alone on unmodified core_tb.v (with or without Alpha 1)
iverilog -g2012 -o sim.vvp -c filelist core_tb.v tb/alpha2_cfg.v && vvp sim.vvp
iverilog -g2012 -o sim.vvp -c filelist core_tb.v tb/alpha1_cfg.v tb/alpha2_cfg.v && vvp sim.vvp

# 3. Full Alpha 2 (zero-vector skipping + PE zero-gating)
iverilog -g2012 -o sim.vvp -c filelist tb/core_alpha2_tb.v && vvp sim.vvp

# 4. Combined Alpha 1 + Alpha 2 (separate ReLU or fused ReLU)
iverilog -g2012 -o sim.vvp -c filelist -DPIPE=1 tb/core_alpha2_tb.v && vvp sim.vvp
iverilog -g2012 -o sim.vvp -c filelist -DPIPE=1 -DFUSED_RELU=1 tb/core_alpha2_tb.v && vvp sim.vvp
```

Quartus FPGA flow (from `hardware/quartus_alpha2/`):

```bash
quartus_sh -t setup.tcl
quartus_sh --flow compile corelet
```

Poster figures (from repository root): `python figs/alpha2_figs.py`.
