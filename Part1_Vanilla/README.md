# Part1_Vanilla

Project Part 1, Steps 1 to 4: a 4-bit VGG16 with one squeezed 8x8 layer, and the 8x8 weight-stationary systolic array that runs that layer.

| Folder | Step | Content |
|---|---|---|
| [`software/`](software/README.md) | 1 | Quantization-aware training notebook, its PDF export, the model files and the script that writes the simulation text files |
| [`hardware/`](hardware/README.md) | 2 to 4 | RTL core, `core_tb.v`, `filelist` and the verification text files |

The FPGA report (Step 5) is `Part4_docs/ECE284_Team_Group6_FPGA_Report.pdf`. The Quartus project and its reports are in `hardware/quartus/`. The +alpha work (Step 6) is in `Part3_Alphas/`.

## Results

| Item | Result | Where it is printed |
|---|---|---|
| Test accuracy, 4-bit weights and 4-bit activations | 91.97% (9,197 / 10,000) | notebook, section 4 |
| Squeezed layer | `features[27]`: 8 input and 8 output channels, conv then ReLU, no batch normalization | notebook, `print(model)` in section 1 |
| `psum_recovered` (with ReLU) against the next layer's prehooked input | max error 3.8e-06 for the image used in hardware, 1.5e-05 over a batch of 128 | notebook, section 9 |
| RTL simulation, psums before accumulation | 324 of 324 words matched | `core_tb.v` |
| RTL simulation, output after accumulation and ReLU | 16 of 16 words matched | `core_tb.v` |
| Simulated cycles for the whole layer | 2,078 | `core_tb.v` |

## Run the simulation

```
cd Part1_Vanilla/hardware/sim
iveri filelist      # iverilog -o compiled -c filelist
irun                # vvp compiled
```
