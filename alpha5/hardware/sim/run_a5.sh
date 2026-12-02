#!/usr/bin/env bash
# Alpha 5: generate a compressed-activation stimulus and run the decompression
# testbench on the unmodified Part 1 RTL.
#
#   ./run_a5.sh synthetic [SEED] [ZERO_FRAC] [GRP]      # no torch needed
#   ./run_a5.sh real <act_img.npy> <weight.npy> [GRP]   # real features[27] activations
#   ./run_a5.sh bypass [SEED] [ZERO_FRAC] [GRP]         # act_decomp=0 == vanilla regression
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
SW="$HERE/../../software"
MODE=${1:-synthetic}
cd "$HERE"

case "$MODE" in
  synthetic|bypass)
    python3 "$SW/gen_fine.py" --synthetic --seed "${2:-1}" --zero-frac "${3:-0.6}" \
            --grp "${4:-2}" --out-dir "$HERE" ;;
  real)
    python3 "$SW/gen_fine.py" --act-npy "$2" --weight-npy "$3" --grp "${4:-2}" --out-dir "$HERE" ;;
  *) echo "usage: ./run_a5.sh {synthetic|real|bypass} ..."; exit 1 ;;
esac

if [ "$MODE" = bypass ]; then
  iverilog -g2012 -I "$HERE" -DA5_BYPASS -o core_a5_tb.vvp -c filelist core_a5_tb.v
else
  iverilog -g2012 -I "$HERE" -o core_a5_tb.vvp -c filelist core_a5_tb.v
fi
vvp -n core_a5_tb.vvp
