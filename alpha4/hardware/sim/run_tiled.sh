#!/usr/bin/env bash
# Alpha 4: generate a tiled stimulus/golden and run the channel-tiling testbench
# on the unmodified Part 1 RTL. Usage:
#   ./run_tiled.sh [CIN] [COUT] [SIZE] [SEED]
# Defaults reproduce the 32x16 (Ti=4, To=2) demo.
set -e
CIN=${1:-32}; COUT=${2:-16}; SIZE=${3:-4}; SEED=${4:-2}
HERE="$(cd "$(dirname "$0")" && pwd)"

python3 -I "$HERE/../../software/gen_tiled.py" --cin "$CIN" --cout "$COUT" --size "$SIZE" --seed "$SEED" --out-dir "$HERE"

cd "$HERE"
iverilog -g2012 -o core_tiled_tb.vvp -c filelist core_tiled_tb.v
vvp core_tiled_tb.vvp
