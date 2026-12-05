#!/usr/bin/env bash
# Alpha 6 reconfigurable WS/OS array — self-contained checks + matched layer sweep.
# Both modes run through the SAME core (core_recfg, mode-switched).
#   ./run.sh                                             # WS Part-1 repro + OS array/skew checks
#   ./run.sh sweep <act.npy> <weight.npy> <cin> <cout>   # one matched WS+OS layer, isolated dirs
# Each sim runs in its OWN temp dir (never share a folder between concurrent sims).
# Export PYTHON=/path/to/python-with-numpy for the sweep.
set -e
cd "$(dirname "$0")"
SIM="$(pwd)"; V=../verilog
PYTHON=${PYTHON:-python3}
AV="$(cd "$V" && pwd)"                       # alpha6 reconfigurable RTL
HV="$(cd ../../../hardware/verilog && pwd)"  # unchanged Part 1 modules, reused in place
GEN="$(cd ../../../alpha4/software && pwd)"  # gen_tiled.py reused from Alpha 4
# full file list for a core_recfg build: alpha6 RTL + the reused Part 1 modules
flist(){ for f in core_recfg corelet_recfg mac_array_recfg mac_row_recfg mac_tile_recfg skew_buf sram_32b_os; do echo "$AV/$f.v"; done
         for f in mac l0 ofifo sfu fifo_depth64 fifo_mux_2_1 fifo_mux_8_1 fifo_mux_16_1 sram_32b_w2048 sram_128b_w2048; do echo "$HV/$f.v"; done; }
OS_ARR="$AV/mac_array_recfg.v $AV/mac_row_recfg.v $AV/mac_tile_recfg.v $HV/mac.v $AV/skew_buf.v"

echo "== WS mode: reproduce Part 1 bit-exact =="
iverilog -g2012 -o ws.vvp -c filelist_recfg core_ws_tb.v && vvp ws.vvp | grep -E 'total simulated|No error|errors detected'
echo "== OS array math (synthetic) =="
iverilog -g2012 -o osa.vvp $OS_ARR os_array_tb.v && vvp osa.vvp | grep -E 'OS ARRAY'
echo "== OS path via skew_buf feeders (synthetic) =="
iverilog -g2012 -o oss.vvp $OS_ARR os_skew_tb.v && vvp oss.vvp | grep -E 'OS SKEW'
rm -f ws.vvp osa.vvp oss.vvp

if [ "$1" = "sweep" ]; then
  ACT=$2; WGT=$3; CIN=$4; COUT=$5
  echo "== WS tiled ${CIN}x${COUT} (isolated) =="
  T=$(mktemp -d); cp "$SIM/core_ws_tiled_tb.v" "$T/"; flist > "$T/fl"
  "$PYTHON" "$GEN/gen_tiled.py" --cin $CIN --cout $COUT --size 4 --act-npy "$ACT" --weight-npy "$WGT" --out-dir "$T" >/dev/null
  ( cd "$T" && iverilog -g2012 -o w.vvp -c fl core_ws_tiled_tb.v && vvp w.vvp \
      | grep -E 'RESULT|total simulated|XMEM reads|XMEM writes|PSUM traffic|No error|errors detected' ); rm -rf "$T"
  echo "== OS ${CIN}x${COUT} via integrated core (isolated) =="
  T=$(mktemp -d); cp "$SIM/os_core_tb.v" "$T/"; flist > "$T/fl"
  "$PYTHON" ../../software/os_gen.py --act-npy "$ACT" --weight-npy "$WGT" --pad 1 --stride 1 --out-dir "$T" >/dev/null
  ( cd "$T" && iverilog -g2012 -o o.vvp -c fl os_core_tb.v && vvp o.vvp \
      | grep -E 'array passes|memory-load|activation reads|weight reads|PSUM|total cycles|bit-exact|FAIL' ); rm -rf "$T"
fi
