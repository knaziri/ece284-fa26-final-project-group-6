#!/usr/bin/env bash
# Alpha 6 reconfigurable WS/OS array — self-contained checks + layer sweep.
#   ./run.sh                 # WS Part-1 reproduction + OS array/skew checks (committed data only)
#   ./run.sh sweep <act.npy> <weight.npy> <cin> <cout>   # one matched WS+OS layer run
# PYTHON=/path/to/python with numpy may be exported for the sweep.
set -e
cd "$(dirname "$0")"
V=../verilog
PYTHON=${PYTHON:-python3}
OS_SRC="$V/mac_array_recfg.v $V/mac_row_recfg.v $V/mac_tile_recfg.v $V/mac.v $V/skew_buf.v"

echo "== WS mode: reproduce Part 1 bit-exact =="
iverilog -g2012 -o ws.vvp -c filelist_recfg core_ws_tb.v && vvp ws.vvp | grep -E 'total simulated|No error|errors detected'

echo "== OS array math (synthetic matmul) =="
iverilog -g2012 -o osa.vvp $OS_SRC os_array_tb.v && vvp osa.vvp | grep -E 'OS ARRAY'

echo "== OS path via skew_buf feeders (synthetic) =="
iverilog -g2012 -o oss.vvp $OS_SRC os_skew_tb.v && vvp oss.vvp | grep -E 'OS SKEW'

if [ "$1" = "sweep" ]; then
  ACT=$2; WGT=$3; CIN=$4; COUT=$5; RUN=$(mktemp -d)
  echo "== WS tiled ${CIN}x${COUT} =="
  "$PYTHON" ../../software/gen_tiled.py --cin $CIN --cout $COUT --size 4 --act-npy "$ACT" --weight-npy "$WGT" --out-dir . >/dev/null
  iverilog -g2012 -o wst.vvp -c filelist_recfg core_ws_tiled_tb.v && vvp wst.vvp | grep -E 'RESULT|PSUM traffic|total simulated|No error|errors detected'
  echo "== OS ${CIN}x${COUT} =="
  "$PYTHON" ../../software/os_gen.py --act-npy "$ACT" --weight-npy "$WGT" --pad 1 --stride 1 --out-dir "$RUN" >/dev/null
  iverilog -g2012 -o osc.vvp $OS_SRC $V/sfu.v $V/sram_32b_os.v os_core_tb.v
  ( cd "$RUN" && vvp "$OLDPWD/osc.vvp" | grep -E 'array passes|SRAM reads|weight SRAM|PSUM traffic|total cycles|bit-exact|FAIL' )
  rm -rf "$RUN"
fi
rm -f ws.vvp osa.vvp oss.vvp wst.vvp osc.vvp act_it*.txt weight_ot*.txt acc_ot*.txt out_ot*.txt tiling_cfg.vh 2>/dev/null || true
