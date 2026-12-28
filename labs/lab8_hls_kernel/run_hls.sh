#!/usr/bin/env bash
# Vitis HLS flow for Lab 8 (Vitis 2025.2):  ./run_hls.sh [csim|csynth|cosim|impl|package|all]
# Co-simulation replays only the first MAX_CALLS GEMV calls (default 9 = one decode step):
# RTL simulation of AXI traffic is far slower than C simulation.
# PART env var selects the device (default U55C: xcu55c-fsvh2892-2L-e; AWS F2: PART=xcvu47p-fsvh2892-2-e; KU5P: PART=xcku5p-ffvb676-2-e).
set -euo pipefail
cd "$(dirname "$0")"
LAB=$(pwd)
PART=${PART:-xcu55c-fsvh2892-2L-e}
STEP=${1:-all}
( cd ../lab5_gemv_coprocessor && python3 make_trace.py > /dev/null )
mkdir -p build
sed -e "s#@PART@#$PART#" -e "s#@LAB@#$LAB#g" hls_config.cfg.in > build/hls_config.cfg
CFG=build/hls_config.cfg
W=build/hls
run() { echo "+ $*"; "$@"; }
case $STEP in csim|all)    run vitis-run --mode hls --csim    --config $CFG --work_dir $W ;; esac
case $STEP in csynth|all)  run v++ -c   --mode hls            --config $CFG --work_dir $W ;; esac
case $STEP in cosim|all)   export MAX_CALLS=${MAX_CALLS:-9}; run vitis-run --mode hls --cosim --config $CFG --work_dir $W ;; esac
case $STEP in impl)        run vitis-run --mode hls --impl    --config $CFG --work_dir $W ;; esac
case $STEP in package)     run vitis-run --mode hls --package --config $CFG --work_dir $W ;; esac
echo "reports: $(find $W -name '*csynth.rpt' 2>/dev/null | head -1)"
