#!/usr/bin/env bash
# Vitis HLS flow for Lab 7's 4x row-parallel native 512-bit kernel (Vitis 2025.2):
#   ./run_hls_4x.sh [csim|csynth|cosim|impl|package|all]
set -euo pipefail
cd "$(dirname "$0")"
LAB=$(pwd)
PART=${PART:-xcu55c-fsvh2892-2L-e}
STEP=${1:-csynth}
( cd ../../common/tinyllm && python3 make_trace.py > /dev/null )
mkdir -p build
sed -e "s#@PART@#$PART#" -e "s#@LAB@#$LAB#g" hls_config_4x.cfg.in > build/hls_4x_config.cfg
CFG=build/hls_4x_config.cfg
W=build/hls_4x
run() { echo "+ $*"; "$@"; }
case $STEP in csim|all)    run vitis-run --mode hls --csim    --config $CFG --work_dir $W ;; esac
case $STEP in csynth|all)  run v++ -c   --mode hls            --config $CFG --work_dir $W ;; esac
case $STEP in cosim|all)   export MAX_CALLS=${MAX_CALLS:-9}; run vitis-run --mode hls --cosim --config $CFG --work_dir $W ;; esac
case $STEP in impl)        run vitis-run --mode hls --impl    --config $CFG --work_dir $W ;; esac
case $STEP in package)     run vitis-run --mode hls --package --config $CFG --work_dir $W ;; esac
echo "reports: $(find $W -name '*csynth.rpt' 2>/dev/null | head -1)"
