#!/usr/bin/env bash
# Build Lab 7's hand-written RTL AXI4 kernel (gemv_w4a8_kernel_rtl + Lab 3 gemv_w4a8, 1 DSP)
# as an Alveo U50 .xclbin on akita-fpga-va (Vitis 2022.1).
# Runs with the EXACT SAME run_on_u50.py as the HLS track!
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../../.." && pwd)
WORK=${WORK:-/data00/scratch/ido/u50_llm_rtl}
PLATFORM=${PLATFORM:-xilinx_u50_gen3x16_xdma_5_202210_1}
PART=${PART:-xcu50-fsvh2104-2-e}
FREQ=${FREQ:-200}
JOBS=${JOBS:-32}

mkdir -p "$WORK"
cd "$WORK"

source /opt/xilinx/xrt/setup.sh
source /home/ido/tools/Xilinx/Vitis/2022.1/settings64.sh

echo "=== vivado package_xo (RTL kernel -> .xo) ==="
date -u
T0=$(date +%s)
vivado -mode batch -source "$HERE/package_rtl_xo.tcl" -tclargs "$WORK" "$REPO" "$PART"
T1=$(date +%s)
echo "PACKAGE_DONE WALL=$((T1 - T0))s"

echo "=== v++ -l (link + P&R for U50) ==="
date -u
T2=$(date +%s)
v++ -l -t hw --platform "$PLATFORM" --kernel_frequency "$FREQ" -j "$JOBS" \
    -o gemv_w4a8_kernel_rtl.xclbin gemv_w4a8_kernel_rtl.xo
T3=$(date +%s)
echo "LINK_DONE WALL=$((T3 - T2))s TOTAL=$((T3 - T0))s"
ls -lh gemv_w4a8_kernel_rtl.xo gemv_w4a8_kernel_rtl.xclbin
