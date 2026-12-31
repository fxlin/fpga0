#!/usr/bin/env bash
# Build Lab 8's W4A8 GEMV DATAFLOW kernel as an Alveo U50 .xclbin on akita-fpga-va (Vitis 2022.1).
# Obeys akita-fpga-va-storage.md: bulky build outputs live under /data00/scratch/ido/u50_llm.
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
WORK=${WORK:-/data00/scratch/ido/u50_llm}
PLATFORM=${PLATFORM:-xilinx_u50_gen3x16_xdma_5_202210_1}
FREQ=${FREQ:-200}
JOBS=${JOBS:-32}

mkdir -p "$WORK"
cp "$HERE/gemv_w4a8_kernel.cpp" "$WORK/gemv_w4a8_kernel.cpp"
cd "$WORK"

source /opt/xilinx/xrt/setup.sh
source /home/ido/tools/Xilinx/Vitis/2022.1/settings64.sh

echo "=== v++ -c (HLS compile) ==="
date -u
T0=$(date +%s)
v++ -c -t hw --platform "$PLATFORM" -k gemv_w4a8_kernel \
    -o gemv_w4a8_kernel.xo gemv_w4a8_kernel.cpp
T1=$(date +%s)
echo "COMPILE_DONE WALL=$((T1 - T0))s"

echo "=== v++ -l (link + P&R for U50) ==="
date -u
T2=$(date +%s)
v++ -l -t hw --platform "$PLATFORM" --kernel_frequency "$FREQ" -j "$JOBS" \
    -o gemv_w4a8_kernel.xclbin gemv_w4a8_kernel.xo
T3=$(date +%s)
echo "LINK_DONE WALL=$((T3 - T2))s TOTAL=$((T3 - T0))s"
ls -lh gemv_w4a8_kernel.xo gemv_w4a8_kernel.xclbin
