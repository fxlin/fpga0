#!/usr/bin/env bash
# Build Lab 9's 4-PC 512-bit HBM W4A8 GEMV kernel for Alveo U50 on akita-fpga-va (Vitis 2022.1).
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../../.." && pwd)
WORK=${WORK:-/data00/scratch/ido/u50_hbm_gemv}
PLATFORM=${PLATFORM:-xilinx_u50_gen3x16_xdma_5_202210_1}
PART=${PART:-xcu50-fsvh2104-2-e}
FREQ=${FREQ:-225}
JOBS=${JOBS:-32}

mkdir -p "$WORK"
cd "$WORK"

source /opt/xilinx/xrt/setup.sh
source /home/ido/tools/Xilinx/Vitis/2022.1/settings64.sh

echo "=== vivado package_xo (4-PC 512b RTL kernel -> .xo) ==="
vivado -mode batch -source "$HERE/package_u50_xo.tcl" -tclargs "$WORK" "$REPO" "$PART"

echo "=== v++ -l (link + P&R with 1-to-1 HBM[0..4] mapping @ ${FREQ} MHz) ==="
v++ -l -t hw --platform "$PLATFORM" --config "$HERE/u50_hbm.cfg" \
    --kernel_frequency "$FREQ" -j "$JOBS" \
    -o gemv_hbm_kernel.xclbin gemv_hbm_kernel.xo
ls -lh gemv_hbm_kernel.xo gemv_hbm_kernel.xclbin
