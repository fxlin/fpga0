#!/usr/bin/env bash
# Build Lab 21's integrated MXU + VPU kernel for Alveo U50 (Vitis 2022.1).
#
#   ./u50/build_u50_xclbin.sh                        # N=32, SRAM_DEPTH=4096, USE_DSP=1 @ 300 MHz
#   FREQ=325 ./u50/build_u50_xclbin.sh               # push higher clock
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../../.." && pwd)
N=${N:-32}
SRAM_DEPTH=${SRAM_DEPTH:-4096}
GAMMA_DEPTH=${GAMMA_DEPTH:-512}
USE_DSP=${USE_DSP:-1}
WORK=${WORK:-/data00/scratch/ido/u50_lab21_vpu_N${N}}
PLATFORM=${PLATFORM:-xilinx_u50_gen3x16_xdma_5_202210_1}
PART=${PART:-xcu50-fsvh2104-2-e}
FREQ=${FREQ:-300}
JOBS=${JOBS:-32}

mkdir -p "$WORK"
cd "$WORK"

source /opt/xilinx/xrt/setup.sh
source /home/ido/tools/Xilinx/Vitis/2022.1/settings64.sh

echo "=== vivado package_xo (Lab 21 MXU+VPU: N=${N}, SRAM_DEPTH=${SRAM_DEPTH}, USE_DSP=${USE_DSP}) ==="
vivado -mode batch -source "$HERE/package_u50_xo.tcl" \
    -tclargs "$WORK" "$REPO" "$PART" "$N" "$SRAM_DEPTH" "$GAMMA_DEPTH" "$USE_DSP"

cp "$HERE/u50_hbm.cfg" "$WORK/link.cfg"

echo "=== v++ -l (HBM[0] weights, HBM[1] I/O staging @ ${FREQ} MHz) ==="
v++ -l -t hw --platform "$PLATFORM" --config "$WORK/link.cfg" \
    --kernel_frequency "$FREQ" -j "$JOBS" \
    -o npu_vpu_kernel.xclbin npu_vpu_kernel.xo
ls -lh npu_vpu_kernel.xo npu_vpu_kernel.xclbin
