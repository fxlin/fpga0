#!/usr/bin/env bash
# Build Lab 10's parameterized N x N W4A8 systolic GEMM kernel for Alveo U50 (Vitis 2022.1).
#
#   ./u50/build_u50_xclbin.sh                        # N=32, SRAM_DEPTH=4096, USE_DSP=0 (SLR1) @ 225 MHz
#   N=32 USE_DSP=1 ./u50/build_u50_xclbin.sh         # N=32 with 1 DSP48E2/PE (SLR0) for LUT vs DSP study
#   N=16 SRAM_DEPTH=4096 ./u50/build_u50_xclbin.sh   # smaller/faster build
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../../.." && pwd)
N=${N:-32}
SRAM_DEPTH=${SRAM_DEPTH:-4096}
USE_DSP=${USE_DSP:-0}
# LUT-PE arrays (57k LUT + 7k CARRY8 at N=32) congest SLR0's HBM/shell axi_regslice corridor;
# default USE_DSP=0 to SLR1 (0% congestion) while DSP-PE fits cleanly in SLR0.
if [ -z "${SLR+x}" ]; then
  if [ "$USE_DSP" = "0" ] && [ "$N" -ge 32 ]; then
    SLR=SLR1
  else
    SLR=""
  fi
fi
WORK=${WORK:-/data00/scratch/ido/u50_systolic_N${N}_dsp${USE_DSP}}
PLATFORM=${PLATFORM:-xilinx_u50_gen3x16_xdma_5_202210_1}
PART=${PART:-xcu50-fsvh2104-2-e}
FREQ=${FREQ:-225}
JOBS=${JOBS:-32}

mkdir -p "$WORK"
cd "$WORK"

source /opt/xilinx/xrt/setup.sh
source /home/ido/tools/Xilinx/Vitis/2022.1/settings64.sh

echo "=== vivado package_xo (N=${N}, SRAM_DEPTH=${SRAM_DEPTH}, USE_DSP=${USE_DSP} -> .xo) ==="
vivado -mode batch -source "$HERE/package_u50_xo.tcl" \
    -tclargs "$WORK" "$REPO" "$PART" "$N" "$SRAM_DEPTH" "$USE_DSP"

cp "$HERE/u50_hbm.cfg" "$WORK/link.cfg"
if [ -n "$SLR" ]; then
  echo "slr=systolic_gemm_kernel_1:${SLR}" >> "$WORK/link.cfg"
fi

echo "=== v++ -l (HBM[0] weights, HBM[1] act/y staging, SLR=${SLR:-auto} @ ${FREQ} MHz) ==="
v++ -l -t hw --platform "$PLATFORM" --config "$WORK/link.cfg" \
    --kernel_frequency "$FREQ" -j "$JOBS" \
    -o systolic_gemm_kernel.xclbin systolic_gemm_kernel.xo
ls -lh systolic_gemm_kernel.xo systolic_gemm_kernel.xclbin
