#!/usr/bin/env bash
# Build Lab 20b's single-chip multi-TOPS MXU (2x DSP-packed + MREG + multi-CU + optional hybrid LUT)
# for AMD Alveo U50 (Vitis 2022.1).
#
#   NUM_CU=1 FREQ=450 ./u50/build_u50_xclbin.sh                    # Stage 20b-1: 1x packed DSP CU (~1.5-1.8 TOPS)
#   NUM_CU=4 FREQ=420 ./u50/build_u50_xclbin.sh                    # Stage 20b-2: 4x packed DSP CUs (2 SLR0 + 2 SLR1, ~6+ TOPS)
#   NUM_CU=4 NUM_LUT_CU=2 FREQ=360 ./u50/build_u50_xclbin.sh       # Stage 20b-3: Hybrid 4x packed DSP + 2x LUT on SLR1
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../../.." && pwd)
N=${N:-32}
SRAM_DEPTH=${SRAM_DEPTH:-4096}
USE_DSP=${USE_DSP:-1}
PACK_W2=${PACK_W2:-$USE_DSP}
SUPPORT_W8=${SUPPORT_W8:-$USE_DSP}
PIPE_MREG=${PIPE_MREG:-$USE_DSP}
NUM_CU=${NUM_CU:-1}
NUM_LUT_CU=${NUM_LUT_CU:-0}
FREQ=${FREQ:-450}
JOBS=${JOBS:-16}
PLATFORM=${PLATFORM:-xilinx_u50_gen3x16_xdma_5_202210_1}
PART=${PART:-xcu50-fsvh2104-2-e}

TAG="N${N}_p${PACK_W2}_cu${NUM_CU}"
if [ "$NUM_LUT_CU" -gt 0 ]; then
  TAG="${TAG}_lut${NUM_LUT_CU}"
fi
WORK=${WORK:-/data00/scratch/ido/u50_lab20b_${TAG}_f${FREQ}}

mkdir -p "$WORK"
cd "$WORK"

source /opt/xilinx/xrt/setup.sh
source /home/ido/tools/Xilinx/Vitis/2022.1/settings64.sh

echo "=== vivado package_xo: systolic_gemm_kernel (N=${N}, PACK_W2=${PACK_W2}, USE_DSP=${USE_DSP}, MREG=${PIPE_MREG}) ==="
vivado -mode batch -source "$HERE/package_u50_xo.tcl" \
    -tclargs "$WORK" "$REPO" "$PART" "$N" "$SRAM_DEPTH" "$USE_DSP" "$PACK_W2" \
             "systolic_gemm_kernel" "$SUPPORT_W8" "$PIPE_MREG"

XOS=("systolic_gemm_kernel.xo")

if [ "$NUM_LUT_CU" -gt 0 ]; then
  echo "=== vivado package_xo: systolic_gemm_lut (N=${N}, USE_DSP=0, PACK_W2=0, LUT hybrid CUs) ==="
  vivado -mode batch -source "$HERE/package_u50_xo.tcl" \
      -tclargs "$WORK" "$REPO" "$PART" "$N" "$SRAM_DEPTH" "0" "0" \
               "systolic_gemm_lut" "0" "0"
  XOS+=("systolic_gemm_lut.xo")
fi

# Generate Vitis multi-CU connectivity & SLR floorplan config
{
  echo "[connectivity]"
  echo "nk=systolic_gemm_kernel:${NUM_CU}"
  if [ "$NUM_LUT_CU" -gt 0 ]; then
    echo "nk=systolic_gemm_lut:${NUM_LUT_CU}"
  fi

  pc=0
  for i in $(seq 1 "$NUM_CU"); do
    w_pc=$pc
    io_pc=$((pc + 1))
    pc=$((pc + 2))
    echo "sp=systolic_gemm_kernel_${i}.m_axi_w:HBM[${w_pc}]"
    echo "sp=systolic_gemm_kernel_${i}.m_axi_io:HBM[${io_pc}]"
  done

  if [ "$NUM_LUT_CU" -gt 0 ]; then
    for j in $(seq 1 "$NUM_LUT_CU"); do
      w_pc=$pc
      io_pc=$((pc + 1))
      pc=$((pc + 2))
      echo "sp=systolic_gemm_lut_${j}.m_axi_w:HBM[${w_pc}]"
      echo "sp=systolic_gemm_lut_${j}.m_axi_io:HBM[${io_pc}]"
    done
  fi

  # SLR pinning: balance DSP CUs across SLR0 & SLR1 (max 2 packed DSP CUs/SLR = 2,186/2,976 DSPs);
  # pin LUT CUs to SLR1 to avoid SLR0 HBM/shell axi_regslice congestion.
  if [ "$NUM_CU" -eq 1 ]; then
    if [ "$USE_DSP" = "0" ]; then
      echo "slr=systolic_gemm_kernel_1:SLR1"
    else
      echo "slr=systolic_gemm_kernel_1:SLR0"
    fi
  elif [ "$NUM_CU" -eq 2 ]; then
    echo "slr=systolic_gemm_kernel_1:SLR0"
    echo "slr=systolic_gemm_kernel_2:SLR1"
  elif [ "$NUM_CU" -eq 4 ]; then
    echo "slr=systolic_gemm_kernel_1:SLR0"
    echo "slr=systolic_gemm_kernel_2:SLR0"
    echo "slr=systolic_gemm_kernel_3:SLR1"
    echo "slr=systolic_gemm_kernel_4:SLR1"
  fi

  if [ "$NUM_LUT_CU" -gt 0 ]; then
    for j in $(seq 1 "$NUM_LUT_CU"); do
      echo "slr=systolic_gemm_lut_${j}:SLR1"
    done
  fi
} > "$WORK/link.cfg"

echo "=== Generated link.cfg ==="
cat "$WORK/link.cfg"

echo "=== v++ -l (${NUM_CU} DSP CUs + ${NUM_LUT_CU} LUT CUs @ ${FREQ} MHz, JOBS=${JOBS}) ==="
v++ -l -t hw --platform "$PLATFORM" --config "$WORK/link.cfg" \
    --kernel_frequency "$FREQ" -j "$JOBS" \
    -o systolic_gemm_kernel.xclbin "${XOS[@]}"
ls -lh "${XOS[@]}" systolic_gemm_kernel.xclbin
