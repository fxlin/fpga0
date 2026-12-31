#!/usr/bin/env bash
# Simulate Lab 20's double-buffered W4A8/W8A8 MXU kernel (systolic_gemm_u50_top) with HBM + I/O BFMs.
#
#   ./run_kernel_sim.sh                        # N=32, USE_DSP=1, SRAM_DEPTH=512 (W4A8 + W8A8)
#   N=16 USE_DSP=0 ./run_kernel_sim.sh         # N=16 with LUT PEs
#   N=64 SRAM_DEPTH=512 ./run_kernel_sim.sh    # N=64 (4,096 PEs)
#   LARGE=1 N=32 SRAM_DEPTH=4096 ./run_kernel_sim.sh
set -euo pipefail
cd "$(dirname "$0")"

N=${N:-32}
SRAM_DEPTH=${SRAM_DEPTH:-512}
USE_DSP=${USE_DSP:-1}

N="$N" SRAM_DEPTH="$SRAM_DEPTH" USE_DSP="$USE_DSP" python3 pack_gemm.py

SRCS=(
  ../lab09_hbm_gemv/rtl/axi_rd_dma_512.sv
  rtl/pe_ws.sv
  rtl/systolic_gemm.sv
  rtl/systolic_gemm_core.sv
  rtl/systolic_gemm_u50_top.sv
  tb/tb_systolic_kernel.sv
)
../../common/run_tb.sh . tb "N=${N},SRAM_DEPTH=${SRAM_DEPTH},USE_DSP=${USE_DSP}" "${SRCS[@]}"
