#!/usr/bin/env bash
# Simulate Lab 20b's 2x-packed high-Fmax W4A8/W8A8 MXU kernel (systolic_gemm_u50_top).
#
#   ./run_kernel_sim.sh                             # N=32, USE_DSP=1, PACK_W2=1, PIPE_MREG=1
#   N=32 USE_DSP=0 PACK_W2=0 ./run_kernel_sim.sh    # LUT PE variant (for hybrid CUs)
#   LARGE=1 N=32 SRAM_DEPTH=4096 ./run_kernel_sim.sh
set -euo pipefail
cd "$(dirname "$0")"

N=${N:-32}
SRAM_DEPTH=${SRAM_DEPTH:-512}
USE_DSP=${USE_DSP:-1}
PACK_W2=${PACK_W2:-$USE_DSP}
SUPPORT_W8=${SUPPORT_W8:-$USE_DSP}
PIPE_MREG=${PIPE_MREG:-$USE_DSP}

N="$N" SRAM_DEPTH="$SRAM_DEPTH" USE_DSP="$USE_DSP" PACK_W2="$PACK_W2" SUPPORT_W8="$SUPPORT_W8" \
    python3 pack_gemm.py

SRCS=(
  rtl/axi_rd_dma_512.sv
  rtl/pe_ws.sv
  rtl/systolic_gemm.sv
  rtl/systolic_gemm_core.sv
  rtl/systolic_gemm_u50_top.sv
  tb/tb_systolic_kernel.sv
)
GENERICS="N=${N},SRAM_DEPTH=${SRAM_DEPTH},USE_DSP=${USE_DSP},PACK_W2=${PACK_W2},SUPPORT_W8=${SUPPORT_W8},PIPE_MREG=${PIPE_MREG}"
../../common/run_tb.sh . tb "$GENERICS" "${SRCS[@]}"
