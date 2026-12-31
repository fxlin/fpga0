#!/usr/bin/env bash
# Vivado out-of-context synthesis + place & route for Lab 20b.
#
#   ./run_impl.sh                                                              # systolic_gemm N=4 packed DSP
#   TOP=systolic_gemm_u50_top N=32 USE_DSP=1 PACK_W2=1 PERIOD=2.22 ./run_impl.sh
set -euo pipefail
cd "$(dirname "$0")"

TOP=${TOP:-systolic_gemm}
USE_DSP=${USE_DSP:-1}
PACK_W2=${PACK_W2:-$USE_DSP}
SUPPORT_W8=${SUPPORT_W8:-$USE_DSP}
PIPE_MREG=${PIPE_MREG:-$USE_DSP}

if [ "$TOP" = "systolic_gemm" ]; then
  ../../common/run_impl.sh . systolic_gemm \
    "N=${N:-4},W_BITS=${W_BITS:-8},USE_DSP=${USE_DSP},PACK_W2=${PACK_W2},SUPPORT_W8=${SUPPORT_W8},PIPE_MREG=${PIPE_MREG}" \
    rtl/pe_ws.sv rtl/systolic_gemm.sv
else
  ../../common/run_impl.sh . "$TOP" \
    "N=${N:-32},SRAM_DEPTH=${SRAM_DEPTH:-4096},USE_DSP=${USE_DSP},PACK_W2=${PACK_W2},SUPPORT_W8=${SUPPORT_W8},PIPE_MREG=${PIPE_MREG}" \
    rtl/axi_rd_dma_512.sv \
    rtl/pe_ws.sv rtl/systolic_gemm.sv \
    rtl/systolic_gemm_core.sv rtl/systolic_gemm_u50_top.sv
fi
