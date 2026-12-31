#!/usr/bin/env bash
# Vivado out-of-context synthesis + place & route. PART / PERIOD env vars: see common/run_impl.sh
#
#   ./run_impl.sh                                               # systolic_gemm N=4 (default)
#   N=8 ./run_impl.sh                                           # systolic_gemm N=8
#   TOP=systolic_gemm_u50_top N=32 USE_DSP=0 ./run_impl.sh      # full W4A8 kernel (LUT PEs)
#   TOP=systolic_gemm_u50_top N=32 USE_DSP=1 ./run_impl.sh      # full W4A8 kernel (DSP48E2 PEs)
set -euo pipefail
cd "$(dirname "$0")"

TOP=${TOP:-systolic_gemm}
if [ "$TOP" = "systolic_gemm" ]; then
  ../../common/run_impl.sh . systolic_gemm \
    "N=${N:-4},W_BITS=${W_BITS:-8},USE_DSP=${USE_DSP:-0}" \
    rtl/pe_ws.sv rtl/systolic_gemm.sv
else
  ../../common/run_impl.sh . "$TOP" \
    "N=${N:-32},SRAM_DEPTH=${SRAM_DEPTH:-4096},USE_DSP=${USE_DSP:-0}" \
    ../lab09_hbm_gemv/rtl/axi_rd_dma_512.sv \
    rtl/pe_ws.sv rtl/systolic_gemm.sv \
    rtl/systolic_gemm_core.sv rtl/systolic_gemm_u50_top.sv
fi
