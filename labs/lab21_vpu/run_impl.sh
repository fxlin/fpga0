#!/usr/bin/env bash
# Vivado out-of-context synthesis + place & route for Lab 21 VPU (vpu_core or full npu_vpu_u50_top).
#
#   ./run_impl.sh                                      # vpu_core N=32 (default 4.0 ns)
#   TOP=npu_vpu_u50_top N=32 USE_DSP=1 ./run_impl.sh   # integrated MXU + VPU kernel
set -euo pipefail
cd "$(dirname "$0")"

python3 vpu_golden.py > /dev/null
TOP=${TOP:-vpu_core}
if [ "$TOP" = "vpu_core" ]; then
  ../../common/run_impl.sh . vpu_core \
    "N=${N:-32},SRAM_DEPTH=${SRAM_DEPTH:-4096},GAMMA_DEPTH=${GAMMA_DEPTH:-512}" \
    rtl/vpu_rom_tables.sv rtl/vpu_luts.sv rtl/vpu_core.sv
else
  ../../common/run_impl.sh . "$TOP" \
    "N=${N:-32},SRAM_DEPTH=${SRAM_DEPTH:-4096},GAMMA_DEPTH=${GAMMA_DEPTH:-512},USE_DSP=${USE_DSP:-1}" \
    ../lab09_hbm_gemv/rtl/axi_rd_dma_512.sv \
    ../lab20_mxu/rtl/pe_ws.sv \
    ../lab20_mxu/rtl/systolic_gemm.sv \
    rtl/vpu_rom_tables.sv rtl/vpu_luts.sv rtl/vpu_core.sv \
    rtl/mxu_engine.sv rtl/npu_vpu_core.sv rtl/npu_vpu_u50_top.sv
fi
