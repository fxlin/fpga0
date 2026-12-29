#!/usr/bin/env bash
# Lab 9: Vivado out-of-context synth + P&R for either:
#   TOP=gemv_row_bank ./run_impl.sh      # single-PC 128-lane bank (default)
#   TOP=gemv_hbm_u50_top ./run_impl.sh   # full 4-PC 512-lane HBM AXI4 kernel
set -euo pipefail
cd "$(dirname "$0")"
TOP=${TOP:-gemv_row_bank}
if [[ "$TOP" == "gemv_row_bank" ]]; then
    ../../common/run_impl.sh . gemv_row_bank "R=${R:-8},P=${P:-16},MAX_K_BEATS=${MAX_K_BEATS:-512}" rtl/gemv_row_bank.sv
else
    ../../common/run_impl.sh . gemv_hbm_u50_top "MAX_K_BEATS=${MAX_K_BEATS:-512}" \
        rtl/gemv_row_bank.sv rtl/axi_rd_dma_512.sv rtl/gemv_hbm_core.sv rtl/gemv_hbm_u50_top.sv
fi
