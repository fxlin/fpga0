#!/usr/bin/env bash
# Lab 9: pack W4A8 matrices (including K=4096) and simulate the C=4 x 512-bit HBM GEMV kernel.
#   ./run_sim.sh                  # xsim default
#   SIM=verilator ./run_sim.sh    # Verilator (~0.5 s)
#   LARGE=1 SIM=verilator ./run_sim.sh  # adds a full 4096x4096 Llama-8B projection!
set -euo pipefail
cd "$(dirname "$0")"
python3 pack_weights.py
SRCS=(
    rtl/gemv_row_bank.sv
    rtl/axi_rd_dma_512.sv
    rtl/gemv_hbm_core.sv
    rtl/gemv_hbm_u50_top.sv
    tb/tb_hbm_gemv.sv
)
../../common/run_tb.sh . tb "" "${SRCS[@]}"
