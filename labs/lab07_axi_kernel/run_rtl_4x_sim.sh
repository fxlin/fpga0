#!/usr/bin/env bash
# Simulate Lab 7's 4x row-parallel native 512-bit RTL kernel (4x Lab 3 gemv_w4a8, 4 DSPs)
# replaying the full 603-call tiny-LLM trace against dual 512-bit AXI4 HBM models.
#
#   ./run_rtl_4x_sim.sh                 # xsim default (603 calls)
#   SIM=verilator ./run_rtl_4x_sim.sh   # Verilator (~0.3 s for all 603 calls)
set -euo pipefail
cd "$(dirname "$0")"
( cd ../../common/tinyllm && python3 make_trace.py > /dev/null )
mkdir -p build/vectors
cp ../../common/tinyllm/build/vectors/{params.svh,weights.hex,act.hex,expected.hex,calls.hex} build/vectors/
SRCS=(../lab03_gemv/rtl/gemv_w4a8.sv rtl/gemv_w4a8_kernel_4x_rtl.sv tb/tb_rtl_kernel_4x.sv)
../../common/run_tb.sh . tb "N_RUN=${N_RUN:-603}" "${SRCS[@]}"
