#!/usr/bin/env bash
# Simulate Lab 8's bridgeless 512-bit F2 wrapper (llm_f2_512_wrapper + 4x row-parallel
# gemv_w4a8_kernel_4x_rtl) against a 512-bit AXI4 HBM2 model with strict 64B assertions.
#
#   ./run_sim_4x.sh                       # xsim default (603 calls)
#   SIM=verilator ./run_sim_4x.sh         # Verilator (~0.2 s for all 603 calls)
set -euo pipefail
cd "$(dirname "$0")"
( cd ../../common/tinyllm && python3 make_trace.py > /dev/null )
mkdir -p build/vectors
cp ../../common/tinyllm/build/vectors/{params.svh,weights.hex,act.hex,expected.hex,calls.hex} build/vectors/
SRCS=(../lab03_gemv/rtl/gemv_w4a8.sv ../lab07_axi_kernel/rtl/gemv_w4a8_kernel_4x_rtl.sv
      rtl/llm_f2_512_wrapper.sv tb/tb_f2_512_wrapper.sv)
../../common/run_tb.sh . tb "N_RUN=${N_RUN:-603}" "${SRCS[@]}"
