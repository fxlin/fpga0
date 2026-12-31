#!/usr/bin/env bash
# Simulate the Lab 7 hand-written RTL AXI4 kernel (gemv_w4a8_kernel_rtl + Lab 3 gemv_w4a8)
# replaying the full 603-call tiny-LLM trace against a dual 128-bit AXI4 HBM slave model.
#
#   ./run_rtl_sim.sh                 # xsim default (603 calls)
#   SIM=verilator ./run_rtl_sim.sh   # Verilator (fast, ~1 s for all 603 calls)
#   N_RUN=27 ./run_rtl_sim.sh        # first 3 tokens only
set -euo pipefail
cd "$(dirname "$0")"
( cd ../../common/tinyllm && python3 make_trace.py > /dev/null )
mkdir -p build/vectors
cp ../../common/tinyllm/build/vectors/{params.svh,weights.hex,act.hex,expected.hex,calls.hex} build/vectors/
SRCS=(../lab03_gemv/rtl/gemv_w4a8.sv rtl/gemv_w4a8_kernel_rtl.sv tb/tb_rtl_kernel.sv)
../../common/run_tb.sh . tb "N_RUN=${N_RUN:-603}" "${SRCS[@]}"
