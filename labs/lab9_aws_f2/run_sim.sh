#!/usr/bin/env bash
# Simulate llm_accel_axil through its AXI4-Lite port, replaying Lab 5's trace.
# SIM=xsim (default) or SIM=verilator.  N_RUN=<calls> to replay only part (default 27 = 3 tokens).
set -euo pipefail
cd "$(dirname "$0")"
( cd ../lab5_gemv_coprocessor && python3 make_trace.py > /dev/null )
mkdir -p build/vectors && cp ../lab5_gemv_coprocessor/build/vectors/params.svh build/vectors/
../../common/run_tb.sh . tb "N_RUN=${N_RUN:-27}" ../lab3_gemv/rtl/gemv_w4a8.sv rtl/llm_accel_axil.sv tb/tb_axil.sv
