#!/usr/bin/env bash
# Simulate llm_accel_axil through its AXI4-Lite port, replaying the tiny-LLM trace.
# SIM=xsim (default) or SIM=verilator.  N_RUN=<calls> to replay only part (default 27 = 3 tokens).
set -euo pipefail
cd "$(dirname "$0")"
( cd ../../common/tinyllm && python3 make_trace.py > /dev/null )
mkdir -p build/vectors && cp ../../common/tinyllm/build/vectors/params.svh build/vectors/
../../common/run_tb.sh . tb "N_RUN=${N_RUN:-27}" ../../labs/lab03_gemv/rtl/gemv_w4a8.sv rtl/llm_accel_axil.sv tb/tb_axil.sv
