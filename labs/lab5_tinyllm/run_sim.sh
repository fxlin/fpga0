#!/usr/bin/env bash
# Simulate this lab's self-checking testbench.  SIM=xsim (default, Vivado) or SIM=verilator.
set -euo pipefail
cd "$(dirname "$0")"
python3 make_trace.py
../../common/run_tb.sh . tb "" ../lab3_gemv/rtl/gemv_w4a8.sv rtl/llm_accel.sv tb/tb_llm.sv
