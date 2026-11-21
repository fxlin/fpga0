#!/usr/bin/env bash
# Simulate this lab's self-checking testbench.  SIM=xsim (default, Vivado) or SIM=verilator.
set -euo pipefail
cd "$(dirname "$0")"
python3 gen_vectors.py
../../common/run_tb.sh . tb "REG_PROD=${REG_PROD:-1}" rtl/gemv_w4a8.sv tb/tb_gemv.sv
