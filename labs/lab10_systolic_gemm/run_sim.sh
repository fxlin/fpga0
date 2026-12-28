#!/usr/bin/env bash
# Simulate this lab's self-checking testbench.  SIM=xsim (default, Vivado) or SIM=verilator.
set -euo pipefail
cd "$(dirname "$0")"
../../common/run_tb.sh . tb "${GENERICS:-N=4}" rtl/pe_ws.sv rtl/systolic_gemm.sv tb/tb_systolic.sv
