#!/usr/bin/env bash
# Simulate this lab's self-checking testbench.  SIM=xsim (default, Vivado) or SIM=verilator.
set -euo pipefail
cd "$(dirname "$0")"
../../common/run_tb.sh . tb "${GENERICS:-P=8}" rtl/dot_stream.sv tb/tb_dot.sv
