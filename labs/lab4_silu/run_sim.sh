#!/usr/bin/env bash
# Simulate this lab's self-checking testbench.  SIM=xsim (default, Vivado) or SIM=verilator.
set -euo pipefail
cd "$(dirname "$0")"
python3 gen_silu_rom.py
../../common/run_tb.sh . tb "" rtl/silu_lut.sv tb/tb_silu.sv
