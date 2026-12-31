#!/usr/bin/env bash
# Simulate this lab's self-checking testbench.  SIM=xsim (default, Vivado) or SIM=verilator.
set -euo pipefail
cd "$(dirname "$0")"
../../common/run_tb.sh . tb "" rtl/mac_int8.sv tb/tb_mac.sv
