#!/usr/bin/env bash
# Simulate labs_workbench_axil through its AXI4-Lite port (Labs 0, 1, 2, 4).
# SIM=xsim (default when Vivado is present) or SIM=verilator.
set -euo pipefail
cd "$(dirname "$0")"
( cd ../../labs/lab4_silu && python3 gen_silu_rom.py > /dev/null )
mkdir -p build/vectors
cp ../../labs/lab4_silu/silu_rom.hex build/vectors/silu_rom.hex
cp ../../labs/lab4_silu/build/vectors/silu_expected.hex build/vectors/silu_expected.hex
../../common/run_tb.sh . tb "" \
  ../../labs/lab0_counter/rtl/counter.sv \
  ../../labs/lab1_mac/rtl/mac_int8.sv \
  ../../labs/lab2_dot/rtl/dot_stream.sv \
  ../../labs/lab4_silu/rtl/silu_lut.sv \
  rtl/labs_workbench_axil.sv \
  tb/tb_workbench.sv
