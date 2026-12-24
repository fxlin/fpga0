#!/usr/bin/env bash
# Vivado out-of-context synthesis + place & route of labs_workbench_axil (no AWS shell).
# PART / PERIOD env vars: see common/run_impl.sh
set -euo pipefail
cd "$(dirname "$0")"
( cd ../../labs/lab4_silu && python3 gen_silu_rom.py > /dev/null )
cp ../../labs/lab4_silu/silu_rom.hex silu_rom.hex
../../common/run_impl.sh . labs_workbench_axil "" \
  rtl/labs_workbench_axil.sv \
  ../../labs/lab0_counter/rtl/counter.sv \
  ../../labs/lab1_mac/rtl/mac_int8.sv \
  ../../labs/lab2_dot/rtl/dot_stream.sv \
  ../../labs/lab4_silu/rtl/silu_lut.sv
