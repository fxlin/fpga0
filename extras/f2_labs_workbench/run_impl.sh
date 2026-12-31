#!/usr/bin/env bash
# Vivado out-of-context synthesis + place & route of labs_workbench_axil (no AWS shell).
# PART / PERIOD env vars: see common/run_impl.sh
set -euo pipefail
cd "$(dirname "$0")"
( cd ../../labs/lab04_silu && python3 gen_silu_rom.py > /dev/null )
cp ../../labs/lab04_silu/silu_rom.hex silu_rom.hex
../../common/run_impl.sh . labs_workbench_axil "" \
  rtl/labs_workbench_axil.sv \
  ../../labs/lab00_counter/rtl/counter.sv \
  ../../labs/lab01_mac/rtl/mac_int8.sv \
  ../../labs/lab02_dot/rtl/dot_stream.sv \
  ../../labs/lab04_silu/rtl/silu_lut.sv
