#!/usr/bin/env bash
# Simulate Lab 21's standalone N-lane VPU (all 6 ops). SIM=xsim (default) or SIM=verilator.
#
#   ./run_sim.sh                  # N=32 (default)
#   N=4  SIM=verilator ./run_sim.sh
#   N=16 SIM=verilator ./run_sim.sh
set -euo pipefail
cd "$(dirname "$0")"

N=${N:-32}
SRAM_DEPTH=${SRAM_DEPTH:-1024}
GAMMA_DEPTH=${GAMMA_DEPTH:-256}

N="$N" SRAM_DEPTH="$SRAM_DEPTH" GAMMA_DEPTH="$GAMMA_DEPTH" python3 gen_vpu_vectors.py

../../common/run_tb.sh . tb "N=${N},SRAM_DEPTH=${SRAM_DEPTH},GAMMA_DEPTH=${GAMMA_DEPTH}" \
  rtl/vpu_rom_tables.sv rtl/vpu_luts.sv rtl/vpu_core.sv tb/tb_vpu.sv
