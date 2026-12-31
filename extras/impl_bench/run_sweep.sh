#!/usr/bin/env bash
# Vivado compile-time benchmark: how do wall time and peak memory scale with design size,
# on this machine? N copies of the Lab 3 GEMV engine (see rtl/gemv_bank.sv).
#
#   ./run_sweep.sh                                  # N = 16, 64, 256 on the default U55C
#   PART=xcvu47p-fsvh2892-2-e ./run_sweep.sh        # the F2 device (FPGA Developer AMI)
#   PART=xcku5p-ffvb676-2-e N_LIST="8 32" ./run_sweep.sh   # smaller KU5P fallback
#
# Appends one line per N to build/results.txt: the impl_ooc.tcl RESULT line plus
# wall_s (whole Vivado run) and peak_mb (max of Vivado's per-command peak-memory reports).
set -euo pipefail
cd "$(dirname "$0")"
export PERIOD=${PERIOD:-4.0}
N_LIST=${N_LIST:-"16 64 256"}
GEMV=../../labs/lab03_gemv/rtl/gemv_w4a8.sv
mkdir -p build
: > build/results.txt
for n in $N_LIST; do
  start=$SECONDS
  line=$(TAG=bank_N$n ../../common/run_impl.sh . gemv_bank "N=$n,P=16" $GEMV rtl/gemv_bank.sv \
         | grep '^RESULT')
  wall=$((SECONDS - start))
  peak=$(grep -oE 'peak = [0-9.]+' "build/impl/bank_N$n/vivado.log" \
         | awk -F'= ' '$2 > m {m = $2} END {printf "%d", m}')
  echo "$line wall_s=$wall peak_mb=$peak" | tee -a build/results.txt
done
python3 summarize.py build/results.txt | tee build/results.md
