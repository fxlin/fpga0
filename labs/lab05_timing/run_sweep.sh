#!/usr/bin/env bash
# Lab 6: timing-closure experiments on the Lab 3 GEMV engine in Vivado.
#
#   ./run_sweep.sh               # default U55C: REG_PROD 0 vs 1, then lanes P = 8/16/32/64 (~10-30 min)
#   PART=xcvu47p-fsvh2892-2-e ./run_sweep.sh    # on the AWS FPGA Developer AMI (F2's device)
#   PART=xcku5p-ffvb676-2-e ./run_sweep.sh      # smaller Kintex UltraScale+ KU5P fallback
#   PERIOD=2.5 ./run_sweep.sh    # target clock period in ns (default 2.5 = 400 MHz, deliberately tight)
set -euo pipefail
cd "$(dirname "$0")"
export PERIOD=${PERIOD:-2.5}
RTL=../lab03_gemv/rtl/gemv_w4a8.sv
mkdir -p build
: > build/results.txt
for rp in 0 1; do
  TAG=gemv_P16_rp$rp ../../common/run_impl.sh . gemv_w4a8 "P=16,REG_PROD=$rp" $RTL | grep RESULT | tee -a build/results.txt
done
for p in 8 32 64; do
  TAG=gemv_P${p}_rp1 ../../common/run_impl.sh . gemv_w4a8 "P=$p,REG_PROD=1" $RTL | grep RESULT | tee -a build/results.txt
done
python3 summarize.py build/results.txt | tee build/results.md
