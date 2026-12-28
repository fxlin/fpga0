#!/usr/bin/env bash
# C simulation of the Lab 7 4x row-parallel 512-bit HLS kernel with plain g++ (no Vitis needed).
set -euo pipefail
cd "$(dirname "$0")"
( cd ../../common/tinyllm && python3 make_trace.py > /dev/null )
mkdir -p build
SHIM=../../common/hls_csim_shim
g++ -std=c++17 -O2 -Wno-unknown-pragmas -I"$SHIM" -I"$SHIM/ap_types" -I../../common/hls_tb \
    src/gemv_w4a8_kernel_4x.cpp tb/tb_gemv_w4a8_kernel_4x.cpp -o build/csim_4x_gcc
VEC_DIR=../../common/tinyllm/build/vectors build/csim_4x_gcc
