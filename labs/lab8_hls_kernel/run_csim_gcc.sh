#!/usr/bin/env bash
# C simulation of the Lab 8 kernel with plain g++ (no Vitis needed); replays the full Lab 5 trace.
set -euo pipefail
cd "$(dirname "$0")"
( cd ../lab5_gemv_coprocessor && python3 make_trace.py > /dev/null )
mkdir -p build
SHIM=../../common/hls_csim_shim
g++ -std=c++17 -O2 -Wno-unknown-pragmas -I"$SHIM" -I"$SHIM/ap_types" -I../../common/hls_tb \
    src/llm_kernel.cpp tb/tb_llm_kernel.cpp -o build/csim_gcc
VEC_DIR=../lab5_gemv_coprocessor/build/vectors build/csim_gcc
