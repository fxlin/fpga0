#!/usr/bin/env bash
# C simulation of the Lab 7 HLS kernel with plain g++ (no Vitis needed); replays the 603-call tiny-LLM trace.
set -euo pipefail
cd "$(dirname "$0")"
( cd ../../common/tinyllm && python3 make_trace.py > /dev/null )
mkdir -p build
SHIM=../../common/hls_csim_shim
g++ -std=c++17 -O2 -Wno-unknown-pragmas -I"$SHIM" -I"$SHIM/ap_types" -I../../common/hls_tb \
    src/gemv_w4a8_kernel.cpp tb/tb_gemv_w4a8_kernel.cpp -o build/csim_gcc
VEC_DIR=../../common/tinyllm/build/vectors build/csim_gcc
