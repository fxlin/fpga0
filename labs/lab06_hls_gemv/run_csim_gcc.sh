#!/usr/bin/env bash
# C simulation WITHOUT Vitis: compile the HLS source + C testbench with plain g++, using AMD's
# open-source ap_int headers and a minimal hls::stream stand-in (common/hls_csim_shim).
# Checks the C++ algorithm only (pragmas are ignored). For synthesis/co-sim use run_hls.sh.
set -euo pipefail
cd "$(dirname "$0")"
python3 ../lab03_gemv/gen_vectors.py > /dev/null
mkdir -p build
SHIM=../../common/hls_csim_shim
TBINC=../../common/hls_tb
g++ -std=c++17 -O2 -Wno-unknown-pragmas -I"$SHIM" -I"$SHIM/ap_types" -I"$TBINC" \
    src/gemv_hls.cpp tb/tb_gemv_hls.cpp -o build/csim_gcc
VEC_DIR=../lab03_gemv/build/vectors build/csim_gcc
