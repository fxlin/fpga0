#!/usr/bin/env bash
# Simulate llm_hls_f2_wrapper + exact generated Lab 8 HLS Verilog against a 512-bit AXI4 memory model.
set -euo pipefail
cd "$(dirname "$0")"
( cd ../../labs/lab5_gemv_coprocessor && python3 make_trace.py > /dev/null )
mkdir -p build/vectors
cp hls_rtl/*.vh build/vectors/
cp ../../labs/lab5_gemv_coprocessor/build/vectors/{params.svh,weights.hex,act.hex,expected.hex,calls.hex} build/vectors/
SRCS=(hls_rtl/*.v rtl/llm_hls_f2_wrapper.sv tb/tb_hls_f2_wrapper.sv)
../../common/run_tb.sh . tb "N_RUN=${N_RUN:-27}" "${SRCS[@]}"
