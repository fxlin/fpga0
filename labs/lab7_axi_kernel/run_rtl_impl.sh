#!/usr/bin/env bash
# Vivado out-of-context synth + P&R of the Lab 7 hand-written RTL AXI4 kernel
# (llm_gemv_kernel_rtl + Lab 3 gemv_w4a8) for head-to-head LUT/FF/DSP/Fmax comparison with HLS.
set -euo pipefail
cd "$(dirname "$0")"
../../common/run_impl.sh . llm_gemv_kernel_rtl "" ../lab3_gemv/rtl/gemv_w4a8.sv rtl/llm_gemv_kernel_rtl.sv
