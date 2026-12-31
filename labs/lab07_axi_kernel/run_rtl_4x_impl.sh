#!/usr/bin/env bash
# Vivado out-of-context synth + P&R of Lab 7's 4x row-parallel native 512-bit RTL kernel
# (gemv_w4a8_kernel_4x_rtl + 4x Lab 3 gemv_w4a8, 4 DSP48E2) for area/Fmax measurement.
set -euo pipefail
cd "$(dirname "$0")"
../../common/run_impl.sh . gemv_w4a8_kernel_4x_rtl "" ../lab03_gemv/rtl/gemv_w4a8.sv rtl/gemv_w4a8_kernel_4x_rtl.sv
