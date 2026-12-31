#!/usr/bin/env bash
# Vivado out-of-context synthesis + place & route of the AXI-Lite accelerator on its own (no AWS
# shell): a quick check of resources and of timing at 250 MHz before the hour-long CL build.
# PART / PERIOD env vars: see common/run_impl.sh
set -euo pipefail
cd "$(dirname "$0")"
../../common/run_impl.sh . llm_accel_axil "" rtl/llm_accel_axil.sv ../../labs/lab03_gemv/rtl/gemv_w4a8.sv
