#!/usr/bin/env bash
# Vivado out-of-context synthesis + place & route. PART / PERIOD env vars: see common/run_impl.sh
set -euo pipefail
cd "$(dirname "$0")"
../../common/run_impl.sh . gemv_w4a8 "P=${P:-16},REG_PROD=${REG_PROD:-1}" rtl/gemv_w4a8.sv
