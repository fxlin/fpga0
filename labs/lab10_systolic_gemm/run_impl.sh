#!/usr/bin/env bash
# Vivado out-of-context synthesis + place & route. PART / PERIOD env vars: see common/run_impl.sh
set -euo pipefail
cd "$(dirname "$0")"
../../common/run_impl.sh . systolic_gemm "N=${N:-4}" rtl/pe_ws.sv rtl/systolic_gemm.sv
