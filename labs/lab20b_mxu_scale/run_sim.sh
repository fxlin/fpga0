#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
../../common/run_tb.sh . tb "${GENERICS:-}" rtl/pe_ws.sv rtl/systolic_gemm.sv tb/tb_systolic.sv
