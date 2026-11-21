#!/usr/bin/env bash
# Vivado out-of-context synthesis + place & route. PART / PERIOD env vars: see common/run_impl.sh
set -euo pipefail
cd "$(dirname "$0")"
../../common/run_impl.sh . mac_int8 "" rtl/mac_int8.sv
