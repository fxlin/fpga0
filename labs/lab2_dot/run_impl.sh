#!/usr/bin/env bash
# Vivado out-of-context synthesis + place & route. PART / PERIOD env vars: see common/run_impl.sh
set -euo pipefail
cd "$(dirname "$0")"
../../common/run_impl.sh . dot_stream "P=${P:-8}" rtl/dot_stream.sv
