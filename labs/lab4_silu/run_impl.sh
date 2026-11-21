#!/usr/bin/env bash
# Vivado out-of-context synthesis + place & route. PART / PERIOD env vars: see common/run_impl.sh
set -euo pipefail
cd "$(dirname "$0")"
python3 gen_silu_rom.py    # the ROM file is read by $readmemh during synthesis too
../../common/run_impl.sh . silu_lut "" rtl/silu_lut.sv
