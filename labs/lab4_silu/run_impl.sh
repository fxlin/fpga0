#!/usr/bin/env bash
# Vivado out-of-context synthesis + place & route. PART / PERIOD env vars: see common/run_impl.sh
# TOP=silu_bank implements the P-lane bank instead of the single unit (P env var, default 16).
set -euo pipefail
cd "$(dirname "$0")"
python3 gen_silu_rom.py    # the ROM file is read by $readmemh during synthesis too
TOP="${TOP:-silu_lut}"
GEN=""; [ "$TOP" = silu_bank ] && GEN="P=${P:-16}"
../../common/run_impl.sh . "$TOP" "$GEN" rtl/silu_lut.sv
