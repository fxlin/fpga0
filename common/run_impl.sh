#!/usr/bin/env bash
# Run Vivado out-of-context synthesis + implementation for one module.
#
#   common/run_impl.sh <lab_dir> <top> "<GEN=VAL,...>" <files...>
#
#   PART    target device  (default xcku5p-ffvb676-2-e: Kintex UltraScale+ KU5P, free in Vivado
#                           ML Standard / BASIC.  AWS F2: xcvu47p-fsvh2892-2-e, licensed on the
#                           FPGA Developer AMI)
#   PERIOD  clock period in ns (default 4.0 = 250 MHz, the F2 shell's main clock)
#   TAG     output sub-directory name (default: <top>)
#   SYNTH_OPTS  extra synth_design options, e.g. "-max_dsp 0"
#
# Reports land in <lab_dir>/build/impl/<TAG>/; the last line printed starts with RESULT.
set -euo pipefail
LAB=$(cd "$1" && pwd); TOP=$2; GENERICS=$3; shift 3
ROOT=$(cd "$(dirname "$0")/.." && pwd)
PART=${PART:-xcku5p-ffvb676-2-e}
PERIOD=${PERIOD:-4.0}
OUT="build/impl/${TAG:-$TOP}"
cd "$LAB"
mkdir -p "$OUT"
vivado -mode batch -nojournal -log "$OUT/vivado.log" \
       -source "$ROOT/common/vivado/impl_ooc.tcl" \
       -tclargs "$TOP" "$PART" "$PERIOD" "$OUT" "$GENERICS" "$@" > /dev/null
grep "^RESULT" "$OUT/vivado.log" | tail -1
echo "reports: $LAB/$OUT/{timing_summary,critical_paths,util}.rpt"
