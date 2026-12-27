#!/usr/bin/env bash
# Run Vivado out-of-context synthesis + implementation for one module.
#
#   common/run_impl.sh <lab_dir> <top> "<GEN=VAL,...>" <files...>
#
#   PART    target device  (default xcu55c-fsvh2892-2L-e: Alveo U55C, free Vivado-for-Alveo license;
#                           AWS F2 twin: xcvu47p-fsvh2892-2-e; free ML Standard fallback: xcku5p-ffvb676-2-e)
#   PERIOD  clock period in ns (default 4.0 = 250 MHz, the F2 shell's main clock)
#   TAG     output sub-directory name (default: <top>)
#   SYNTH_OPTS  extra synth_design options, e.g. "-max_dsp 0"
#
# Reports land in <lab_dir>/build/impl/<TAG>/; the last line printed starts with RESULT.
set -euo pipefail
LAB=$(cd "$1" && pwd); TOP=$2; GENERICS=$3; shift 3
ROOT=$(cd "$(dirname "$0")/.." && pwd)
PART=${PART:-xcu55c-fsvh2892-2L-e}
PERIOD=${PERIOD:-4.0}
OUT="build/impl/${TAG:-$TOP}"
cd "$LAB"
mkdir -p "$OUT"
vivado -mode batch -nojournal -log "$OUT/vivado.log" \
       -source "$ROOT/common/vivado/impl_ooc.tcl" \
       -tclargs "$TOP" "$PART" "$PERIOD" "$OUT" "$GENERICS" "$@" > /dev/null
grep "^RESULT" "$OUT/vivado.log" | tail -1
echo "reports: $LAB/$OUT/{timing_summary,critical_paths,util}.rpt"
