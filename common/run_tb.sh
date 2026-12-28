#!/usr/bin/env bash
# Build and run a self-checking SystemVerilog testbench.
#
#   common/run_tb.sh <lab_dir> <tb_top> "<GENERIC=VAL,...>" <source files...>
#
#   SIM=xsim       (default) AMD Vivado simulator: xvlog -> xelab -> xsim
#   SIM=verilator  open-source alternative (Verilator >= 5.036, --binary --timing)
#   SIM unset      xsim; falls back to Verilator (with a note) when xvlog isn't on PATH
#
# Runs with the lab directory as the working directory, so testbenches open their
# vector files with paths like "build/vectors/act.hex". Exit code is non-zero if the
# testbench reports failure (it ends with $fatal) or never prints "TEST PASSED".
set -euo pipefail

LAB=$(cd "$1" && pwd); TOP=$2; GENERICS=$3; shift 3
cd "$LAB"
mkdir -p build
if [ -z "${SIM:-}" ] && ! command -v xvlog >/dev/null && command -v verilator >/dev/null; then
  echo ">>> xvlog not on PATH (no Vivado here): using SIM=verilator"; SIM=verilator
fi
SIM=${SIM:-xsim}
LOG="build/${TOP}_${SIM}.log"

IFS=',' read -ra GLIST <<< "$GENERICS"

case "$SIM" in
  xsim)
    GEN=(); for g in ${GLIST[@]+"${GLIST[@]}"}; do [ -n "$g" ] && GEN+=(-generic_top "$g"); done
    xvlog -sv -i tb -i build/vectors -log build/xvlog.log "$@"
    xelab "$TOP" -s "${TOP}_snap" -debug typical -timescale 1ns/1ps ${GEN[@]+"${GEN[@]}"} -log build/xelab.log
    xsim "${TOP}_snap" -R -log "$LOG" ;;
  verilator)
    GEN=(); for g in ${GLIST[@]+"${GLIST[@]}"}; do [ -n "$g" ] && GEN+=("-G$g"); done
    verilator --binary --timing --timescale 1ns/1ps -Wall -Wno-fatal -Wno-DECLFILENAME -Wno-UNUSEDPARAM -Wno-PROCASSINIT \
              --top-module "$TOP" -Itb -Ibuild/vectors ${GEN[@]+"${GEN[@]}"} \
              --Mdir "build/obj_${TOP}" -o "V${TOP}" "$@" > build/verilator_build.log 2>&1 \
      || { cat build/verilator_build.log; exit 1; }
    "build/obj_${TOP}/V${TOP}" | tee "$LOG" ;;
  *) echo "unknown SIM=${SIM}"; exit 2 ;;
esac

grep -q "TEST PASSED" "$LOG" || { echo ">>> TEST FAILED (see $LAB/$LOG)"; exit 1; }
