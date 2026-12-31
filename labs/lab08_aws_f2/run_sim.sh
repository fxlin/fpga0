#!/usr/bin/env bash
# Simulate llm_hls_f2_wrapper + Lab 7's AXI4 kernel (HLS default, or KERNEL=rtl for hand-written
# SystemVerilog) against a 512-bit AXI4 HBM2 memory model with strict 64B full-width assertions.
#
#   ./run_sim.sh                           # HLS kernel, 27 calls (xsim or Verilator)
#   SIM=verilator N_RUN=603 ./run_sim.sh   # full 603-call tiny-LLM replay (HLS track)
#   KERNEL=rtl SIM=verilator N_RUN=603 ./run_sim.sh  # full 603-call replay (RTL track)
set -euo pipefail
cd "$(dirname "$0")"
( cd ../../common/tinyllm && python3 make_trace.py > /dev/null )
mkdir -p build/vectors
cp ../../common/tinyllm/build/vectors/{params.svh,weights.hex,act.hex,expected.hex,calls.hex} build/vectors/
KERNEL=${KERNEL:-hls}
case "$KERNEL" in
  hls)
    cp hls_rtl/*.vh build/vectors/
    SRCS=(hls_rtl/*.v rtl/llm_hls_f2_wrapper.sv tb/tb_hls_f2_wrapper.sv) ;;
  rtl)
    SRCS=(../lab03_gemv/rtl/gemv_w4a8.sv ../lab07_axi_kernel/rtl/gemv_w4a8_kernel_rtl.sv
          rtl/gemv_w4a8_kernel_rtl_shim.sv rtl/llm_hls_f2_wrapper.sv tb/tb_hls_f2_wrapper.sv) ;;
  *) echo "unknown KERNEL=${KERNEL} (expected hls or rtl)"; exit 2 ;;
esac
../../common/run_tb.sh . tb "N_RUN=${N_RUN:-27}" "${SRCS[@]}"
