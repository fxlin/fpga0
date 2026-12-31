#!/usr/bin/env bash
# Simulate Lab 21's integrated MXU + VPU kernel (npu_vpu_u50_top) running a complete
# on-chip W4A8 Transformer SwiGLU MLP block + W8A8 Self-Attention block.
#
#   ./run_mlp_sim.sh                           # N=8 (fast, default)
#   N=32 T=16 D=128 D_FF=256 ./run_mlp_sim.sh  # Alveo U50 N=32 geometry
set -euo pipefail
cd "$(dirname "$0")"

N=${N:-8}
T=${T:-8}
D=${D:-$((N * 4))}
D_FF=${D_FF:-$((D * 2))}
G=${G:-$((N < 32 ? 32 : N))}
L_ATTN=${L_ATTN:-$((N * 4))}
D_HEAD=${D_HEAD:-$((N * 4))}
SRAM_DEPTH=${SRAM_DEPTH:-2048}
GAMMA_DEPTH=${GAMMA_DEPTH:-256}
USE_DSP=${USE_DSP:-1}

N="$N" T="$T" D="$D" D_FF="$D_FF" G="$G" L_ATTN="$L_ATTN" D_HEAD="$D_HEAD" python3 pack_mlp.py

SRCS=(
  ../lab09_hbm_gemv/rtl/axi_rd_dma_512.sv
  ../lab20_mxu/rtl/pe_ws.sv
  ../lab20_mxu/rtl/systolic_gemm.sv
  rtl/vpu_rom_tables.sv
  rtl/vpu_luts.sv
  rtl/vpu_core.sv
  rtl/mxu_engine.sv
  rtl/npu_vpu_core.sv
  rtl/npu_vpu_u50_top.sv
  tb/tb_mlp_block.sv
)
../../common/run_tb.sh . tb "N=${N},SRAM_DEPTH=${SRAM_DEPTH},GAMMA_DEPTH=${GAMMA_DEPTH},USE_DSP=${USE_DSP}" "${SRCS[@]}"
