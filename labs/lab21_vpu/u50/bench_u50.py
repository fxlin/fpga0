#!/usr/bin/env python3
"""Verify & benchmark Lab 21's integrated MXU + VPU + Command Sequencer kernel on physical Alveo U50.

Loads a compiled 256-bit command list into on-chip cmd_sram once (CMD_LOAD_CMDS), then executes
a complete W4A8 Transformer SwiGLU MLP block (12 ops e2e / 9 ops on-chip) and a W8A8 Causal
Self-Attention block (5 ops e2e / 3 ops on-chip) in a SINGLE ap_start via CMD_RUN_SEQ, verifying
0 bit mismatches against vpu_golden.py and comparing single-launch vs. per-op host dispatch.

    source /opt/xilinx/xrt/setup.sh
    python3 labs/lab21_vpu/u50/bench_u50.py \
        --xclbin /data00/scratch/ido/u50_lab21_vpu_N32_seq/npu_vpu_kernel.xclbin \
        --T 32 --D 256 --D_ff 512 --G 128 --L 256 --d_head 128 --iters 20
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, "/opt/xilinx/xrt/python")

import numpy as np  # noqa: E402
import pyxrt  # noqa: E402

HERE = Path(__file__).resolve().parent
LAB21 = HERE.parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(LAB21))
sys.path.insert(0, str(ROOT / "labs" / "lab20_mxu"))

from pack_gemm import unpack_out_tile_major  # noqa: E402
from pack_mlp import CMD_LOAD_CMDS, CMD_RUN_SEQ, build_program  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--xclbin", required=True)
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--N", type=int, default=32)
    ap.add_argument("--T", type=int, default=32)
    ap.add_argument("--D", type=int, default=256)
    ap.add_argument("--D_ff", type=int, default=512)
    ap.add_argument("--G", type=int, default=128)
    ap.add_argument("--L", type=int, default=256)
    ap.add_argument("--d_head", type=int, default=128)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--compare-per-op", action="store_true",
                    help="Also time legacy per-op host dispatch for direct speedup comparison")
    args = ap.parse_args()

    prog = build_program(args.N, args.T, args.D, args.D_ff, args.G, args.L, args.d_head)
    w_raw = b"".join(prog["w_beats"])
    io_raw = b"".join(prog["io_beats"])
    n_cmds = len(prog["cmds"])

    dev = pyxrt.device(args.device)
    uuid = dev.load_xclbin(args.xclbin)
    krnl = pyxrt.kernel(dev, uuid, "npu_vpu_kernel")

    bo_io = pyxrt.bo(dev, max(len(io_raw), 4096), pyxrt.bo.flags.normal, krnl.group_id(0))
    bo_w  = pyxrt.bo(dev, max(len(w_raw),  4096), pyxrt.bo.flags.normal, krnl.group_id(1))
    bo_io.write(io_raw, 0)
    bo_w.write(w_raw, 0)
    bo_io.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE, len(io_raw), 0)
    bo_w.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE, len(w_raw), 0)

    # 1) Load compiled 256-bit command descriptors into on-chip cmd_sram[0..n_cmds-1] once
    cmd_off_bytes = prog["cmd_io_off"] * 64
    sub_cmd_bo = pyxrt.bo(bo_io, max(64, len(io_raw) - cmd_off_bytes), cmd_off_bytes)
    krnl(sub_cmd_bo, bo_w, CMD_LOAD_CMDS, (prog["cmd_io_nb"] << 16) | n_cmds, 0, 0, 0, 0).wait()

    def run_seq(start_pc: int, count: int) -> None:
        krnl(bo_io, bo_w, CMD_RUN_SEQ, count, 0, start_pc, 0, 0).wait()

    # 2) Functional bit-exact verification using 1 ap_start per block (ZERO sub-BOs!)
    run_seq(0, 12)   # Full W4A8 SwiGLU MLP block
    run_seq(12, 5)   # Full W8A8 Causal Attention block
    bo_io.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE, len(io_raw), 0)
    io_back = bytes(bo_io.read(len(io_raw), 0))

    mlp_off = prog["mlp_io_off"] * 64
    mlp_bytes = args.T * args.D * 8
    mlp_got = unpack_out_tile_major(io_back[mlp_off:mlp_off + mlp_bytes], args.T, args.D, args.N)
    mlp_err = int(np.count_nonzero(mlp_got != prog["mlp_exp"]))

    attn_off = prog["attn_io_off"] * 64
    attn_bytes = args.T * args.d_head * 8
    attn_got = unpack_out_tile_major(io_back[attn_off:attn_off + attn_bytes], args.T, args.d_head, args.N)
    attn_err = int(np.count_nonzero(attn_got != prog["attn_exp"]))

    print(f"Verify W4A8 SwiGLU MLP (T={args.T} D={args.D} D_ff={args.D_ff} G={args.G}): "
          f"mismatches={mlp_err}  cos_vs_fp32={prog['mlp_cos']:.5f}")
    print(f"Verify W8A8 Attention  (T={args.T} L={args.L} d_head={args.d_head}): "
          f"mismatches={attn_err}")
    if mlp_err or attn_err:
        sys.exit(1)

    # 3) Single-ap_start sequenced benchmarks (CMD_RUN_SEQ)
    mlp_ops = 6.0 * args.T * args.D * args.D_ff
    attn_ops = 4.0 * args.T * args.L * args.d_head

    # Warmup
    run_seq(0, 12)
    t0 = time.perf_counter()
    for _ in range(args.iters):
        run_seq(0, 12)
    dt_mlp_e2e = (time.perf_counter() - t0) / args.iters

    # On-chip SRAM compute only (9 ops: pc=2..10, 0 m_axi_io traffic, 1 ap_start)
    run_seq(0, 2)
    t0 = time.perf_counter()
    for _ in range(args.iters):
        run_seq(2, 9)
    dt_mlp_comp = (time.perf_counter() - t0) / args.iters

    # Attention on-chip SRAM compute only (3 ops: pc=13..15, 0 m_axi_io traffic, 1 ap_start)
    run_seq(12, 1)
    t0 = time.perf_counter()
    for _ in range(args.iters):
        run_seq(13, 3)
    dt_attn_comp = (time.perf_counter() - t0) / args.iters

    print(f"SEQ 1x ap_start | MLP  end-to-end  (12 ops): {dt_mlp_e2e*1e3:6.3f} ms  ({(mlp_ops/1e9)/dt_mlp_e2e:6.1f} eff GOPS)")
    print(f"SEQ 1x ap_start | MLP  on-chip SRAM (9 ops): {dt_mlp_comp*1e3:6.3f} ms  ({(mlp_ops/1e9)/dt_mlp_comp:6.1f} eff GOPS)")
    print(f"SEQ 1x ap_start | Attn on-chip SRAM (3 ops): {dt_attn_comp*1e3:6.3f} ms  ({(attn_ops/1e9)/dt_attn_comp:6.1f} eff GOPS)")

    if args.compare_per_op:
        prepared = []
        for c in prog["cmds"]:
            cw0, cw1, cw2, cw3, cw4, cw5, io_off, w_off, _, _ = c
            sub_io = pyxrt.bo(bo_io, max(64, len(io_raw) - io_off * 64), io_off * 64)
            sub_w  = pyxrt.bo(bo_w,  max(64, len(w_raw)  - w_off * 64),  w_off * 64)
            prepared.append((sub_io, sub_w, cw0, cw1, cw2, cw3, cw4, cw5))

        def exec_slice(sl):
            for sub_io, sub_w, cw0, cw1, cw2, cw3, cw4, cw5 in sl:
                krnl(sub_io, sub_w, cw0, cw1, cw2, cw3, cw4, cw5).wait()

        t0 = time.perf_counter()
        for _ in range(args.iters):
            exec_slice(prepared[2:11])
        dt_mlp_perop = (time.perf_counter() - t0) / args.iters
        t0 = time.perf_counter()
        for _ in range(args.iters):
            exec_slice(prepared[13:16])
        dt_attn_perop = (time.perf_counter() - t0) / args.iters
        print(f"PER-OP host     | MLP  on-chip SRAM (9 ops): {dt_mlp_perop*1e3:6.3f} ms  (seq speedup = {dt_mlp_perop/dt_mlp_comp:.2f}x)")
        print(f"PER-OP host     | Attn on-chip SRAM (3 ops): {dt_attn_perop*1e3:6.3f} ms  (seq speedup = {dt_attn_perop/dt_attn_comp:.2f}x)")


if __name__ == "__main__":
    main()
