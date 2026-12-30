#!/usr/bin/env python3
"""Benchmark Lab 10's parameterized N x N W4A8 systolic GEMM kernel on Alveo U50 via XRT/pyxrt.

Verifies bit-exactness against common/quant.py gemv_w4a8_golden and benchmarks both:
  1) End-to-end (op_flags = 0x7: LOAD_ACT | COMPUTE | STORE_OUT)
  2) Pure SRAM <-> HBM <-> SRAM compute (0x1 LOAD_ACT once -> 0x2 COMPUTE x iters -> 0x4 verify)

    source /opt/xilinx/xrt/setup.sh
    python3 labs/lab10_systolic_gemm/u50/bench_u50.py \
        --xclbin /data00/scratch/ido/u50_systolic_N32_dsp0/systolic_gemm_kernel.xclbin \
        --N 32 --T 32 --K 4096 --N_out 4096 --G 128 --iters 20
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
LAB10 = HERE.parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(LAB10))

from common.quant import quantize_act_int8, quantize_w4_grouped  # noqa: E402
from pack_gemm import (  # noqa: E402
    SUPPORTED_N,
    golden_gemm_w4a8,
    pack_act_tile_major_512b,
    pack_weights_w4a8_512b,
    unpack_out_tile_major,
)

OP_LOAD_ACT  = 0x1
OP_COMPUTE   = 0x2
OP_STORE_OUT = 0x4
OP_ALL       = OP_LOAD_ACT | OP_COMPUTE | OP_STORE_OUT


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--xclbin", default="/data00/scratch/ido/u50_systolic_N32_dsp0/systolic_gemm_kernel.xclbin")
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--N", type=int, default=32, help="build-time systolic array dimension N")
    ap.add_argument("--T", type=int, default=32, help="batch / prefill tokens")
    ap.add_argument("--K", type=int, default=4096, help="input hidden dimension (multiple of G)")
    ap.add_argument("--N_out", type=int, default=4096, help="output features (multiple of N)")
    ap.add_argument("--G", type=int, default=128, help="W4A8 group size (multiple of N)")
    ap.add_argument("--iters", type=int, default=20)
    args = ap.parse_args()

    N = args.N
    assert N in SUPPORTED_N, f"N={N} must be in {SUPPORTED_N}"
    assert args.K % args.G == 0 and args.G % N == 0 and args.N_out % N == 0
    assert N * args.G >= 128

    k_tiles = args.K // N
    m_tiles = args.N_out // N
    g_tiles = args.G // N

    rng = np.random.default_rng(10)
    W_f = rng.standard_normal((args.N_out, args.K)).astype(np.float32)
    X_f = rng.standard_normal((args.T, args.K)).astype(np.float32)
    q, m, _ = quantize_w4_grouped(W_f, args.G)
    X_q = np.stack([quantize_act_int8(X_f[t])[0] for t in range(args.T)], axis=0)
    Y_gold = golden_gemm_w4a8(q, m, X_q, args.G)

    w_beats_list = pack_weights_w4a8_512b(q, m, N, args.G)
    act_beats_list = pack_act_tile_major_512b(X_q, N)
    w_raw = b"".join(w_beats_list)
    act_raw = b"".join(act_beats_list)
    w_beats = len(w_beats_list)

    out_entries = args.T * m_tiles
    out_512_beats = (out_entries + 1) // 2 if N == 4 else out_entries * (N // 8)
    y_buf_bytes = out_512_beats * 64

    dev = pyxrt.device(args.device)
    uuid = dev.load_xclbin(pyxrt.xclbin(args.xclbin))
    krnl = pyxrt.kernel(dev, uuid, "systolic_gemm_kernel", pyxrt.kernel.shared)

    bo_act = pyxrt.bo(dev, len(act_raw), pyxrt.bo.normal, krnl.group_id(0))
    bo_y   = pyxrt.bo(dev, y_buf_bytes,  pyxrt.bo.normal, krnl.group_id(1))
    bo_w   = pyxrt.bo(dev, len(w_raw),   pyxrt.bo.normal, krnl.group_id(2))

    bo_act.write(act_raw, 0)
    bo_act.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE, len(act_raw), 0)
    bo_w.write(w_raw, 0)
    bo_w.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE, len(w_raw), 0)

    def launch(flags: int) -> None:
        run = krnl(bo_act, bo_y, bo_w, args.T, k_tiles, m_tiles, g_tiles, w_beats, flags)
        run.wait()

    # 1) End-to-end bit-exact verify (0x7: LOAD_ACT | COMPUTE | STORE_OUT)
    launch(OP_ALL)
    bo_y.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE, y_buf_bytes, 0)
    Y_got = unpack_out_tile_major(bo_y.read(y_buf_bytes, 0), args.T, args.N_out, N)
    mismatches = int(np.count_nonzero(Y_got != Y_gold))
    print(f"Verify end-to-end (N={N}, T={args.T}, K={args.K}, N_out={args.N_out}, G={args.G}): "
          f"mismatches={mismatches}")
    if mismatches:
        sys.exit(1)

    # 2) Split verify (0x1 LOAD_ACT -> 0x2 pure SRAM COMPUTE -> 0x4 STORE_OUT)
    bo_y.write(bytes(y_buf_bytes), 0)
    bo_y.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE, y_buf_bytes, 0)
    launch(OP_LOAD_ACT)
    launch(OP_COMPUTE)
    launch(OP_STORE_OUT)
    bo_y.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE, y_buf_bytes, 0)
    Y_split = unpack_out_tile_major(bo_y.read(y_buf_bytes, 0), args.T, args.N_out, N)
    mismatches_split = int(np.count_nonzero(Y_split != Y_gold))
    print(f"Verify split SRAM (0x1->0x2->0x4): mismatches={mismatches_split}")
    if mismatches_split:
        sys.exit(1)

    # 3) Timed benchmarks
    ops = 2.0 * args.T * args.K * args.N_out
    w_mb = len(w_raw) / 1e6

    t0 = time.perf_counter()
    for _ in range(args.iters):
        launch(OP_ALL)
    dt_all = (time.perf_counter() - t0) / args.iters

    launch(OP_LOAD_ACT)
    t0 = time.perf_counter()
    for _ in range(args.iters):
        launch(OP_COMPUTE)
    dt_comp = (time.perf_counter() - t0) / args.iters

    print(f"End-to-end  (0x7): {dt_all * 1e3:7.3f} ms  -> {(ops / 1e9) / dt_all:6.1f} GOPS  "
          f"(W read {w_mb:.2f} MB @ {(len(w_raw) / 1e9) / dt_all:.2f} GB/s)")
    print(f"SRAM compute(0x2): {dt_comp * 1e3:7.3f} ms  -> {(ops / 1e9) / dt_comp:6.1f} GOPS  "
          f"(W read {w_mb:.2f} MB @ {(len(w_raw) / 1e9) / dt_comp:.2f} GB/s)")


if __name__ == "__main__":
    main()
