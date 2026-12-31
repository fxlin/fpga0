#!/usr/bin/env python3
"""Benchmark Lab 9's 4-PC 512-bit HBM W4A8 GEMV kernel on a real Alveo U50 via XRT/pyxrt.

Allocates 4 independent HBM2 weight buffers across PC0..PC3, verifies bit-exactness against
common/quant.py gemv_w4a8_golden, and measures sustained HBM2 bandwidth on real LLM shapes.

    source /opt/xilinx/xrt/setup.sh
    python3 labs/lab09_hbm_gemv/u50/bench_u50.py \
        --xclbin /data00/scratch/ido/u50_hbm_gemv/gemv_hbm_kernel.xclbin \
        --N 4096 --K 4096 --G 128 --iters 50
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
LAB9 = HERE.parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(LAB9))

from common.quant import gemv_w4a8_golden, quantize_act_int8, quantize_w4_grouped  # noqa: E402
from pack_weights import C, P, R, pack_act_512b, pack_channel_512b  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--xclbin", default="/data00/scratch/ido/u50_hbm_gemv/gemv_hbm_kernel.xclbin")
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--N", type=int, default=4096)
    ap.add_argument("--K", type=int, default=4096)
    ap.add_argument("--G", type=int, default=128)
    ap.add_argument("--tile", type=int, default=1, help="replicate the packed (N,K) matrix M times across HBM to benchmark large N without slow Python packing")
    ap.add_argument("--iters", type=int, default=20)
    args = ap.parse_args()

    assert args.N % (C * R) == 0, f"N must be a multiple of C*R={C*R}"
    assert args.K % args.G == 0 and args.G % P == 0

    rng = np.random.default_rng(7)
    W_f = rng.standard_normal((args.N, args.K)).astype(np.float32)
    x_f = rng.standard_normal(args.K).astype(np.float32)
    q, m, _ = quantize_w4_grouped(W_f, args.G)
    xq, _ = quantize_act_int8(x_f)
    y_gold = gemv_w4a8_golden(q, m, xq, args.G)

    M = args.tile
    N_total = args.N * M
    rows_base_ch = args.N // C
    rows_per_ch = rows_base_ch * M
    ch_bytes: list[bytes] = []
    w_beats_base = 0
    for c in range(C):
        r0 = c * rows_base_ch
        beats = pack_channel_512b(q[r0:r0 + rows_base_ch], m[r0:r0 + rows_base_ch], args.G)
        w_beats_base = len(beats)
        ch_bytes.append(b"".join(beats) * M)
    w_beats_per_ch = w_beats_base * M
    y_exp = (y_gold if M == 1 else np.concatenate(
        [np.tile(y_gold[c * rows_base_ch:(c + 1) * rows_base_ch], M) for c in range(C)]))

    act_raw = b"".join(pack_act_512b(xq))
    y_bytes = N_total * 8
    total_w_bytes = w_beats_per_ch * C * 64

    dev = pyxrt.device(args.device)
    uuid = dev.load_xclbin(pyxrt.xclbin(args.xclbin))
    krnl = pyxrt.kernel(dev, uuid, "gemv_hbm_kernel", pyxrt.kernel.shared)

    bo_act = pyxrt.bo(dev, len(act_raw), pyxrt.bo.normal, krnl.group_id(0))
    bo_y   = pyxrt.bo(dev, y_bytes,      pyxrt.bo.normal, krnl.group_id(1))
    bo_w   = [pyxrt.bo(dev, len(ch_bytes[c]), pyxrt.bo.normal, krnl.group_id(2 + c)) for c in range(C)]

    bo_act.write(act_raw, 0)
    bo_act.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE, len(act_raw), 0)
    for c in range(C):
        bo_w[c].write(ch_bytes[c], 0)
        bo_w[c].sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE, len(ch_bytes[c]), 0)

    # Warmup + bit-exact verify
    run = krnl(bo_act, bo_y, bo_w[0], bo_w[1], bo_w[2], bo_w[3],
               rows_per_ch, args.K // P, args.G // P, w_beats_per_ch)
    run.wait()
    bo_y.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE, y_bytes, 0)
    y_got = np.frombuffer(bo_y.read(y_bytes, 0), dtype=np.int64).copy()
    mismatches = int(np.count_nonzero(y_got != y_exp))
    print(f"Verify N={N_total} K={args.K} G={args.G}: mismatches={mismatches}")
    if mismatches:
        sys.exit(1)

    # Timed benchmark (weights resident in HBM2 PC0..PC3)
    t0 = time.perf_counter()
    for _ in range(args.iters):
        run = krnl(bo_act, bo_y, bo_w[0], bo_w[1], bo_w[2], bo_w[3],
                   rows_per_ch, args.K // P, args.G // P, w_beats_per_ch)
        run.wait()
    dt_s = (time.perf_counter() - t0) / args.iters
    gbps = (total_w_bytes / 1e9) / dt_s
    print(f"Avg kernel time: {dt_s * 1e6:.1f} us  ({total_w_bytes / 1e6:.2f} MB read -> {gbps:.2f} GB/s across {C} HBM2 PCs)")


if __name__ == "__main__":
    main()
