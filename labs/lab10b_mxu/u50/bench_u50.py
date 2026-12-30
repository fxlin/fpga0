#!/usr/bin/env python3
"""Benchmark Lab 10b's double-buffered N x N W4A8/W8A8 MXU systolic GEMM kernel on Alveo U50 via XRT/pyxrt.

Verifies bit-exactness against common/quant.py gemv_w4a8_golden (or int8 W8A8 golden with --w8) and benchmarks:
  1) End-to-end (op_flags = 0x7: LOAD_ACT | COMPUTE | STORE_OUT)
  2) Pure SRAM <-> HBM <-> SRAM compute (0x1 LOAD_ACT once -> 0x2 COMPUTE x iters -> 0x4 verify)

    source /opt/xilinx/xrt/setup.sh
    python3 labs/lab10b_mxu/u50/bench_u50.py \
        --xclbin /data00/scratch/ido/u50_systolic_N32_dsp1_10b/systolic_gemm_kernel.xclbin \
        --N 32 --T 64 --K 2048 --N_out 2048 --G 128 --iters 20
"""
from __future__ import annotations

import argparse
import re
import subprocess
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
    golden_gemm_w8a8,
    pack_act_tile_major_512b,
    pack_weights_w4a8_512b,
    pack_weights_w8a8_512b,
    unpack_out_tile_major,
)

OP_LOAD_ACT  = 0x1
OP_COMPUTE   = 0x2
OP_STORE_OUT = 0x4
OP_MODE_W8   = 0x8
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
    ap.add_argument("--w8", action="store_true", help="run W8A8 dense mode (op_flags[3]=1, Attention Q@K/P@V)")
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--soak-secs", type=float, default=0.0,
                    help="if > 0, run continuous pure-SRAM compute (0x2) for this many seconds with live thermal/power monitoring")
    ap.add_argument("--sample-secs", type=float, default=15.0,
                    help="print thermal/power sample every N seconds during --soak-secs")
    ap.add_argument("--max-temp", type=int, default=88,
                    help="abort soak if FPGA or HBM temp reaches this Celsius threshold (U50 warning=88C)")
    args = ap.parse_args()

    N = args.N
    assert N in SUPPORTED_N, f"N={N} must be in {SUPPORTED_N}"
    assert args.N_out % N == 0 and args.K % N == 0
    if not args.w8:
        assert args.K % args.G == 0 and args.G % N == 0 and N * args.G >= 128

    k_tiles = args.K // N
    m_tiles = args.N_out // N
    g_tiles = 1 if args.w8 else (args.G // N)
    mode_flag = OP_MODE_W8 if args.w8 else 0
    mode_tag = "W8A8" if args.w8 else f"W4A8 G={args.G}"

    rng = np.random.default_rng(10)
    X_f = rng.standard_normal((args.T, args.K)).astype(np.float32)
    X_q = np.stack([quantize_act_int8(X_f[t])[0] for t in range(args.T)], axis=0)
    if args.w8:
        W_i8 = rng.integers(-128, 128, size=(args.N_out, args.K), dtype=np.int8)
        Y_gold = golden_gemm_w8a8(W_i8, X_q)
        w_beats_list = pack_weights_w8a8_512b(W_i8, N)
    else:
        W_f = rng.standard_normal((args.N_out, args.K)).astype(np.float32)
        q, m, _ = quantize_w4_grouped(W_f, args.G)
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
        run = krnl(bo_act, bo_y, bo_w, args.T, k_tiles, m_tiles, g_tiles, w_beats, flags | mode_flag)
        run.wait()

    # 1) End-to-end bit-exact verify (0x7: LOAD_ACT | COMPUTE | STORE_OUT)
    launch(OP_ALL)
    bo_y.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE, y_buf_bytes, 0)
    Y_got = unpack_out_tile_major(bo_y.read(y_buf_bytes, 0), args.T, args.N_out, N)
    mismatches = int(np.count_nonzero(Y_got != Y_gold))
    print(f"Verify end-to-end ({mode_tag}, N={N}, T={args.T}, K={args.K}, N_out={args.N_out}): "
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

    if args.soak_secs > 0:
        mon_cmd = str(Path.home() / "u50mon.sh")
        def sample_sensors() -> tuple[str, int, int]:
            try:
                out = subprocess.check_output([mon_cmd, "--once"], text=True).strip()
                m_f = re.search(r"fpga=(\d+)C", out)
                m_h = re.search(r"hbm=(\d+)C", out)
                return out, (int(m_f.group(1)) if m_f else 0), (int(m_h.group(1)) if m_h else 0)
            except Exception as e:
                return f"sensor_err={e}", 0, 0

        print(f"\n=== Thermal soak ({args.soak_secs:.0f}s, pure SRAM compute 0x2, abort >= {args.max_temp}C) ===",
              flush=True)
        launch(OP_LOAD_ACT)
        s0, fpga0, hbm0 = sample_sensors()
        print(f"t=  0.0s  calls=     0  gops=  0.0  {s0}", flush=True)
        max_fpga, max_hbm = fpga0, hbm0
        t_start = time.perf_counter()
        t_last_print = t_start
        t_last_check = t_start
        calls = 0
        win_calls = 0
        aborted = False

        while True:
            now = time.perf_counter()
            if now - t_start >= args.soak_secs:
                break
            launch(OP_COMPUTE)
            calls += 1
            win_calls += 1
            now = time.perf_counter()
            if now - t_last_check >= 5.0:
                t_last_check = now
                line, tf, th = sample_sensors()
                max_fpga = max(max_fpga, tf)
                max_hbm = max(max_hbm, th)
                if tf >= args.max_temp or th >= args.max_temp:
                    print(f"ABORT at t={now - t_start:5.1f}s (temp limit {args.max_temp}C hit): {line}",
                          flush=True)
                    aborted = True
                    break
                if now - t_last_print >= args.sample_secs:
                    dt_win = now - t_last_print
                    gops_win = (win_calls * ops / 1e9) / dt_win
                    print(f"t={now - t_start:5.1f}s  calls={calls:6d}  gops={gops_win:5.1f}  {line}",
                          flush=True)
                    t_last_print = now
                    win_calls = 0

        t_end = time.perf_counter()
        line_end, tf, th = sample_sensors()
        max_fpga = max(max_fpga, tf)
        max_hbm = max(max_hbm, th)
        elapsed = t_end - t_start
        avg_gops = (calls * ops / 1e9) / elapsed if elapsed > 0 else 0.0
        print(f"t={elapsed:5.1f}s  calls={calls:6d}  avg_gops={avg_gops:5.1f}  {line_end}", flush=True)

        # Post-soak bit-exact check
        bo_y.write(bytes(y_buf_bytes), 0)
        bo_y.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE, y_buf_bytes, 0)
        launch(OP_STORE_OUT)
        bo_y.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE, y_buf_bytes, 0)
        Y_post = unpack_out_tile_major(bo_y.read(y_buf_bytes, 0), args.T, args.N_out, N)
        post_err = int(np.count_nonzero(Y_post != Y_gold))
        print(f"Soak summary: elapsed={elapsed:.1f}s calls={calls} avg={avg_gops:.1f} GOPS "
              f"max_fpga={max_fpga}C max_hbm={max_hbm}C post_soak_mismatches={post_err} "
              f"aborted={aborted}", flush=True)
        if post_err:
            sys.exit(1)


if __name__ == "__main__":
    main()
