#!/usr/bin/env python3
"""Benchmark Lab 20b's High-Fmax 2x-Packed Multi-CU (+ optional Hybrid LUT) MXU on Alveo U50.

Shards N_out across all DSP CUs (PACK_W2=1 -> 2N output lanes/CU) and optional LUT CUs
(PACK_W2=0 -> N output lanes/CU) proportionally to their compute rate so all CUs finish in
lockstep, dispatches all CUs concurrently via pyxrt, verifies 0 mismatches against
common/quant.py gemv_w4a8_golden (or W8A8 golden with --w8), and reports aggregate TOPS & GB/s.

    source /opt/xilinx/xrt/setup.sh
    python3 labs/lab20b_mxu_scale/u50/bench_u50.py \
        --xclbin /data00/scratch/ido/u50_lab20b_N32_p1_cu1_f450/systolic_gemm_kernel.xclbin \
        --T 64 --K 2048 --N_out 4096 --num-cu 1 --iters 20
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
LAB = HERE.parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(LAB))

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
    ap.add_argument("--xclbin", required=True)
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--N", type=int, default=32)
    ap.add_argument("--pack-w2", type=int, default=1, help="1 if DSP CUs have PACK_W2=1 (2*N lanes)")
    ap.add_argument("--num-cu", type=int, default=1, help="number of systolic_gemm_kernel DSP CUs")
    ap.add_argument("--num-lut-cu", type=int, default=0, help="number of hybrid systolic_gemm_lut CUs")
    ap.add_argument("--T", type=int, default=64)
    ap.add_argument("--K", type=int, default=2048)
    ap.add_argument("--N_out", type=int, default=4096)
    ap.add_argument("--G", type=int, default=128)
    ap.add_argument("--w8", action="store_true", help="W8A8 mode (DSP CUs only, N lanes/CU)")
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--reuse-runs", action="store_true",
                    help="Bind one XRT run per CU and flag combination once, then reuse it")
    ap.add_argument("--soak-secs", type=float, default=0.0)
    ap.add_argument("--sample-secs", type=float, default=15.0)
    ap.add_argument("--max-temp", type=int, default=88)
    args = ap.parse_args()

    N = args.N
    assert N in SUPPORTED_N
    assert args.K % N == 0
    if args.w8:
        assert args.num_lut_cu == 0, "W8A8 mode uses DSP CUs only (--num-lut-cu 0)"
    else:
        assert args.K % args.G == 0 and args.G % N == 0

    dsp_tile_m = N if args.w8 else (2 * N if args.pack_w2 else N)
    lut_tile_m = N
    # Total logical output lanes per cycle across all active CUs
    unit_m = args.num_cu * dsp_tile_m + args.num_lut_cu * lut_tile_m
    assert args.N_out % unit_m == 0, (
        f"N_out={args.N_out} must be divisible by aggregate tile width {unit_m} "
        f"({args.num_cu}*{dsp_tile_m} + {args.num_lut_cu}*{lut_tile_m})"
    )
    m_tiles_per_cu = args.N_out // unit_m
    k_tiles = args.K // N
    g_tiles = 1 if args.w8 else (args.G // N)
    mode_flag = OP_MODE_W8 if args.w8 else 0
    mode_tag = "W8A8" if args.w8 else f"W4A8(P2={args.pack_w2}) G={args.G}"

    rng = np.random.default_rng(2026)
    X_f = rng.standard_normal((args.T, args.K)).astype(np.float32)
    X_q = np.stack([quantize_act_int8(X_f[t])[0] for t in range(args.T)], axis=0)
    if args.w8:
        W_i8 = rng.integers(-128, 128, size=(args.N_out, args.K), dtype=np.int8)
        Y_gold = golden_gemm_w8a8(W_i8, X_q)
        q = m_scale = None
    else:
        W_f = rng.standard_normal((args.N_out, args.K)).astype(np.float32)
        q, m_scale, _ = quantize_w4_grouped(W_f, args.G)
        Y_gold = golden_gemm_w4a8(q, m_scale, X_q, args.G)
        W_i8 = None

    act_raw = b"".join(pack_act_tile_major_512b(X_q, N))

    dev = pyxrt.device(args.device)
    uuid = dev.load_xclbin(pyxrt.xclbin(args.xclbin))

    # Build CU handles and shard N_out slices
    cu_specs: list[dict] = []
    out_cursor = 0

    for i in range(1, args.num_cu + 1):
        name = f"systolic_gemm_kernel:{{systolic_gemm_kernel_{i}}}"
        krnl = pyxrt.kernel(dev, uuid, name, pyxrt.kernel.shared)
        n_slice = m_tiles_per_cu * dsp_tile_m
        cu_specs.append({
            "name": f"dsp_{i}",
            "krnl": krnl,
            "pack_w2": 0 if args.w8 else args.pack_w2,
            "tile_m": dsp_tile_m,
            "out0": out_cursor,
            "out1": out_cursor + n_slice,
        })
        out_cursor += n_slice

    for j in range(1, args.num_lut_cu + 1):
        name = f"systolic_gemm_lut:{{systolic_gemm_lut_{j}}}"
        krnl = pyxrt.kernel(dev, uuid, name, pyxrt.kernel.shared)
        n_slice = m_tiles_per_cu * lut_tile_m
        cu_specs.append({
            "name": f"lut_{j}",
            "krnl": krnl,
            "pack_w2": 0,
            "tile_m": lut_tile_m,
            "out0": out_cursor,
            "out1": out_cursor + n_slice,
        })
        out_cursor += n_slice

    assert out_cursor == args.N_out

    total_w_bytes = 0
    for cu in cu_specs:
        o0, o1 = cu["out0"], cu["out1"]
        tile_m = cu["tile_m"]
        if args.w8:
            w_beats_list = pack_weights_w8a8_512b(W_i8[o0:o1], N)
        else:
            w_beats_list = pack_weights_w4a8_512b(
                q[o0:o1], m_scale[o0:o1], N, args.G, pack_w2=cu["pack_w2"]
            )
        w_raw = b"".join(w_beats_list)
        total_w_bytes += len(w_raw)

        out_entries = args.T * m_tiles_per_cu
        out_512_beats = (out_entries + 1) // 2 if tile_m == 4 else out_entries * (tile_m // 8)
        y_buf_bytes = out_512_beats * 64

        krnl = cu["krnl"]
        bo_act = pyxrt.bo(dev, len(act_raw), pyxrt.bo.normal, krnl.group_id(0))
        bo_y   = pyxrt.bo(dev, y_buf_bytes,  pyxrt.bo.normal, krnl.group_id(1))
        bo_w   = pyxrt.bo(dev, len(w_raw),   pyxrt.bo.normal, krnl.group_id(2))

        bo_act.write(act_raw, 0)
        bo_act.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE, len(act_raw), 0)
        bo_w.write(w_raw, 0)
        bo_w.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE, len(w_raw), 0)

        cu["bo_act"] = bo_act
        cu["bo_y"] = bo_y
        cu["bo_w"] = bo_w
        cu["w_beats"] = len(w_beats_list)
        cu["y_bytes"] = y_buf_bytes

    def run_args(cu: dict, flags: int) -> tuple:
        return (cu["bo_act"], cu["bo_y"], cu["bo_w"],
                args.T, k_tiles, m_tiles_per_cu, g_tiles, cu["w_beats"], flags | mode_flag)

    # This benchmark keeps all buffers and dimensions fixed for the whole sweep.
    # Bind outside timed loops. Each launch waits for every CU before reusing a run.
    prepared = {}
    if args.reuse_runs:
        for flags in (OP_ALL, OP_LOAD_ACT, OP_COMPUTE, OP_STORE_OUT):
            prepared[flags] = []
            for cu in cu_specs:
                run = pyxrt.run(cu["krnl"])
                for idx, arg in enumerate(run_args(cu, flags)):
                    run.set_arg(idx, arg)
                prepared[flags].append(run)
        print("Using pre-bound XRT runs")

    def launch_all(flags: int) -> None:
        if args.reuse_runs:
            runs = prepared[flags]
            for run in runs:
                run.start()
        else:
            runs = [cu["krnl"](*run_args(cu, flags)) for cu in cu_specs]
        for run in runs:
            run.wait()

    def collect_y() -> np.ndarray:
        Y_got = np.empty((args.T, args.N_out), dtype=np.int64)
        for cu in cu_specs:
            cu["bo_y"].sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE, cu["y_bytes"], 0)
            sub = unpack_out_tile_major(
                cu["bo_y"].read(cu["y_bytes"], 0),
                args.T, cu["out1"] - cu["out0"], cu["tile_m"],
            )
            Y_got[:, cu["out0"]:cu["out1"]] = sub
        return Y_got

    def clear_outputs() -> None:
        for cu in cu_specs:
            cu["bo_y"].write(bytes(cu["y_bytes"]), 0)
            cu["bo_y"].sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE, cu["y_bytes"], 0)

    # 1) End-to-end verify (0x7)
    launch_all(OP_ALL)
    Y_got = collect_y()
    mismatches = int(np.count_nonzero(Y_got != Y_gold))
    print(f"Verify end-to-end ({mode_tag}, CUs={args.num_cu}d+{args.num_lut_cu}l, N={N}, "
          f"T={args.T}, K={args.K}, N_out={args.N_out}): mismatches={mismatches}")
    if mismatches:
        sys.exit(1)

    # 2) Split verify (0x1 -> 0x2 -> 0x4)
    clear_outputs()
    launch_all(OP_LOAD_ACT)
    launch_all(OP_COMPUTE)
    launch_all(OP_STORE_OUT)
    Y_split = collect_y()
    mismatches_split = int(np.count_nonzero(Y_split != Y_gold))
    print(f"Verify split SRAM (0x1->0x2->0x4): mismatches={mismatches_split}")
    if mismatches_split:
        sys.exit(1)

    # 3) Timed benchmarks
    ops = 2.0 * args.T * args.K * args.N_out
    w_mb = total_w_bytes / 1e6

    t0 = time.perf_counter()
    for _ in range(args.iters):
        launch_all(OP_ALL)
    dt_all = (time.perf_counter() - t0) / args.iters

    launch_all(OP_LOAD_ACT)
    t0 = time.perf_counter()
    for _ in range(args.iters):
        launch_all(OP_COMPUTE)
    dt_comp = (time.perf_counter() - t0) / args.iters

    gops_all = (ops / 1e9) / dt_all
    gops_comp = (ops / 1e9) / dt_comp
    print(f"End-to-end  (0x7): {dt_all * 1e3:7.3f} ms  -> {gops_all:7.1f} GOPS ({gops_all/1e3:.3f} TOPS)  "
          f"(W read {w_mb:.2f} MB @ {(total_w_bytes / 1e9) / dt_all:.2f} GB/s)")
    print(f"SRAM compute(0x2): {dt_comp * 1e3:7.3f} ms  -> {gops_comp:7.1f} GOPS ({gops_comp/1e3:.3f} TOPS)  "
          f"(W read {w_mb:.2f} MB @ {(total_w_bytes / 1e9) / dt_comp:.2f} GB/s)")

    if args.reuse_runs:
        clear_outputs()
        launch_all(OP_STORE_OUT)
        post_err = int(np.count_nonzero(collect_y() != Y_gold))
        print(f"Verify after run reuse: mismatches={post_err}")
        if post_err:
            sys.exit(1)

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

        print(f"\n=== Thermal soak ({args.soak_secs:.0f}s, pure SRAM 0x2, abort >= {args.max_temp}C) ===",
              flush=True)
        launch_all(OP_LOAD_ACT)
        s0, fpga0, hbm0 = sample_sensors()
        print(f"t=  0.0s  calls=     0  tops= 0.000  {s0}", flush=True)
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
            launch_all(OP_COMPUTE)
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
                    tops_win = (win_calls * ops / 1e12) / dt_win
                    print(f"t={now - t_start:5.1f}s  calls={calls:6d}  tops={tops_win:6.3f}  {line}",
                          flush=True)
                    t_last_print = now
                    win_calls = 0

        t_end = time.perf_counter()
        line_end, tf, th = sample_sensors()
        max_fpga = max(max_fpga, tf)
        max_hbm = max(max_hbm, th)
        elapsed = t_end - t_start
        avg_tops = (calls * ops / 1e12) / elapsed if elapsed > 0 else 0.0
        print(f"t={elapsed:5.1f}s  calls={calls:6d}  avg_tops={avg_tops:6.3f}  {line_end}", flush=True)

        clear_outputs()
        launch_all(OP_STORE_OUT)
        Y_post = collect_y()
        post_err = int(np.count_nonzero(Y_post != Y_gold))
        print(f"Soak summary: elapsed={elapsed:.1f}s calls={calls} avg={avg_tops:.3f} TOPS "
              f"max_fpga={max_fpga}C max_hbm={max_hbm}C post_soak_mismatches={post_err} "
              f"aborted={aborted}", flush=True)
        if post_err:
            sys.exit(1)


if __name__ == "__main__":
    main()
