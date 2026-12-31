#!/usr/bin/env python3
"""Benchmark Lab 10b's N x N double-buffered W4A8/W8A8 systolic GEMM kernel on real AWS EC2 F2 (f2.6xlarge).

Uses OCL BAR0 (F2Bar) for CSR control + exact hardware cycle counters (PERF_TOTAL / PERF_COMPUTE),
and /dev/xdma0_{h2c,c2h}_0 to load activations/outputs in HBM2 PC15 (0x11_E000_0000) and dense
W4A8/W8A8 weights + group scales in HBM2 PC14 (0x11_C000_0000, 512 MiB local PC).

Verifies bit-exactness against common/quant.py gemv_w4a8_golden (W4A8) and int64 X @ W^T (W8A8)
in both end-to-end (op_flags=0x7) and split pure-SRAM (0x1 LOAD_ACT -> 0x2 COMPUTE -> 0x4 STORE_OUT) modes.

    sudo -E env PATH=$PATH python3 labs/lab10_systolic_gemm/f2/bench_f2.py --sweep
"""
from __future__ import annotations

import argparse
import ctypes
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
LAB10 = HERE.parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(LAB10))
sys.path.insert(0, str(ROOT / "labs" / "lab08_aws_f2" / "host"))

from common.quant import quantize_act_int8, quantize_w4_grouped  # noqa: E402
from f2_bar import F2Bar  # noqa: E402
from pack_gemm import (  # noqa: E402
    SUPPORTED_N,
    golden_gemm_w4a8,
    golden_gemm_w8a8,
    pack_act_tile_major_512b,
    pack_weights_w4a8_512b,
    pack_weights_w8a8_512b,
    unpack_out_tile_major,
)

HBM_STAT_REG = 0x0300
REG_BASE     = 0x1000
AP_CTRL      = REG_BASE + 0x000
ACT_LO       = REG_BASE + 0x010
ACT_HI       = REG_BASE + 0x014
Y_LO         = REG_BASE + 0x01C
Y_HI         = REG_BASE + 0x020
W_LO         = REG_BASE + 0x028
W_HI         = REG_BASE + 0x02C
NUM_TOK_R    = REG_BASE + 0x034
K_TILES_R    = REG_BASE + 0x03C
M_TILES_R    = REG_BASE + 0x044
G_TILES_R    = REG_BASE + 0x04C
W_BEATS_R    = REG_BASE + 0x054
OP_FLAGS_R   = REG_BASE + 0x05C
PERF_TOT_R   = REG_BASE + 0x064
PERF_COMP_R  = REG_BASE + 0x068
INFO_R       = REG_BASE + 0x06C
CAP_R        = REG_BASE + 0x070
ID_REG       = REG_BASE + 0x100

MAGIC        = 0x4C4C4D41  # "LLMA"
OP_LOAD_ACT  = 0x1
OP_COMPUTE   = 0x2
OP_STORE_OUT = 0x4
OP_MODE_W8   = 0x8
OP_ALL       = OP_LOAD_ACT | OP_COMPUTE | OP_STORE_OUT

# 16 GiB HBM2 on VU47P: 32 PCs x 512 MiB (0x2000_0000 each) starting at 0x10_0000_0000
HBM_ACT = 0x11_E000_0000  # PC15 (local to AXI_15 / cl_axi_sc_2x2)
HBM_Y   = 0x11_E100_0000  # PC15 + 16 MiB
HBM_W   = 0x11_C000_0000  # PC14 (dedicated Port 1 / AXI_14, 512 MiB)
CLK_HZ  = 250e6           # clk_main_a0 = 250 MHz on AWS F2 xdma_shell


def pwrite_chunked(fd: int, data: bytes, offset: int, chunk: int = 8 * 1024 * 1024) -> None:
    mv = memoryview(data)
    pos = 0
    while pos < len(mv):
        end = min(pos + chunk, len(mv))
        n = os.pwrite(fd, mv[pos:end], offset + pos)
        if n <= 0:
            raise OSError(f"pwrite returned {n} at offset 0x{offset + pos:x}")
        pos += n


def pread_chunked(fd: int, length: int, offset: int, chunk: int = 8 * 1024 * 1024) -> bytearray:
    out = bytearray(length)
    pos = 0
    while pos < length:
        n = min(chunk, length - pos)
        part = os.pread(fd, n, offset + pos)
        out[pos:pos + len(part)] = part
        pos += len(part)
    return out


def bringup_hbm(bar: F2Bar, slot: int) -> tuple[int, int, int, int]:
    if hasattr(bar.lib, "aws_clkgen_deassert_resets"):
        bar.lib.aws_clkgen_deassert_resets.argtypes = [ctypes.c_int]
        bar.lib.aws_clkgen_deassert_resets.restype = ctypes.c_int
        rc = bar.lib.aws_clkgen_deassert_resets(slot)
        if rc != 0:
            print(f"note: aws_clkgen_deassert_resets returned {rc} (continuing)")
    for _ in range(200):
        st = bar.peek(HBM_STAT_REG)
        if (st & 0xE) == 0x6:
            break
        time.sleep(0.01)
    else:
        raise RuntimeError(f"HBM2 not ready: 0x0300 = 0x{bar.peek(HBM_STAT_REG):08x}")

    magic = bar.peek(ID_REG)
    info = bar.peek(INFO_R)
    cap = bar.peek(CAP_R)
    if magic != MAGIC:
        raise RuntimeError(f"ID mismatch: got 0x{magic:08x}, expected 0x{MAGIC:08x}")
    n_hw = (info >> 24) & 0xFF
    w_bits = (info >> 16) & 0xFF
    use_dsp = (info >> 8) & 0x1
    sram_depth = 1 << (info & 0xFF)
    peak_gops = 2.0 * n_hw * n_hw * (CLK_HZ / 1e9)
    print(f"F2 Lab 10b ready: ID=0x{magic:08x} ('LLMA')  INFO=0x{info:08x}  CAP=0x{cap:08x} "
          f"(N={n_hw} W={w_bits}b USE_DSP={use_dsp} SRAM_DEPTH={sram_depth} "
          f"DBUF={cap & 1} W8={(cap >> 1) & 1}, peak={peak_gops:.1f} GOPS @ {CLK_HZ/1e6:.0f} MHz)",
          flush=True)
    return n_hw, use_dsp, sram_depth, cap


def launch(bar: F2Bar, flags: int) -> tuple[int, int]:
    bar.poke(OP_FLAGS_R, flags)
    bar.poke(AP_CTRL, 1)
    while not (bar.peek(AP_CTRL) & 2):
        pass
    return bar.peek(PERF_TOT_R), bar.peek(PERF_COMP_R)


def run_case(
    bar: F2Bar, h2c: int, c2h: int,
    N: int, sram_depth: int,
    T: int, K: int, N_out: int, G: int, iters: int,
    w8: bool = False,
) -> None:
    assert N in SUPPORTED_N
    assert K % N == 0 and N_out % N == 0
    if not w8:
        assert K % G == 0 and G % N == 0 and N * G >= 128
    k_tiles = K // N
    m_tiles = N_out // N
    g_tiles = 1 if w8 else (G // N)
    mode_flag = OP_MODE_W8 if w8 else 0
    mode_str = "W8A8" if w8 else "W4A8"
    assert T * k_tiles <= sram_depth and T * m_tiles <= sram_depth, (
        f"shape ({T},{K},{N_out}) exceeds SRAM_DEPTH={sram_depth} at N={N}"
    )

    rng = np.random.default_rng(10)
    X_f = rng.standard_normal((T, K)).astype(np.float32)
    X_q = np.stack([quantize_act_int8(X_f[t])[0] for t in range(T)], axis=0)
    if w8:
        W_i8 = rng.integers(-128, 128, size=(N_out, K), dtype=np.int8)
        Y_gold = golden_gemm_w8a8(W_i8, X_q)
        w_beats_list = pack_weights_w8a8_512b(W_i8, N)
    else:
        W_f = rng.standard_normal((N_out, K)).astype(np.float32)
        q, m, _ = quantize_w4_grouped(W_f, G)
        Y_gold = golden_gemm_w4a8(q, m, X_q, G)
        w_beats_list = pack_weights_w4a8_512b(q, m, N, G)

    act_beats_list = pack_act_tile_major_512b(X_q, N)
    w_raw = b"".join(w_beats_list)
    act_raw = b"".join(act_beats_list)
    w_beats = len(w_beats_list)

    out_entries = T * m_tiles
    out_512_beats = (out_entries + 1) // 2 if N == 4 else out_entries * (N // 8)
    y_buf_bytes = out_512_beats * 64

    pwrite_chunked(h2c, act_raw, HBM_ACT)
    pwrite_chunked(h2c, w_raw, HBM_W)

    # Program fixed addresses & shape CSRs
    bar.poke(ACT_LO, HBM_ACT & 0xFFFFFFFF)
    bar.poke(ACT_HI, HBM_ACT >> 32)
    bar.poke(Y_LO, HBM_Y & 0xFFFFFFFF)
    bar.poke(Y_HI, HBM_Y >> 32)
    bar.poke(W_LO, HBM_W & 0xFFFFFFFF)
    bar.poke(W_HI, HBM_W >> 32)
    bar.poke(NUM_TOK_R, T)
    bar.poke(K_TILES_R, k_tiles)
    bar.poke(M_TILES_R, m_tiles)
    bar.poke(G_TILES_R, g_tiles)
    bar.poke(W_BEATS_R, w_beats)

    # 1) End-to-end bit-exact verify (0x7)
    launch(bar, OP_ALL | mode_flag)
    y_raw = pread_chunked(c2h, y_buf_bytes, HBM_Y)
    Y_got = unpack_out_tile_major(bytes(y_raw), T, N_out, N)
    err_all = int(np.count_nonzero(Y_got != Y_gold))

    # 2) Split pure-SRAM bit-exact verify (0x1 -> 0x2 -> 0x4)
    pwrite_chunked(h2c, bytes(y_buf_bytes), HBM_Y)
    launch(bar, OP_LOAD_ACT | mode_flag)
    launch(bar, OP_COMPUTE | mode_flag)
    launch(bar, OP_STORE_OUT | mode_flag)
    y_raw_sp = pread_chunked(c2h, y_buf_bytes, HBM_Y)
    Y_split = unpack_out_tile_major(bytes(y_raw_sp), T, N_out, N)
    err_split = int(np.count_nonzero(Y_split != Y_gold))

    # 3) Timed benchmarks: both hardware PERF cycle counters and host wall time
    ops = 2.0 * T * K * N_out
    w_bytes = len(w_raw)

    tot_cyc_0x7 = 0
    t0 = time.perf_counter()
    for _ in range(iters):
        c_tot, _ = launch(bar, OP_ALL | mode_flag)
        tot_cyc_0x7 += c_tot
    wall_0x7 = (time.perf_counter() - t0) / iters
    hw_0x7 = (tot_cyc_0x7 / iters) / CLK_HZ

    launch(bar, OP_LOAD_ACT | mode_flag)
    tot_cyc_0x2 = 0
    t0 = time.perf_counter()
    for _ in range(iters):
        _, c_comp = launch(bar, OP_COMPUTE | mode_flag)
        tot_cyc_0x2 += c_comp
    wall_0x2 = (time.perf_counter() - t0) / iters
    avg_cyc_0x2 = tot_cyc_0x2 / iters
    hw_0x2 = avg_cyc_0x2 / CLK_HZ

    gops_hw_0x7   = (ops / 1e9) / hw_0x7
    gops_wall_0x7 = (ops / 1e9) / wall_0x7
    gops_hw_0x2   = (ops / 1e9) / hw_0x2
    gops_wall_0x2 = (ops / 1e9) / wall_0x2
    w_gbps_0x2    = (w_bytes / 1e9) / hw_0x2
    peak_gops     = 2.0 * N * N * (CLK_HZ / 1e9)

    print(
        f"{mode_str:4s} {T:4d}x{K:4d}x{N_out:<4d}  {w_bytes/1e6:6.2f}  "
        f"{hw_0x7*1e3:7.3f}/{wall_0x7*1e3:7.3f}  {gops_hw_0x7:6.1f}/{gops_wall_0x7:6.1f}  "
        f"{hw_0x2*1e3:7.3f}/{wall_0x2*1e3:7.3f}  {gops_hw_0x2:6.1f}/{gops_wall_0x2:6.1f}  "
        f"{gops_hw_0x2/peak_gops*100:5.1f}%  {w_gbps_0x2:5.2f}  {err_all}/{err_split}",
        flush=True,
    )
    if err_all or err_split:
        sys.exit(1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--slot", type=int, default=0)
    ap.add_argument("--sweep", action="store_true", help="run full W4A8 + W8A8 shape sweep")
    ap.add_argument("--T", type=int, default=128)
    ap.add_argument("--K", type=int, default=2048)
    ap.add_argument("--N_out", type=int, default=2048)
    ap.add_argument("--G", type=int, default=128)
    ap.add_argument("--w8", action="store_true", help="run W8A8 dense mode (op_flags[3]=1)")
    ap.add_argument("--iters", type=int, default=20)
    args = ap.parse_args()

    h2c = os.open("/dev/xdma0_h2c_0", os.O_WRONLY)
    c2h = os.open("/dev/xdma0_c2h_0", os.O_RDONLY)
    bar = F2Bar(slot=args.slot)
    try:
        n_hw, _use_dsp, sram_depth, cap = bringup_hbm(bar, args.slot)
        print(
            f"{'Mode':4s} {'Shape (TxKxN)':<14}  {'W MB':>6}  "
            f"{'0x7 HW/Wall ms':>15}  {'0x7 HW/W GOPS':>13}  "
            f"{'0x2 HW/Wall ms':>15}  {'0x2 HW/W GOPS':>13}  "
            f"{'%Peak':>6}  {'W GBs':>5}  {'Err'}"
        )
        if args.sweep:
            suite = [
                # Exact Alveo U50 N=32 comparison shapes (W4A8):
                (16,  8192, 8192, 10, False),
                (32,  4096, 4096, 20, False),
                (64,  2048, 2048, 20, False),
                (128, 1024, 1024, 30, False),
                # Full N=64 SRAM_DEPTH=4096 capacity shapes (W4A8):
                (32,  8192, 8192, 10, False),
                (64,  4096, 4096, 20, False),
                (128, 2048, 2048, 20, False),
                (256, 1024, 1024, 30, False),
                (512,  512,  512, 50, False),
            ]
            if (cap >> 1) & 1:
                suite.extend([
                    # W8A8 dense shapes (Attention Q@K^T / P@V):
                    (64,  1024, 1024, 30, True),
                    (128, 1024, 1024, 30, True),
                    (128, 2048, 2048, 20, True),
                    (256, 1024, 1024, 30, True),
                ])
            for T, K, N_out, it, w8 in suite:
                run_case(bar, h2c, c2h, n_hw, sram_depth, T, K, N_out, args.G, it, w8=w8)
        else:
            run_case(bar, h2c, c2h, n_hw, sram_depth, args.T, args.K, args.N_out, args.G, args.iters, w8=args.w8)
    finally:
        bar.close()
        os.close(h2c)
        os.close(c2h)


if __name__ == "__main__":
    main()
