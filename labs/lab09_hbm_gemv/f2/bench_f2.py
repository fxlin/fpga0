#!/usr/bin/env python3
"""Benchmark Lab 9's 4-PC 512-bit dense-packed HBM2 GEMV kernel on real AWS EC2 F2 (f2.6xlarge).

Uses OCL BAR0 (F2Bar) for control + hardware PERF cycle counter, and /dev/xdma0_{h2c,c2h}_0 to
load weights into 4 independent HBM2 pseudo-channels (PC14..PC11, 512 MiB/PC = 2 GiB total) and
activations/outputs in PC15 (0x11_E000_0000).

    sudo -E env PATH=$PATH python3 labs/lab09_hbm_gemv/f2/bench_f2.py --sweep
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
LAB9 = HERE.parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(LAB9))
sys.path.insert(0, str(ROOT / "labs" / "lab08_aws_f2" / "host"))

from common.quant import gemv_w4a8_golden, quantize_act_int8, quantize_w4_grouped  # noqa: E402
from f2_bar import F2Bar  # noqa: E402
from pack_weights import C, P, R, pack_act_512b, pack_channel_512b  # noqa: E402

HBM_STAT_REG = 0x0300
REG_BASE     = 0x1000
AP_CTRL      = REG_BASE + 0x000
ACT_LO       = REG_BASE + 0x010
ACT_HI       = REG_BASE + 0x014
Y_LO         = REG_BASE + 0x01C
Y_HI         = REG_BASE + 0x020
W_BASE       = [REG_BASE + 0x028 + 12 * c for c in range(4)]
ROWS_CH_R    = REG_BASE + 0x058
KB_R         = REG_BASE + 0x060
GB_R         = REG_BASE + 0x068
WBEATS_R     = REG_BASE + 0x070
PERF_R       = REG_BASE + 0x078
INFO_R       = REG_BASE + 0x080
ID_REG       = REG_BASE + 0x100

MAGIC = 0x4C4C4D39  # "LLM9"

# 16 GiB HBM2 on VU47P: 32 PCs x 512 MiB (0x2000_0000 each) starting at 0x10_0000_0000
HBM_ACT = 0x11_E000_0000  # PC15 (local to AXI_15 / cl_axi_sc_2x2)
HBM_Y   = 0x11_E010_0000  # PC15 + 1 MiB
HBM_W   = [
    0x11_C000_0000,       # w0 -> PC14 (AXI_14, 512 MiB)
    0x11_A000_0000,       # w1 -> PC13 (AXI_13, 512 MiB)
    0x11_8000_0000,       # w2 -> PC12 (AXI_12, 512 MiB)
    0x11_6000_0000,       # w3 -> PC11 (AXI_11, 512 MiB)
]
CLK_HZ = 250e6            # clk_main_a0 = 250 MHz on AWS F2 xdma_shell


def pwrite_chunked(fd: int, data: bytes, offset: int, chunk: int = 8 * 1024 * 1024) -> None:
    """Write large buffers via XDMA in <=8 MiB chunks to avoid XDMA single-transfer limits."""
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


def bringup_hbm(bar: F2Bar, slot: int) -> None:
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
    if magic != MAGIC:
        raise RuntimeError(f"ID mismatch: got 0x{magic:08x}, expected 0x{MAGIC:08x}")
    print(f"F2 Lab 9 ready: ID=0x{magic:08x} ('LLM9')  INFO=0x{info:08x} "
          f"(C={(info>>24)&0xFF} R={(info>>16)&0xFF} P={(info>>8)&0xFF} MAX_K={(info&0xFF)*256})")


def run_case(bar: F2Bar, h2c: int, c2h: int, N_base: int, K: int, G: int, M: int, iters: int) -> None:
    rng = np.random.default_rng(42)
    W_f = rng.standard_normal((N_base, K)).astype(np.float32)
    x_f = rng.standard_normal(K).astype(np.float32)
    q, m, _ = quantize_w4_grouped(W_f, G)
    xq, _ = quantize_act_int8(x_f)
    y_base = gemv_w4a8_golden(q, m, xq, G)

    N = N_base * M
    rows_base_ch = N_base // C
    rows_per_ch = rows_base_ch * M
    ch_bytes = []
    w_beats_base = 0
    for c in range(C):
        r0 = c * rows_base_ch
        beats = pack_channel_512b(q[r0:r0 + rows_base_ch], m[r0:r0 + rows_base_ch], G)
        w_beats_base = len(beats)
        ch_bytes.append(b"".join(beats) * M)
    w_beats_per_ch = w_beats_base * M
    total_w_bytes = w_beats_per_ch * C * 64
    act_raw = b"".join(pack_act_512b(xq))
    y_bytes = N * 8
    y_exp = (y_base if M == 1 else np.concatenate(
        [np.tile(y_base[c * rows_base_ch:(c + 1) * rows_base_ch], M) for c in range(C)]))

    # Upload act & weights via XDMA H2C into their local HBM2 PCs
    pwrite_chunked(h2c, act_raw, HBM_ACT)
    for c in range(C):
        pwrite_chunked(h2c, ch_bytes[c], HBM_W[c])

    # Program fixed addresses & shape CSRs once
    bar.poke(ACT_LO, HBM_ACT & 0xFFFFFFFF)
    bar.poke(ACT_HI, HBM_ACT >> 32)
    bar.poke(Y_LO, HBM_Y & 0xFFFFFFFF)
    bar.poke(Y_HI, HBM_Y >> 32)
    for c in range(C):
        bar.poke(W_BASE[c],     HBM_W[c] & 0xFFFFFFFF)
        bar.poke(W_BASE[c] + 4, HBM_W[c] >> 32)
    bar.poke(ROWS_CH_R, rows_per_ch)
    bar.poke(KB_R, K // P)
    bar.poke(GB_R, G // P)
    bar.poke(WBEATS_R, w_beats_per_ch)

    # Warmup + full bit-exact verification
    bar.poke(AP_CTRL, 1)
    while not (bar.peek(AP_CTRL) & 2):
        pass
    y_raw = pread_chunked(c2h, (y_bytes + 63) & ~63, HBM_Y)
    y_got = np.frombuffer(y_raw[:y_bytes], dtype=np.int64).copy()
    mm = int(np.count_nonzero(y_got != y_exp))

    # Timed benchmark: measure BOTH host wall time and exact hardware PERF cycle counter
    total_cycles = 0
    t0 = time.perf_counter()
    for _ in range(iters):
        bar.poke(AP_CTRL, 1)
        while not (bar.peek(AP_CTRL) & 2):
            pass
        total_cycles += bar.peek(PERF_R)
    wall_s = (time.perf_counter() - t0) / iters
    avg_cyc = total_cycles / iters
    hw_s = avg_cyc / CLK_HZ
    hw_gbps = (total_w_bytes / 1e9) / hw_s
    wall_gbps = (total_w_bytes / 1e9) / wall_s
    print(f"{N:8d} {K:5d} {total_w_bytes/1e6:8.2f} {avg_cyc:10.0f} {hw_s*1e3:8.3f} {hw_gbps:8.2f} "
          f"{hw_gbps/57.6*100:6.1f}% {wall_s*1e3:8.3f} {wall_gbps:8.2f} {mm:5d}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--slot", type=int, default=0)
    ap.add_argument("--sweep", action="store_true", help="run the full U50-matching large-N sweep")
    ap.add_argument("--N", type=int, default=4096)
    ap.add_argument("--K", type=int, default=4096)
    ap.add_argument("--G", type=int, default=128)
    ap.add_argument("--tile", type=int, default=1)
    ap.add_argument("--iters", type=int, default=20)
    args = ap.parse_args()

    h2c = os.open("/dev/xdma0_h2c_0", os.O_WRONLY)
    c2h = os.open("/dev/xdma0_c2h_0", os.O_RDONLY)
    bar = F2Bar(slot=args.slot)
    try:
        bringup_hbm(bar, args.slot)
        print(f"{'N':>8} {'K':>5} {'Read MB':>8} {'HW cyc':>10} {'HW ms':>8} {'HW GB/s':>8} "
              f"{'%4PC':>7} {'Wall ms':>8} {'WallGBs':>8} {'Errs':>5}")
        if args.sweep:
            # Matches U50 suite + extends to 458,752 x 8,192 (1.94 GB across F2's 4x512 MiB PCs)
            suite = [
                (256,  4096, 1,   50),
                (4096, 4096, 1,   50),
                (1024, 4096, 8,   30),  # 8192 x 4096
                (1024, 8192, 4,   30),  # 4096 x 8192
                (1024, 8192, 16,  20),  # 16384 x 8192
                (1024, 8192, 32,  20),  # 32768 x 8192
                (1024, 8192, 64,  15),  # 65536 x 8192
                (1024, 8192, 128, 10),  # 131072 x 8192
                (1024, 8192, 224, 10),  # 229376 x 8192 (969 MB, U50 max)
                (1024, 8192, 448,  5),  # 458752 x 8192 (1.94 GB, F2 512 MiB/PC!)
            ]
            for nb, k, m, it in suite:
                run_case(bar, h2c, c2h, nb, k, args.G, m, it)
        else:
            run_case(bar, h2c, c2h, args.N, args.K, args.G, args.tile, args.iters)
    finally:
        bar.close()
        os.close(h2c)
        os.close(c2h)


if __name__ == "__main__":
    main()
