"""Lab 9 Exercise 1: measure PCIe BAR0 AXI-Lite peek/poke latency on AWS EC2 F2.

    sudo -E env PATH=$PATH python3 extras/f2_axil_bram/host/bench_pcie.py
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from accel_driver import ID, MAGIC, W_D0  # noqa: E402
from f2_bar import F2Bar  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--slot", type=int, default=0)
    ap.add_argument("-n", type=int, default=100_000)
    args = ap.parse_args()

    bar = F2Bar(slot=args.slot)
    try:
        ident = bar.peek(ID)
        if ident != MAGIC:
            raise RuntimeError(f"unexpected ID register {ident:#010x} (expected {MAGIC:#010x})")

        # Warmup
        for _ in range(1000):
            bar.peek(ID)
            bar.poke(W_D0, 0)

        t0 = time.perf_counter()
        acc = 0
        for _ in range(args.n):
            acc ^= bar.peek(ID)
        t_peek = time.perf_counter() - t0

        t0 = time.perf_counter()
        for _ in range(args.n):
            bar.poke(W_D0, 0)
        t_poke = time.perf_counter() - t0
    finally:
        bar.close()

    us_peek = t_peek / args.n * 1e6
    us_poke = t_poke / args.n * 1e6
    # Lab 9 per-token counts from cocotb / simulation (4,991 txns/token after weight load):
    #   Let's check exact split roughly: ~2,700 reads vs ~2,291 writes
    #   (exact per-token breakdown for TinyLLM: 9 calls/token, 128-bit act writes, status polls, 2 reads/row)
    #   Use both upper/lower bounds and the 4,991 average so the comparison is transparent.
    pred_all_peek_ms = 4991 * us_peek / 1e3
    pred_all_poke_ms = 4991 * us_poke / 1e3
    pred_mid_ms = (2500 * us_peek + 2491 * us_poke) / 1e3
    print(f"N = {args.n:,}  (check xor={acc:#x})")
    print(f"peek(ID)   : {us_peek:.3f} us/call  ({args.n / t_peek / 1e3:.1f} kops/s)")
    print(f"poke(W_D0) : {us_poke:.3f} us/call  ({args.n / t_poke / 1e3:.1f} kops/s)")
    print(f"ratio peek/poke: {us_peek / us_poke:.2f}x")
    print(f"predicted Lab 9 wall/token (4,991 txns/token): "
          f"~{pred_mid_ms:.2f} ms (bounds: {pred_all_poke_ms:.2f}..{pred_all_peek_ms:.2f} ms)")


if __name__ == "__main__":
    main()
