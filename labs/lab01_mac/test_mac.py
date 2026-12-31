"""Lab 1 testbench: compute int8 dot products on the MAC and compare with numpy."""
import random

import cocotb
import numpy as np
from cocotb.clock import Clock
from cocotb.triggers import ClockCycles, ReadOnly, RisingEdge


async def reset(dut):
    Clock(dut.clk, 10, unit="ns").start()
    dut.rst.value = 1
    dut.in_valid.value = 0
    dut.clear.value = 0
    dut.a.value = 0
    dut.b.value = 0
    await ClockCycles(dut.clk, 3)
    dut.rst.value = 0


async def dot(dut, a: np.ndarray, b: np.ndarray, gap_prob: float = 0.0) -> int:
    """Stream two int8 vectors through the MAC, one element per cycle (with optional idle cycles)."""
    i = 0
    while i < len(a):
        await RisingEdge(dut.clk)
        if random.random() < gap_prob:          # idle cycle: in_valid low, acc must hold
            dut.in_valid.value = 0
            continue
        dut.in_valid.value = 1
        dut.clear.value = int(i == 0)
        dut.a.value = int(a[i])                 # negative Python ints are written as two's complement
        dut.b.value = int(b[i])
        i += 1
    await RisingEdge(dut.clk)                   # the last product is registered on this edge
    dut.in_valid.value = 0
    await ReadOnly()
    return dut.acc.value.to_signed()


@cocotb.test()
async def random_dot_products(dut):
    await reset(dut)
    rng = np.random.default_rng(1)
    for trial in range(50):
        n = int(rng.integers(1, 300))
        a = rng.integers(-128, 128, n, dtype=np.int64)
        b = rng.integers(-128, 128, n, dtype=np.int64)
        got = await dot(dut, a, b, gap_prob=0.2)
        want = int(np.dot(a, b))
        assert got == want, f"trial {trial} (n={n}): got {got}, want {want}"
    dut._log.info("50 random dot products match numpy")


@cocotb.test()
async def worst_case_corner(dut):
    """-128 * -128 = +16384: the one product that needs the full 16 bits."""
    await reset(dut)
    a = np.full(1000, -128, dtype=np.int64)
    got = await dot(dut, a, a)
    assert got == 1000 * 16384, got


# ------------------------------------------------------------------ runner
def test_mac_runner():
    from pathlib import Path

    from common.sim import run
    run(lab_dir=Path(__file__).resolve().parent, toplevel="mac_int8",
        sources=["rtl/mac_int8.sv"], test_module="test_mac")


if __name__ == "__main__":
    import os
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
    test_mac_runner()
