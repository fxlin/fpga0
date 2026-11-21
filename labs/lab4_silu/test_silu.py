"""Lab 4 testbench: exhaustive check of the SiLU ROM plus an error budget vs float SiLU."""
import cocotb
import numpy as np
from cocotb.clock import Clock
from cocotb.triggers import ClockCycles, ReadOnly, RisingEdge

from gen_silu_rom import IN_FRAC, OUT_FRAC, silu, silu_table


@cocotb.test()
async def exhaustive_and_pipelined(dut):
    """Feed all 256 inputs back to back (one per cycle); outputs arrive one cycle later."""
    Clock(dut.clk, 10, unit="ns").start()
    dut.rst.value = 1
    dut.in_valid.value = 0
    dut.x_q.value = 0
    await ClockCycles(dut.clk, 2)
    dut.rst.value = 0

    inputs = list(range(-128, 128))
    table = silu_table()
    got = []
    for cycle in range(len(inputs) + 1):
        await RisingEdge(dut.clk)
        if cycle < len(inputs):
            dut.in_valid.value = 1
            dut.x_q.value = inputs[cycle]
        else:
            dut.in_valid.value = 0
        await ReadOnly()
        if dut.out_valid.value == 1:
            got.append(dut.y_q.value.to_signed())
    want = [int(table[x & 0xFF]) for x in inputs]
    assert got == want

    # Error budget: compare against float SiLU on inputs that are NOT on the 1/16 grid.
    xs = np.random.default_rng(0).uniform(-8, 7.9, 100_000)
    x_q = np.clip(np.rint(xs * (1 << IN_FRAC)), -128, 127).astype(int)
    y_hw = np.array([table[v & 0xFF] for v in x_q]) / (1 << OUT_FRAC)
    err = np.abs(y_hw - silu(xs))
    dut._log.info(f"256/256 entries exact. vs float SiLU on random inputs: max err {err.max():.4f}, "
                  f"mean {err.mean():.4f}  (output LSB = {1 / (1 << OUT_FRAC):.4f}, "
                  f"input step = {1 / (1 << IN_FRAC):.4f})")


# ------------------------------------------------------------------ runner
def test_silu_runner():
    from pathlib import Path

    from common.sim import run
    from gen_silu_rom import write_hex
    here = Path(__file__).resolve().parent
    write_hex(here / "silu_rom.hex")            # $readmemh reads it relative to the sim's cwd
    run(lab_dir=here, toplevel="silu_lut", sources=["rtl/silu_lut.sv"], test_module="test_silu")


if __name__ == "__main__":
    import os
    import sys
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, os.path.join(here, "..", ".."))
    sys.path.insert(0, here)
    test_silu_runner()
