"""Lab 0 testbench: drive a counter from Python and check it against a one-line software model.

The cocotb timing pattern used in every lab:

    await RisingEdge(dut.clk)   # 1. the clock edge has happened; registers have their new values
    dut.some_input.value = ...  # 2. drive inputs for *this* cycle
    await ReadOnly()            # 3. let combinational logic settle, then sample outputs
                                #    (you may read but not write in ReadOnly)
    ... check outputs ...       # 4. outputs here describe the cycle that ends at the next edge
"""
import random

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import ClockCycles, ReadOnly, RisingEdge

WIDTH = 8


async def reset(dut):
    Clock(dut.clk, 10, unit="ns").start()   # 100 MHz clock, toggles forever in the background
    dut.rst.value = 1
    dut.en.value = 0
    await ClockCycles(dut.clk, 3)
    dut.rst.value = 0


@cocotb.test()
async def counts_and_wraps(dut):
    """Randomly toggle `en` for 1000 cycles; count and wrap must match the model every cycle."""
    await reset(dut)
    model = 0
    wraps_seen = 0
    for cycle in range(1000):
        await RisingEdge(dut.clk)
        en = random.random() < 0.8
        dut.en.value = int(en)
        await ReadOnly()
        assert int(dut.count.value) == model, f"cycle {cycle}: count={int(dut.count.value)} model={model}"
        expect_wrap = en and model == (1 << WIDTH) - 1
        assert int(dut.wrap.value) == expect_wrap, f"cycle {cycle}: wrap mismatch"
        wraps_seen += expect_wrap
        if en:                                  # what the flip-flops will do at the next edge
            model = (model + 1) % (1 << WIDTH)
    dut._log.info(f"1000 cycles OK, counter wrapped {wraps_seen} times")
    assert wraps_seen >= 2


@cocotb.test()
async def reset_wins(dut):
    """Reset has priority over enable."""
    await reset(dut)
    await RisingEdge(dut.clk)
    dut.en.value = 1
    await ClockCycles(dut.clk, 5)
    dut.rst.value = 1
    await RisingEdge(dut.clk)
    await ReadOnly()
    assert int(dut.count.value) == 0


# ------------------------------------------------------------------ runner (python test_counter.py / pytest)
def test_counter_runner():
    from common.sim import run
    from pathlib import Path
    run(lab_dir=Path(__file__).resolve().parent, toplevel="counter", sources=["rtl/counter.sv"],
        test_module="test_counter", parameters={"WIDTH": WIDTH})


if __name__ == "__main__":
    import os
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
    test_counter_runner()
