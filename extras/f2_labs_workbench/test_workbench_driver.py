"""Verify extras/f2_labs_workbench/host/workbench_driver.py against labs_workbench_axil.sv via cocotb."""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE / "host"))

import cocotb  # noqa: E402
from cocotb.clock import Clock  # noqa: E402
from cocotb.task import bridge, resume  # noqa: E402
from cocotb.triggers import ClockCycles, ReadOnly, RisingEdge  # noqa: E402


class SimBar:
    def __init__(self, dut):
        self.dut = dut
        self.n_transactions = 0
        self.poke = resume(self._write)
        self.peek = resume(self._read)

    async def _write(self, addr, data):
        d = self.dut
        await RisingEdge(d.clk)
        d.s_axil_awaddr.value, d.s_axil_awvalid.value = addr, 1
        d.s_axil_wdata.value, d.s_axil_wstrb.value, d.s_axil_wvalid.value = data & 0xFFFFFFFF, 0xF, 1
        aw_done = w_done = False
        while not (aw_done and w_done):
            await ReadOnly()
            aw_hs = d.s_axil_awvalid.value == 1 and d.s_axil_awready.value == 1
            w_hs = d.s_axil_wvalid.value == 1 and d.s_axil_wready.value == 1
            await RisingEdge(d.clk)
            if aw_hs:
                d.s_axil_awvalid.value, aw_done = 0, True
            if w_hs:
                d.s_axil_wvalid.value, w_done = 0, True
        d.s_axil_bready.value = 1
        while True:
            await ReadOnly()
            b = d.s_axil_bvalid.value == 1
            await RisingEdge(d.clk)
            if b:
                break
        d.s_axil_bready.value = 0
        self.n_transactions += 1

    async def _read(self, addr):
        d = self.dut
        await RisingEdge(d.clk)
        d.s_axil_araddr.value, d.s_axil_arvalid.value = addr, 1
        while True:
            await ReadOnly()
            hs = d.s_axil_arready.value == 1
            await RisingEdge(d.clk)
            if hs:
                break
        d.s_axil_arvalid.value, d.s_axil_rready.value = 0, 1
        while True:
            await ReadOnly()
            if d.s_axil_rvalid.value == 1:
                data = int(d.s_axil_rdata.value)
                await RisingEdge(d.clk)
                break
            await RisingEdge(d.clk)
        d.s_axil_rready.value = 0
        self.n_transactions += 1
        return data


@cocotb.test()
async def run_workbench_driver(dut):
    from workbench_driver import LabsWorkbench

    Clock(dut.clk, 4, unit="ns").start()
    for s in (dut.s_axil_awvalid, dut.s_axil_wvalid, dut.s_axil_bready, dut.s_axil_arvalid, dut.s_axil_rready):
        s.value = 0
    dut.rst.value = 1
    await ClockCycles(dut.clk, 5)
    dut.rst.value = 0

    bar = SimBar(dut)
    wb = LabsWorkbench(bar)
    res = await bridge(lambda: wb.run_all(measure_clock=False))()
    dut._log.info(f"workbench driver passed in {bar.n_transactions} AXI-Lite txns: {res}")


def test_driver_runner():
    from common.sim import run

    lab4 = ROOT / "labs" / "lab04_silu"
    sys.path.insert(0, str(lab4))
    from gen_silu_rom import write_hex

    write_hex(lab4 / "silu_rom.hex")
    shutil.copy(lab4 / "silu_rom.hex", HERE / "silu_rom.hex")
    run(
        lab_dir=HERE,
        toplevel="labs_workbench_axil",
        sources=[
            "../../labs/lab00_counter/rtl/counter.sv",
            "../../labs/lab01_mac/rtl/mac_int8.sv",
            "../../labs/lab02_dot/rtl/dot_stream.sv",
            "../../labs/lab04_silu/rtl/silu_lut.sv",
            "rtl/labs_workbench_axil.sv",
        ],
        test_module="test_workbench_driver",
    )


if __name__ == "__main__":
    test_driver_runner()
