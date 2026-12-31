"""Lab 9: verify the HOST SOFTWARE (host/accel_driver.py) against the RTL, before touching AWS.

cocotb plays the PCIe link: `SimBar` turns each poke/peek into a real AXI4-Lite transaction on
llm_accel_axil's port. The driver and the tiny-LLM loop are the exact code that run_on_f2.py
uses on the F2 instance; only the bar object differs. If this passes, a failure on F2 points at
the CL integration or the PCIe layer, not at the driver or the RTL.

Needs the open-source path: Verilator + cocotb (pip install cocotb).
    python test_driver.py                 # PROMPT / N_NEW env vars, default 20 decode steps
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE / "host"))

import json  # noqa: E402
import os  # noqa: E402
import time  # noqa: E402

import cocotb  # noqa: E402
from cocotb.clock import Clock  # noqa: E402
from cocotb.task import bridge, resume  # noqa: E402
from cocotb.triggers import ClockCycles, ReadOnly, RisingEdge  # noqa: E402

PROMPT = os.getenv("PROMPT", "ROMEO:\n")
N_NEW = int(os.getenv("N_NEW", "13"))


class SimBar:
    """poke/peek implemented as AXI4-Lite transactions on the DUT. Blocking calls (via resume),
    so the synchronous driver code can use them from cocotb's bridge thread."""

    def __init__(self, dut):
        self.dut = dut
        self.n_transactions = 0
        self.poke = resume(self._write)
        self.peek = resume(self._read)

    async def _write(self, addr, data):
        d = self.dut
        await RisingEdge(d.clk)
        d.s_axil_awaddr.value, d.s_axil_awvalid.value = addr, 1
        d.s_axil_wdata.value, d.s_axil_wstrb.value, d.s_axil_wvalid.value = data, 0xF, 1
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
async def generate_through_registers(dut):
    from accel_driver import LAB5, AccelLinear, LlmAccel
    from tinyllm import GoldenW4A8Backend, QuantizedModel, TinyLLM, generate, load

    Clock(dut.clk, 4, unit="ns").start()                  # 250 MHz, like F2's clk_main_a0
    for s in (dut.s_axil_awvalid, dut.s_axil_wvalid, dut.s_axil_bready, dut.s_axil_arvalid, dut.s_axil_rready):
        s.value = 0
    dut.rst.value = 1
    await ClockCycles(dut.clk, 5)
    dut.rst.value = 0

    man = json.loads((LAB5 / "build" / "manifest.json").read_text())
    cfg, vocab, params = load()
    qm = QuantizedModel(params, cfg, G=man["G"])
    bar = SimBar(dut)
    accel = LlmAccel(bar, man)

    def host_program():                                    # identical to run_on_f2.py's sequence
        accel.check()
        accel.load_weights(LAB5 / "build" / "weights.hex")
        backend = AccelLinear(accel, qm, verify=True)
        return generate(TinyLLM(cfg, params, backend), vocab, PROMPT, N_NEW), backend

    t0 = time.time()
    text, backend = await bridge(host_program)()
    golden = generate(TinyLLM(cfg, params, GoldenW4A8Backend(qm)), vocab, PROMPT, N_NEW)
    n_tok = len(PROMPT) + N_NEW
    dut._log.info(f"driver over AXI-Lite : {text!r}")
    dut._log.info(f"golden W4A8          : {golden!r}")
    dut._log.info(f"{accel.calls} GEMV calls, {backend.mismatches} mismatches, "
                  f"{bar.n_transactions:,} register transactions "
                  f"({(bar.n_transactions - 3 * man['total_beats']) / n_tok:,.0f} per token after weight load)")
    dut._log.info(f"sim wall time {time.time() - t0:.0f} s")
    assert backend.mismatches == 0 and text == golden


def test_driver_runner():
    from common.sim import run
    sys.path.insert(0, str(HERE.parents[1] / "common" / "tinyllm"))
    from compile_model import compile_model
    compile_model()
    run(lab_dir=HERE, toplevel="llm_accel_axil",
        sources=["../../labs/lab03_gemv/rtl/gemv_w4a8.sv", "rtl/llm_accel_axil.sv"],
        test_module="test_driver")


if __name__ == "__main__":
    test_driver_runner()
