"""Lab 5: run a tiny LLM with every linear layer executed on the simulated accelerator.

The host side (this file) plays three roles that a real deployment splits across software:
    * runtime/driver  : `Accelerator` writes activations, issues commands, waits, reads results
    * model executor  : tinyllm.TinyLLM does norms, RoPE, attention, SiLU on the "CPU" in numpy
    * verifier        : every accelerator result is compared bit-for-bit with the golden model

The model code is ordinary blocking Python (`y = linear(name, x)`). cocotb's `bridge`/`resume`
let that blocking call hand control to the simulator until the hardware is done, just like a
blocking ioctl() into a device driver.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))  # repo root, for `common`
sys.path.insert(0, str(HERE))

import json  # noqa: E402
import os  # noqa: E402
import time  # noqa: E402

import cocotb  # noqa: E402
import numpy as np  # noqa: E402
from cocotb.clock import Clock  # noqa: E402
from cocotb.task import bridge, resume  # noqa: E402
from cocotb.triggers import ClockCycles, ReadOnly, RisingEdge  # noqa: E402
from cocotb.utils import get_sim_time  # noqa: E402

from common.quant import act_words, dequant_output, gemv_w4a8_golden, quantize_act_int8  # noqa: E402
from tinyllm import FloatBackend, GoldenW4A8Backend, QuantizedModel, TinyLLM, generate, load  # noqa: E402

PROMPT = os.getenv("PROMPT", "ROMEO:\n")
N_NEW = int(os.getenv("N_NEW", "60"))
CLK_NS = 10


class Accelerator:
    """Host-side driver for gemv_coprocessor.sv."""

    def __init__(self, dut, manifest):
        self.dut, self.man = dut, manifest
        self.P = manifest["P"]
        self.engine_cycles = 0          # cycles with the engine busy (from its perf counter)
        self.beats = 0                  # weight beats streamed
        self.calls = 0

    async def reset(self):
        d = self.dut
        Clock(d.clk, CLK_NS, unit="ns").start()
        for s in (d.start, d.act_we, d.act_addr, d.act_wdata, d.rd_addr,
                  d.cmd_base, d.cmd_beats, d.cmd_rows, d.cmd_kb, d.cmd_gb):
            s.value = 0
        d.rst.value = 1
        await ClockCycles(d.clk, 3)
        d.rst.value = 0

    async def gemv(self, name: str, xq: np.ndarray) -> np.ndarray:
        d, L = self.dut, self.man["layers"][name]
        # 1. activation vector -> on-chip buffer (K/P words, one per cycle)
        await RisingEdge(d.clk)
        for addr, word in enumerate(act_words(xq, self.P)):
            d.act_we.value, d.act_addr.value, d.act_wdata.value = 1, addr, word
            await RisingEdge(d.clk)
        d.act_we.value = 0
        # 2. command: which weights, what shape
        d.cmd_base.value, d.cmd_beats.value, d.cmd_rows.value = L["base"], L["beats"], L["rows"]
        d.cmd_kb.value, d.cmd_gb.value = L["kb"], L["gb"]
        d.start.value = 1
        await RisingEdge(d.clk)
        d.start.value = 0
        # 3. wait for the hardware; Python sleeps, Verilator runs at full speed
        await RisingEdge(d.done)
        self.engine_cycles += int(d.perf_cycles.value)
        self.beats += L["beats"]
        self.calls += 1
        # 4. read results back (registered read port: address now, data next cycle)
        out = []
        for i in range(L["rows"] + 1):
            await RisingEdge(d.clk)
            if i < L["rows"]:
                d.rd_addr.value = i
            if i > 0:
                await ReadOnly()
                out.append(d.rd_data.value.to_signed())
        return np.array(out, dtype=np.int64)


@cocotb.test()
async def generate_on_accelerator(dut):
    cfg, vocab, params = load()
    man = json.loads((HERE / "build" / "manifest.json").read_text())
    qm = QuantizedModel(params, cfg, G=man["G"])
    accel = Accelerator(dut, man)
    await accel.reset()

    @resume
    async def fpga_linear(name, x):
        """The backend the model calls. Runs on the accelerator, verified against the golden model."""
        q, m, S = qm.layers[name]
        xq, sx = quantize_act_int8(x)
        y_int = await accel.gemv(name, xq)
        want = gemv_w4a8_golden(q, m, xq, man["G"])
        bad = np.nonzero(y_int != want)[0]
        assert len(bad) == 0, f"{name}: row {bad[0]} got {y_int[bad[0]]} want {want[bad[0]]}"
        return dequant_output(y_int, S, sx)

    wall0, sim0 = time.time(), get_sim_time("ns")
    hw_text = await bridge(generate)(TinyLLM(cfg, params, fpga_linear), vocab, PROMPT, N_NEW)
    wall, sim_cycles = time.time() - wall0, (get_sim_time("ns") - sim0) / CLK_NS

    gold_text = generate(TinyLLM(cfg, params, GoldenW4A8Backend(qm)), vocab, PROMPT, N_NEW)
    float_text = generate(TinyLLM(cfg, params, FloatBackend(params)), vocab, PROMPT, N_NEW)

    n_tok = len(PROMPT) + N_NEW
    eng = accel.engine_cycles / n_tok
    host = sim_cycles / n_tok
    bpt = accel.beats / n_tok
    log = dut._log.info
    log("-" * 72)
    log(f"accelerator : {hw_text!r}")
    log(f"golden W4A8 : {gold_text!r}")
    log(f"float32     : {float_text!r}")
    log("-" * 72)
    log(f"{n_tok} decode steps, {accel.calls} GEMV calls, every result bit-exact vs golden")
    log(f"weight beats / token   : {bpt:.0f}")
    log(f"engine cycles / token  : {eng:.0f}   -> engine busy {bpt / eng:.1%} streaming weights")
    log(f"total cycles / token   : {host:.0f}   (incl. host writing activations + reading results)")
    log(f"at 300 MHz             : {300e6 / eng:,.0f} tok/s if the engine never waited on the host, "
        f"{300e6 / host:,.0f} tok/s as built")
    log(f"simulation wall time   : {wall:.1f} s ({wall / n_tok * 1e3:.0f} ms per token)")
    assert hw_text == gold_text, "accelerator output differs from the golden model"


# ------------------------------------------------------------------ runner
def test_tinyllm_runner():
    from common.sim import run
    from compile_model import compile_model
    man = compile_model()                       # the "compiler" runs before the hardware sim
    wmem = f'"{HERE / "build" / "weights.hex"}"'  # string parameters are passed to the simulator quoted
    run(lab_dir=HERE, toplevel="gemv_coprocessor",
        sources=["../lab3_gemv/rtl/gemv_w4a8.sv", "rtl/gemv_coprocessor.sv"],
        test_module="test_tinyllm",
        parameters={"P": man["P"], "WMEM_FILE": wmem})


if __name__ == "__main__":
    test_tinyllm_runner()
