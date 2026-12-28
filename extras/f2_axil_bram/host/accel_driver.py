"""Host-side driver for llm_accel_axil: the same code runs against the simulator and the real F2 FPGA.

It only needs a `bar` object with two methods:
    bar.poke(offset, value32)      # 32-bit register write
    bar.peek(offset) -> int        # 32-bit register read
On F2 that's `f2_bar.F2Bar` (PCIe BAR0 = the shell's OCL AXI-Lite port, via AWS's libfpga_mgmt).
In simulation it's `SimBar` in test_driver.py (an AXI-Lite master driving the RTL).
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
LAB5 = ROOT / "common" / "tinyllm"
sys.path.insert(0, str(ROOT))                 # repo root, for `common`
sys.path.insert(0, str(LAB5))

from common.quant import act_words, dequant_output, gemv_w4a8_golden, quantize_act_int8  # noqa: E402

# ---------------------------------------------------------------- register map (see rtl/llm_accel_axil.sv)
ID, CTRL, STATUS, PERF = 0x00, 0x04, 0x08, 0x0C
CMD_BASE, CMD_BEATS, CMD_ROWS, CMD_KB, CMD_GB, CFG = 0x10, 0x14, 0x18, 0x1C, 0x20, 0x24
W_ADDR, W_D0, W_D1, W_D2 = 0x30, 0x34, 0x38, 0x3C
A_ADDR, A_D0, A_D1, A_D2, A_D3 = 0x40, 0x44, 0x48, 0x4C, 0x50
R_ADDR, R_LO, R_HI = 0x60, 0x64, 0x68
MAGIC = 0x4C4C4D31                                   # "LLM1"
M32 = 0xFFFFFFFF


class LlmAccel:
    def __init__(self, bar, manifest: dict):
        self.bar, self.man = bar, manifest
        self.engine_cycles = 0
        self.calls = 0
        self.beats = 0

    # ------------------------------------------------------------ setup
    def check(self) -> None:
        ident = self.bar.peek(ID)
        if ident != MAGIC:
            raise RuntimeError(f"unexpected ID register {ident:#010x}: is the right AFI loaded?")
        cfg = self.bar.peek(CFG)
        p, max_k_beats = cfg & 0xFF, (cfg >> 8) & 0xFF
        if p != self.man["P"]:
            raise RuntimeError(f"hardware has P={p}, model was compiled for P={self.man['P']}")
        self.max_k_beats = max_k_beats

    def load_weights(self, weights_hex: Path) -> float:
        """Write every weight beat through registers. Returns seconds taken."""
        t0 = time.time()
        self.bar.poke(W_ADDR, 0)
        for line in Path(weights_hex).read_text().split():
            beat = int(line, 16)                      # {scale[15:0], weights[63:0]}
            self.bar.poke(W_D0, beat & M32)
            self.bar.poke(W_D1, (beat >> 32) & M32)
            self.bar.poke(W_D2, (beat >> 64) & 0xFFFF)   # commits the beat, advances W_ADDR
        return time.time() - t0

    # ------------------------------------------------------------ one GEMV
    def gemv(self, name: str, xq: np.ndarray) -> np.ndarray:
        L, bar = self.man["layers"][name], self.bar
        bar.poke(A_ADDR, 0)
        for word in act_words(xq, self.man["P"]):     # 128-bit activation words
            bar.poke(A_D0, word & M32)
            bar.poke(A_D1, (word >> 32) & M32)
            bar.poke(A_D2, (word >> 64) & M32)
            bar.poke(A_D3, (word >> 96) & M32)        # commits the word, advances A_ADDR
        bar.poke(CMD_BASE, L["base"])
        bar.poke(CMD_BEATS, L["beats"])
        bar.poke(CMD_ROWS, L["rows"])
        bar.poke(CMD_KB, L["kb"])
        bar.poke(CMD_GB, L["gb"])
        bar.poke(CTRL, 1)
        while not (bar.peek(STATUS) & 2):             # poll the done bit
            pass
        self.engine_cycles += bar.peek(PERF)
        self.calls += 1
        self.beats += L["beats"]
        bar.poke(R_ADDR, 0)
        out = np.empty(L["rows"], dtype=np.int64)
        for r in range(L["rows"]):
            lo = bar.peek(R_LO)
            hi = bar.peek(R_HI)                       # also advances R_ADDR
            v = (hi << 32) | lo
            out[r] = v - (1 << 64) if v >> 63 else v  # sign-extended 64-bit two's complement
        return out


class AccelLinear:
    """The TinyLLM `linear` backend: quantize x, run the GEMV on the accelerator, dequantize.
    With verify=True, every result is also checked against the bit-exact numpy model."""

    def __init__(self, accel: LlmAccel, qmodel, verify: bool = True):
        self.accel, self.qm, self.verify = accel, qmodel, verify
        self.mismatches = 0

    def __call__(self, name: str, x: np.ndarray) -> np.ndarray:
        q, m, S = self.qm.layers[name]
        xq, sx = quantize_act_int8(x)
        y_int = self.accel.gemv(name, xq)
        if self.verify and not np.array_equal(y_int, gemv_w4a8_golden(q, m, xq, self.qm.G)):
            self.mismatches += 1
        return dequant_output(y_int, S, sx)
