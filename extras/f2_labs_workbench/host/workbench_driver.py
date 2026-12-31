"""Host-side driver for labs_workbench_axil (Labs 0, 1, 2, 4).

The same code runs against Verilator/cocotb (SimBar) and real AWS F2 hardware (F2Bar).
"""
from __future__ import annotations

import struct
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "labs" / "lab04_silu"))
from gen_silu_rom import silu_table  # noqa: E402

# ---------------------------------------------------------------- register map
ID, CAPS, SCRATCH = 0x000, 0x004, 0x008
EXPECTED_ID = 0x4C414253      # "LABS"
EXPECTED_CAPS = 0x00100820    # {0, LAB4_P=16, LAB2_P=8, LAB0_W=32}

LAB0_CTRL, LAB0_COUNT32, LAB0_COUNT8, LAB0_WRAP8_CNT = 0x100, 0x104, 0x108, 0x10C
LAB1_PUSH, LAB1_ACC, LAB1_RST = 0x200, 0x204, 0x208
LAB2_A0, LAB2_A1, LAB2_B0, LAB2_B1 = 0x300, 0x304, 0x308, 0x30C
LAB2_PUSH, LAB2_STATUS, LAB2_OUT = 0x310, 0x314, 0x318
LAB4_SINGLE_X, LAB4_SINGLE_Y, LAB4_STATUS = 0x400, 0x404, 0x408
LAB4_BANK_X0, LAB4_BANK_Y0 = 0x410, 0x420


def _s32(v: int) -> int:
    v &= 0xFFFFFFFF
    return v - (1 << 32) if (v & 0x80000000) else v


def _s16(v: int) -> int:
    v &= 0xFFFF
    return v - (1 << 16) if (v & 0x8000) else v


def _pack_i8x8(vals: list[int]) -> tuple[int, int]:
    b = struct.pack("<8b", *vals)
    return struct.unpack("<II", b)


def _pack_i8x16(vals: list[int]) -> tuple[int, int, int, int]:
    b = struct.pack("<16b", *vals)
    return struct.unpack("<IIII", b)


class LabsWorkbench:
    def __init__(self, bar):
        self.bar = bar

    def check(self) -> None:
        ident = self.bar.peek(ID)
        if ident != EXPECTED_ID:
            raise RuntimeError(f"unexpected ID {ident:#010x} (expected {EXPECTED_ID:#010x})")
        caps = self.bar.peek(CAPS)
        if caps != EXPECTED_CAPS:
            raise RuntimeError(f"unexpected CAPS {caps:#010x} (expected {EXPECTED_CAPS:#010x})")
        for pat in (0xA5A55A5A, 0x12345678, 0x00000000):
            self.bar.poke(SCRATCH, pat)
            got = self.bar.peek(SCRATCH)
            if got != pat:
                raise RuntimeError(f"SCRATCH mismatch: wrote {pat:#010x}, read {got:#010x}")

    def test_lab0(self, measure_clock: bool = False) -> dict:
        self.bar.poke(LAB0_CTRL, 0x4)  # clr
        assert self.bar.peek(LAB0_COUNT32) == 0
        assert (self.bar.peek(LAB0_COUNT8) & 0xFF) == 0
        for _ in range(10):
            self.bar.poke(LAB0_CTRL, 0x2)  # single-cycle step
        c32 = self.bar.peek(LAB0_COUNT32)
        c8 = self.bar.peek(LAB0_COUNT8)
        assert c32 == 10, f"LAB0 step count32={c32}, expected 10"
        assert (c8 & 0xFF) == 10, f"LAB0 step count8={c8 & 0xFF}, expected 10"

        # Free-run check (and optional clock frequency measurement on real hardware)
        self.bar.poke(LAB0_CTRL, 0x4)  # clr
        t0 = time.perf_counter()
        self.bar.poke(LAB0_CTRL, 0x1)  # en=1
        if measure_clock:
            time.sleep(0.2)
        else:
            for _ in range(64):
                _ = self.bar.peek(ID)
        self.bar.poke(LAB0_CTRL, 0x0)  # en=0
        dt = time.perf_counter() - t0

        c32 = self.bar.peek(LAB0_COUNT32)
        c8_reg = self.bar.peek(LAB0_COUNT8)
        wrap8_cnt = self.bar.peek(LAB0_WRAP8_CNT)
        assert c32 > 255, f"LAB0 free-run count32={c32} did not wrap 8-bit counter"
        assert (c8_reg & 0xFF) == (c32 & 0xFF), f"LAB0 count8 mismatch: {c8_reg & 0xFF} vs {c32 & 0xFF}"
        assert (c8_reg >> 8) & 1 == 1, "LAB0 wrap8 sticky bit not set"
        assert wrap8_cnt == (c32 >> 8), f"LAB0 wrap8_cnt={wrap8_cnt} vs expected {c32 >> 8}"

        info = {"count32": c32, "wrap8_cnt": wrap8_cnt, "dt_s": dt}
        if measure_clock and dt > 0:
            info["measured_mhz"] = c32 / dt / 1e6
        return info

    def test_lab1(self) -> int:
        rng = np.random.default_rng(1)
        self.bar.poke(LAB1_RST, 1)
        assert _s32(self.bar.peek(LAB1_ACC)) == 0

        # Deterministic corner cases
        cases = [(-7, 13, 1), (5, -3, 0), (-128, -128, 1), (-128, 127, 0), (127, 127, 0)]
        acc = 0
        for a, b, clr in cases:
            self.bar.poke(LAB1_PUSH, ((clr & 1) << 16) | ((b & 0xFF) << 8) | (a & 0xFF))
            acc = (0 if clr else acc) + a * b
            got = _s32(self.bar.peek(LAB1_ACC))
            assert got == acc, f"LAB1 corner ({a},{b},clr={clr}): got {got}, want {acc}"

        # Randomized stream
        n_steps = 128
        for i in range(n_steps):
            a = int(rng.integers(-128, 128))
            b = int(rng.integers(-128, 128))
            clr = 1 if (i % 16 == 0) else 0
            self.bar.poke(LAB1_PUSH, ((clr & 1) << 16) | ((b & 0xFF) << 8) | (a & 0xFF))
            acc = (0 if clr else acc) + a * b
            got = _s32(self.bar.peek(LAB1_ACC))
            assert got == acc, f"LAB1 step {i} ({a},{b},clr={clr}): got {got}, want {acc}"
        return len(cases) + n_steps

    def test_lab2(self) -> int:
        rng = np.random.default_rng(2)
        self.bar.poke(LAB2_PUSH, 2)  # reset
        assert self.bar.peek(LAB2_STATUS) == 0x1  # out_valid=0, in_ready=1

        # Test multi-beat vectors
        n_vecs = 24
        for v_idx in range(n_vecs):
            n_beats = int(rng.integers(1, 5))
            want = 0
            for b_idx in range(n_beats):
                a = [int(x) for x in rng.integers(-128, 128, size=8)]
                b = [int(x) for x in rng.integers(-128, 128, size=8)]
                want += sum(x * y for x, y in zip(a, b))
                a0, a1 = _pack_i8x8(a)
                b0, b1 = _pack_i8x8(b)
                self.bar.poke(LAB2_A0, a0)
                self.bar.poke(LAB2_A1, a1)
                self.bar.poke(LAB2_B0, b0)
                self.bar.poke(LAB2_B1, b1)
                last = 1 if (b_idx == n_beats - 1) else 0
                self.bar.poke(LAB2_PUSH, last)
            st = self.bar.peek(LAB2_STATUS)
            assert (st & 0x2) != 0, f"LAB2 vec {v_idx}: expected out_valid=1, got status={st:#x}"
            assert (st & 0x1) == 0, f"LAB2 vec {v_idx}: expected backpressure in_ready=0, got status={st:#x}"
            got = _s32(self.bar.peek(LAB2_OUT))
            assert got == want, f"LAB2 vec {v_idx}: got {got}, want {want}"
            assert self.bar.peek(LAB2_STATUS) == 0x1

        # Explicit stall-then-pop test: push vec1, verify stalled, push vec2 while stalled, pop both
        a1_vec = [1, 2, 3, 4, 5, 6, 7, 8]
        b1_vec = [1] * 8
        a2_vec = [3] * 8
        b2_vec = [-2] * 8
        for a, b in ((a1_vec, b1_vec), (a2_vec, b2_vec)):
            a0, a1 = _pack_i8x8(a)
            b0, b1 = _pack_i8x8(b)
            self.bar.poke(LAB2_A0, a0)
            self.bar.poke(LAB2_A1, a1)
            self.bar.poke(LAB2_B0, b0)
            self.bar.poke(LAB2_B1, b1)
            self.bar.poke(LAB2_PUSH, 1)
            assert self.bar.peek(LAB2_STATUS) == 0x2
        got1 = _s32(self.bar.peek(LAB2_OUT))
        assert got1 == 36, f"LAB2 backpressure vec1 got {got1}, want 36"
        while not (self.bar.peek(LAB2_STATUS) & 0x2):
            pass
        got2 = _s32(self.bar.peek(LAB2_OUT))
        assert got2 == -48, f"LAB2 backpressure vec2 got {got2}, want -48"
        return n_vecs + 2

    def test_lab4(self) -> tuple[int, int]:
        expected = [int(v) for v in silu_table()]

        # All 256 entries through single silu_lut
        for raw in range(256):
            self.bar.poke(LAB4_SINGLE_X, raw)
            while not (self.bar.peek(LAB4_STATUS) & 0x1):
                pass
            got = _s32(self.bar.peek(LAB4_SINGLE_Y))
            if got != expected[raw]:
                raise AssertionError(f"LAB4 single x_raw={raw}: got {got}, want {expected[raw]}")

        # All 256 entries in 16 batches through 16-lane silu_bank
        for base in range(0, 256, 16):
            vals = [((base + i) - 256 if (base + i) >= 128 else (base + i)) for i in range(16)]
            w0, w1, w2, w3 = _pack_i8x16(vals)
            self.bar.poke(LAB4_BANK_X0, w0)
            self.bar.poke(LAB4_BANK_X0 + 4, w1)
            self.bar.poke(LAB4_BANK_X0 + 8, w2)
            self.bar.poke(LAB4_BANK_X0 + 12, w3)
            while not (self.bar.peek(LAB4_STATUS) & 0x2):
                pass
            for k in range(8):
                word = self.bar.peek(LAB4_BANK_Y0 + 4 * k)
                lo = _s16(word & 0xFFFF)
                hi = _s16((word >> 16) & 0xFFFF)
                i_lo, i_hi = base + 2 * k, base + 2 * k + 1
                if lo != expected[i_lo] or hi != expected[i_hi]:
                    raise AssertionError(
                        f"LAB4 bank base={base} k={k}: got ({lo}, {hi}), want ({expected[i_lo]}, {expected[i_hi]})"
                    )
        return 256, 256

    def run_all(self, measure_clock: bool = False) -> dict:
        self.check()
        l0 = self.test_lab0(measure_clock=measure_clock)
        l1 = self.test_lab1()
        l2 = self.test_lab2()
        l4_single, l4_bank = self.test_lab4()
        return {
            "lab0": l0,
            "lab1_ops": l1,
            "lab2_vecs": l2,
            "lab4_single": l4_single,
            "lab4_bank": l4_bank,
        }
