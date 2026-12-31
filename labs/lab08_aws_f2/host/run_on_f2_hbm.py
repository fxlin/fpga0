"""Run Lab 7's W4A8 GEMV kernel on real AWS F2 HBM2 + XDMA.

Uses OCL BAR0 (F2Bar) for kernel control and /dev/xdma0_h2c_0 + /dev/xdma0_c2h_0 for DMA
into F2's 16 GiB HBM2 at 0x10_0000_0000.

    sudo -E env PATH=$PATH python3 labs/lab08_aws_f2/host/run_on_f2_hbm.py --prompt "ROMEO:" --n-new 60
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
TINYLLM = ROOT / "common" / "tinyllm"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(TINYLLM))
sys.path.insert(0, str(HERE))

from common.quant import act_words, dequant_output, gemv_w4a8_golden, quantize_act_int8  # noqa: E402
from f2_bar import F2Bar  # noqa: E402
from tinyllm import GoldenW4A8Backend, QuantizedModel, TinyLLM, generate, load  # noqa: E402

HBM_STAT_REG = 0x0300
HLS_BASE = 0x1000

AP_CTRL = HLS_BASE + 0x000
GIE     = HLS_BASE + 0x004
IER     = HLS_BASE + 0x008
ISR     = HLS_BASE + 0x00C
WMEM_LO = HLS_BASE + 0x010
WMEM_HI = HLS_BASE + 0x014
ACT_LO  = HLS_BASE + 0x01C
ACT_HI  = HLS_BASE + 0x020
Y_LO    = HLS_BASE + 0x028
Y_HI    = HLS_BASE + 0x02C
BASE_R  = HLS_BASE + 0x034
BEATS_R = HLS_BASE + 0x03C
ROWS_R  = HLS_BASE + 0x044
KB_R    = HLS_BASE + 0x04C
GB_R    = HLS_BASE + 0x054
ID_REG  = HLS_BASE + 0x100
PERF_R  = HLS_BASE + 0x104
DBG_R   = HLS_BASE + 0x108

MAGIC = 0x4C4C4D38     # "LLM8" (1x 128b + bridge)
MAGIC_4X = 0x4C4C4D34  # "LLM4" (4x row-parallel native 512b, no bridge)
WMEM_WORDS = 8192
WMEM_WORDS_512 = 2048
HBM_WMEM = 0x10_0000_0000
HBM_ACT  = 0x10_0010_0000
HBM_Y    = 0x10_0020_0000


def pack_weights_4x(lines: list[str], man: dict) -> tuple[bytearray, dict[str, tuple[int, int]]]:
    """Pack weights.hex 4-row-interleaved into 512-bit (64 B) HBM words for the 4x kernel."""
    wbuf = bytearray(WMEM_WORDS_512 * 64)
    layout: dict[str, tuple[int, int]] = {}
    next_b512 = 0
    for name, L in man["layers"].items():
        base1x, rows, kb = int(L["base"]), int(L["rows"]), int(L["kb"])
        row_groups = (rows + 3) // 4
        b512 = next_b512
        for rg in range(row_groups):
            for b in range(kb):
                word_off = 64 * (b512 + rg * kb + b)
                for e in range(4):
                    r = rg * 4 + e
                    if r < rows:
                        val = int(lines[base1x + r * kb + b], 16)
                        wbuf[word_off + 16 * e:word_off + 16 * (e + 1)] = val.to_bytes(16, "little")
        layout[name] = (b512, row_groups * kb)
        next_b512 += row_groups * kb
    assert next_b512 <= WMEM_WORDS_512
    return wbuf, layout


class F2HbmGemvLinear:
    def __init__(self, bar: F2Bar, h2c_fd: int, c2h_fd: int, man: dict, qm: QuantizedModel,
                 verify: bool = True, layout_4x: dict[str, tuple[int, int]] | None = None):
        self.bar = bar
        self.h2c_fd = h2c_fd
        self.c2h_fd = c2h_fd
        self.man = man
        self.qm = qm
        self.verify = verify
        self.layout_4x = layout_4x
        self.calls = 0
        self.mismatches = 0
        self.engine_cycles = 0
        self.t_h2d_s = 0.0
        self.t_kernel_s = 0.0
        self.t_d2h_s = 0.0

    def __call__(self, name: str, x: np.ndarray) -> np.ndarray:
        L = self.man["layers"][name]
        q, m, S = self.qm.layers[name]
        xq, sx = quantize_act_int8(x)

        words = act_words(xq, self.man["P"])
        act_bytes = len(words) * 16
        # Pad H2D DMA length to 64 B for clean alignment on AXI4/XDMA
        pad_len = max(64, (act_bytes + 63) & ~63)
        buf = bytearray(pad_len)
        for i, w in enumerate(words):
            buf[16 * i:16 * (i + 1)] = int(w).to_bytes(16, "little")

        t0 = time.perf_counter()
        os.pwrite(self.h2c_fd, buf, HBM_ACT)
        t1 = time.perf_counter()

        base, beats = self.layout_4x[name] if self.layout_4x else (int(L["base"]), int(L["beats"]))
        bar = self.bar
        bar.poke(BASE_R, base)
        bar.poke(BEATS_R, beats)
        bar.poke(ROWS_R, int(L["rows"]))
        bar.poke(KB_R, int(L["kb"]))
        bar.poke(GB_R, int(L["gb"]))
        bar.poke(AP_CTRL, 0x01)
        while not (bar.peek(AP_CTRL) & 0x02):
            pass
        bar.poke(AP_CTRL, 0x10)
        _ = bar.peek(ISR)
        t2 = time.perf_counter()

        self.engine_cycles += bar.peek(PERF_R)
        out_bytes = L["rows"] * 8
        raw = os.pread(self.c2h_fd, out_bytes, HBM_Y)
        y_int = np.frombuffer(raw, dtype=np.int64).copy()
        t3 = time.perf_counter()

        self.t_h2d_s += t1 - t0
        self.t_kernel_s += t2 - t1
        self.t_d2h_s += t3 - t2
        self.calls += 1

        if self.verify and not np.array_equal(y_int, gemv_w4a8_golden(q, m, xq, self.qm.G)):
            self.mismatches += 1
        return dequant_output(y_int, S, sx)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--slot", type=int, default=0)
    ap.add_argument("--h2c", default="/dev/xdma0_h2c_0")
    ap.add_argument("--c2h", default="/dev/xdma0_c2h_0")
    ap.add_argument("--prompt", default="ROMEO:")
    ap.add_argument("--n-new", type=int, default=60)
    ap.add_argument("--no-verify", action="store_true")
    ap.add_argument("--4x", dest="four_x", action="store_true",
                    help="Target 4x row-parallel native 512-bit AFI (ID 0x4C4C4D34)")
    args = ap.parse_args()
    prompt = args.prompt.replace("\\n", "\n") + "\n"

    man = json.loads((TINYLLM / "build" / "manifest.json").read_text())
    cfg, vocab, params = load()
    qm = QuantizedModel(params, cfg, G=man["G"])

    lines = (TINYLLM / "build" / "weights.hex").read_text().split()
    if args.four_x:
        wbuf, layout_4x = pack_weights_4x(lines, man)
        expected_id = MAGIC_4X
    else:
        assert len(lines) <= WMEM_WORDS
        wbuf = bytearray(WMEM_WORDS * 16)
        for i, line in enumerate(lines):
            wbuf[16 * i:16 * (i + 1)] = int(line, 16).to_bytes(16, "little")
        layout_4x = None
        expected_id = MAGIC

    bar = F2Bar(slot=args.slot)
    if hasattr(bar.lib, "aws_clkgen_deassert_resets"):
        bar.lib.aws_clkgen_deassert_resets.argtypes = [ctypes.c_int]
        bar.lib.aws_clkgen_deassert_resets.restype = ctypes.c_int
        rc = bar.lib.aws_clkgen_deassert_resets(args.slot)
        if rc != 0:
            print(f"note: aws_clkgen_deassert_resets returned {rc} (continuing)")
    h2c_fd = os.open(args.h2c, os.O_WRONLY)
    c2h_fd = os.open(args.c2h, os.O_RDONLY)
    try:
        # Wait briefly for HBM init if just loaded
        for _ in range(100):
            st = bar.peek(HBM_STAT_REG)
            if (st & 0xE) == 0x6:
                print(f"HBM ready: status={st:#x}")
                break
            time.sleep(0.05)
        else:
            raise RuntimeError(f"HBM not ready: status={st:#x}")

        ident = bar.peek(ID_REG)
        if ident != expected_id:
            raise RuntimeError(f"unexpected ID {ident:#010x}, expected {expected_id:#010x}")

        # Enable ap_done interrupt so wrapper PERF counter tracks completion accurately
        bar.poke(GIE, 1)
        bar.poke(IER, 1)
        bar.poke(WMEM_LO, HBM_WMEM & 0xFFFFFFFF)
        bar.poke(WMEM_HI, (HBM_WMEM >> 32) & 0xFFFFFFFF)
        bar.poke(ACT_LO, HBM_ACT & 0xFFFFFFFF)
        bar.poke(ACT_HI, (HBM_ACT >> 32) & 0xFFFFFFFF)
        bar.poke(Y_LO, HBM_Y & 0xFFFFFFFF)
        bar.poke(Y_HI, (HBM_Y >> 32) & 0xFFFFFFFF)

        t0 = time.perf_counter()
        os.pwrite(h2c_fd, wbuf, HBM_WMEM)
        wload_s = time.perf_counter() - t0
        print(f"loaded {len(lines)} weight beats ({len(wbuf) // 1024} KiB) into F2 HBM2 via XDMA in {wload_s * 1e3:.2f} ms")

        backend = F2HbmGemvLinear(bar, h2c_fd, c2h_fd, man, qm, verify=not args.no_verify, layout_4x=layout_4x)
        t0 = time.perf_counter()
        text = generate(TinyLLM(cfg, params, backend), vocab, prompt, args.n_new)
        wall_s = time.perf_counter() - t0
        dbg = bar.peek(DBG_R)
    finally:
        os.close(h2c_fd)
        os.close(c2h_fd)
        bar.close()

    n_tok = len(prompt) + args.n_new
    golden = generate(TinyLLM(cfg, params, GoldenW4A8Backend(qm)), vocab, prompt, args.n_new)
    print(f"F2-HBM : {text!r}")
    print(f"golden : {golden!r}")
    print(f"{backend.calls} GEMV calls, {backend.mismatches} mismatches vs golden, dbg={dbg:#010x}")
    print(f"engine time / token  : {backend.engine_cycles / n_tok:,.0f} cycles = "
          f"{backend.engine_cycles / n_tok / 250e6 * 1e6:.1f} us at 250 MHz")
    print(f"kernel wait / token  : {backend.t_kernel_s / n_tok * 1e3:.3f} ms "
          f"({backend.t_kernel_s / backend.calls * 1e6:.1f} us/call)")
    print(f"XDMA H2D act / token : {backend.t_h2d_s / n_tok * 1e3:.3f} ms")
    print(f"XDMA C2H out / token : {backend.t_d2h_s / n_tok * 1e3:.3f} ms")
    print(f"wall time / token    : {wall_s / n_tok * 1e3:.3f} ms  (incl. Python + verify={not args.no_verify})")
    sys.exit(0 if text == golden and backend.mismatches == 0 else 1)


if __name__ == "__main__":
    main()
