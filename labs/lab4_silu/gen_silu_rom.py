"""Generate the SiLU lookup table for silu_lut.sv. Also the golden model the test compares against.

Run: python gen_silu_rom.py   ->   writes silu_rom.hex (256 lines of 4 hex digits)
"""
from pathlib import Path

import numpy as np

IN_FRAC = 4       # x_q is Q3.4
OUT_FRAC = 8      # y_q is Q7.8


def silu(x):
    return x / (1.0 + np.exp(-x))


def silu_table() -> np.ndarray:
    """Entry i holds round(silu(x) * 256) for the int8 whose bit pattern is i."""
    raw = np.arange(256)
    x_q = np.where(raw < 128, raw, raw - 256)                 # reinterpret as signed int8
    y = silu(x_q / (1 << IN_FRAC))
    return np.clip(np.rint(y * (1 << OUT_FRAC)), -32768, 32767).astype(np.int64)


def write_hex(path: Path) -> None:
    with open(path, "w") as f:
        for v in silu_table():
            f.write(f"{int(v) & 0xFFFF:04x}\n")                # two's complement, 16 bits


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    write_hex(here / "silu_rom.hex")                       # the ROM contents ($readmemh in the RTL)
    (here / "build" / "vectors").mkdir(parents=True, exist_ok=True)
    write_hex(here / "build" / "vectors" / "silu_expected.hex")   # what the testbench expects
    # error budget vs float SiLU, on inputs that are NOT on the 1/16 grid
    xs = np.random.default_rng(0).uniform(-8, 7.9, 100_000)
    x_q = np.clip(np.rint(xs * (1 << IN_FRAC)), -128, 127).astype(int)
    err = np.abs(silu_table()[x_q & 0xFF] / (1 << OUT_FRAC) - silu(xs))
    print(f"wrote silu_rom.hex + build/vectors/silu_expected.hex; "
          f"vs float SiLU: max err {err.max():.4f}, mean {err.mean():.4f}")
