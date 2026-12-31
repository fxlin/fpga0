#!/usr/bin/env python3
"""Lab 9: Pack W4A8 matrices into C row-sharded dense 512-bit interleaved-scale HBM streams.

Each channel c in 0..C-1 owns N / C output rows, processed in tiles of R = 8 parallel rows.
Within each R-row tile (K weights per row, group size G, P = 16 lanes/row, gb = G / P):
  * Before every chunk of up to S_GROUPS = 4 groups, emit 1 x 512-bit scale beat:
      slot s in 0..3, row r in 0..R-1 -> uint16 m[row, g0 + s] at bit (s*R + r) * 16.
  * Followed by up to 4 * gb dense 512-bit weight beats:
      row r in 0..R-1, lane p in 0..P-1 -> signed int4 q[row, k] at bit (r*P + p) * 4.

Packing density at G = 128, R = 8, P = 16:
  33 beats (1 scale + 32 weight) per 4,096 weights = 4.125 bits/weight (vs. Lab 7's 8.0 bits/weight).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from common.quant import gemv_w4a8_golden, quantize_act_int8, quantize_w4_grouped  # noqa: E402

C = 4
R = 8
P = 16
S_GROUPS = 4  # 4 groups x 8 rows x 16 bits = 512 bits per scale beat


def pack_channel_512b(q_ch: np.ndarray, m_ch: np.ndarray, G: int) -> list[bytes]:
    """Pack one channel's (rows_per_ch, K) int4 weights & (rows_per_ch, K/G) uint16 scales
    into a list of 64-byte (512-bit) little-endian HBM beats."""
    rows, K = q_ch.shape
    assert rows % R == 0 and K % G == 0 and G % P == 0
    gb = G // P
    n_groups = K // G
    beats: list[bytes] = []

    q_u4 = (q_ch.astype(np.int16) & 0xF).astype(np.uint8)
    for rt in range(0, rows, R):
        q_tile = q_u4[rt:rt + R]        # (R, K)
        m_tile = m_ch[rt:rt + R]        # (R, n_groups) uint16
        for g0 in range(0, n_groups, S_GROUPS):
            g_end = min(g0 + S_GROUPS, n_groups)
            # 1) 512-bit scale beat (32 x uint16 little-endian)
            s_arr = np.zeros((S_GROUPS, R), dtype=np.uint16)
            for s in range(g_end - g0):
                s_arr[s, :] = m_tile[:, g0 + s]
            beats.append(s_arr.reshape(-1).tobytes())

            # 2) Pure 512-bit weight beats for groups [g0 .. g_end)
            for g in range(g0, g_end):
                for b in range(gb):
                    k0 = g * G + b * P
                    chunk = q_tile[:, k0:k0 + P]   # (R, 16) nibbles
                    lo = chunk[:, 0::2]
                    hi = chunk[:, 1::2]
                    packed = (lo | (hi << 4)).astype(np.uint8)  # (R, 8) = 64 bytes
                    beats.append(packed.reshape(-1).tobytes())
    return beats


def pack_act_512b(xq: np.ndarray) -> list[bytes]:
    """Pack K int8 activations into ceil(K / 64) 64-byte (512-bit) beats."""
    K = xq.shape[0]
    pad = (-K) % 64
    arr = np.concatenate([xq.astype(np.int8), np.zeros(pad, dtype=np.int8)])
    raw = arr.view(np.uint8).tobytes()
    return [raw[i:i + 64] for i in range(0, len(raw), 64)]


def write_hex512(path: Path, beats: list[bytes]) -> None:
    with open(path, "w") as f:
        for b in beats:
            f.write(f"{int.from_bytes(b, 'little'):0128x}\n")


def main() -> None:
    out_dir = HERE / "build" / "vectors"
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(2026)

    # Test cases: (name, N, K, G)
    # Test 2 specifically uses K=4096 (kb=256, exceeding Lab 3's 8-bit counter and 16-beat LUT RAM)
    cases = [
        ("edge_2grp",    32,  256, 128),    # 2 groups/row (non-multiple of S_GROUPS=4), 1 tile/ch
        ("edge_4grp",    32,  128,  32),    # 4 groups/row, G=32
        ("med_512",      128, 512, 128),    # 4 groups/row, 4 tiles/ch
        ("llm_k4096",    256, 4096, 128),   # K=4096 (kb=256 > 8b!), 1.05M weights
    ]
    if os.environ.get("LARGE") == "1":
        cases.append(("llama_4kx4k", 4096, 4096, 128))

    w_ch_all: list[list[bytes]] = [[] for _ in range(C)]
    act_all: list[bytes] = []
    exp_all: list[int] = []
    meta_rows: list[tuple[int, int, int, int, int, int, int]] = []

    for name, N, K, G in cases:
        assert N % (C * R) == 0
        W_f = rng.standard_normal((N, K)).astype(np.float32)
        x_f = rng.standard_normal(K).astype(np.float32)
        q, m, _ = quantize_w4_grouped(W_f, G)
        xq, _ = quantize_act_int8(x_f)
        y_gold = gemv_w4a8_golden(q, m, xq, G)

        act_off = len(act_all)
        w_off = len(w_ch_all[0])
        y_off = len(exp_all)

        act_beats = pack_act_512b(xq)
        act_all.extend(act_beats)

        rows_per_ch = N // C
        w_beats_per_ch = 0
        for c in range(C):
            r0 = c * rows_per_ch
            beats = pack_channel_512b(q[r0:r0 + rows_per_ch], m[r0:r0 + rows_per_ch], G)
            w_beats_per_ch = len(beats)
            w_ch_all[c].extend(beats)

        exp_all.extend(int(v) for v in y_gold)
        meta_rows.append((rows_per_ch, K // P, G // P, w_beats_per_ch, w_off, act_off, y_off))

        bpw = (w_beats_per_ch * C * 512) / (N * K)
        print(f"packed {name:12s}: N={N:4d} K={K:4d} G={G:3d}  "
              f"w_beats/ch={w_beats_per_ch:6d}  density={bpw:.3f} b/w")

    for c in range(C):
        write_hex512(out_dir / f"w_ch{c}.hex", w_ch_all[c])
    write_hex512(out_dir / "act.hex", act_all)
    with open(out_dir / "expected.hex", "w") as f:
        for v in exp_all:
            f.write(f"{v & 0xFFFFFFFFFFFFFFFF:016x}\n")
    with open(out_dir / "cases.hex", "w") as f:
        for row in meta_rows:
            for val in row:
                f.write(f"{val:08x}\n")

    with open(out_dir / "params.svh", "w") as f:
        f.write(f"localparam int N_CASES     = {len(meta_rows)};\n")
        f.write(f"localparam int W_MEM_BEATS = {len(w_ch_all[0])};\n")
        f.write(f"localparam int ACT_BEATS   = {len(act_all)};\n")
        f.write(f"localparam int EXP_ROWS    = {len(exp_all)};\n")


if __name__ == "__main__":
    main()
