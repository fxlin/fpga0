#!/usr/bin/env python3
"""Generate deterministic hex vectors for tb/tb_vpu.sv across all 6 VPU ops + edge cases."""
from __future__ import annotations

import os
from pathlib import Path
import numpy as np

from vpu_golden import (
    OP_ADD,
    OP_DEQUANT_REQ,
    OP_RMSNORM,
    OP_ROPE,
    OP_SOFTMAX,
    OP_SWIGLU,
    Q78_ONE,
    ROPE_ONE,
    clip_i16,
    emit_rom_sv,
    float_scale_to_mul_shift,
    vpu_add_golden,
    vpu_dequant_req_golden,
    vpu_rmsnorm_golden,
    vpu_rope_golden,
    vpu_softmax_golden,
    vpu_swiglu_golden,
)

HERE = Path(__file__).resolve().parent


def pack_u48_row(vals: np.ndarray) -> str:
    """Pack N signed int64 values (48b each) into hex string (lane 0 in LSBs)."""
    N = len(vals)
    word = 0
    mask = (1 << 48) - 1
    for i, v in enumerate(vals.tolist()):
        word |= (int(v) & mask) << (48 * i)
    return f"{word:0{N * 12}x}"


def pack_u16_row(vals: np.ndarray) -> str:
    N = len(vals)
    word = 0
    for i, v in enumerate(vals.tolist()):
        word |= (int(v) & 0xFFFF) << (16 * i)
    return f"{word:0{N * 4}x}"


def pack_u8_row(vals: np.ndarray) -> str:
    N = len(vals)
    word = 0
    for i, v in enumerate(vals.tolist()):
        word |= (int(v) & 0xFF) << (8 * i)
    return f"{word:0{N * 2}x}"


def write_tile_major_out(mem: list[np.ndarray], base: int, arr: np.ndarray, N: int) -> None:
    T, D = arr.shape
    d_tiles = D // N
    for d in range(d_tiles):
        for t in range(T):
            mem[base + d * T + t] = arr[t, d * N:(d + 1) * N].astype(np.int64)


def write_tile_major_act(mem: list[np.ndarray], base: int, arr: np.ndarray, N: int) -> None:
    T, D = arr.shape
    d_tiles = D // N
    for d in range(d_tiles):
        for t in range(T):
            mem[base + d * T + t] = arr[t, d * N:(d + 1) * N].astype(np.int8)


def main() -> None:
    N = int(os.environ.get("N", "32"))
    SRAM_DEPTH = int(os.environ.get("SRAM_DEPTH", "1024"))
    GAMMA_DEPTH = int(os.environ.get("GAMMA_DEPTH", "256"))
    assert N in (4, 8, 16, 32, 64)

    emit_rom_sv(HERE / "rtl" / "vpu_rom_tables.sv")
    out_dir = HERE / "build" / "vectors"
    out_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(2026)

    # Pre-allocated SRAM images (initial contents + expected final contents per case)
    out_init = [np.zeros(N, dtype=np.int64) for _ in range(SRAM_DEPTH)]
    gam_init = [np.zeros(N, dtype=np.int64) for _ in range(GAMMA_DEPTH)]

    # Test cases: (name, op, flags, T, d_tiles, in0, in1, dst, act, gam, mul_q, rshift, aux,
    #              exp_out_arr, exp_act_arr, check_act, exp_amax)
    cases = []

    def alloc_slots():
        pass

    # --- Case 0: OP_RMSNORM (T=7 odd tokens, D=2*N, fused requant=1, includes all-zero & corner rows) ---
    T0, dt0 = 7, 2
    D0 = dt0 * N
    x0 = clip_i16(np.rint(rng.normal(0.0, 2.5, size=(T0, D0)) * Q78_ONE))
    x0[0, :] = 0          # all-zero token corner
    x0[1, :] = -32768     # extreme negative saturation corner
    x0[2, :] = 32767      # extreme positive corner
    g0 = clip_i16(np.rint(rng.uniform(0.5, 1.5, size=(D0,)) * Q78_ONE))
    inv_d0 = int(round(65536.0 / D0))
    y0, xq0, amax0 = vpu_rmsnorm_golden(x0, g0, inv_d_q16=inv_d0, eps_q=1, do_requant=True)
    write_tile_major_out(out_init, 0, x0, N)
    for d in range(dt0):
        gam_init[d] = g0[d * N:(d + 1) * N]
    cases.append(("rmsnorm_req", OP_RMSNORM, 0x1, T0, dt0, 0, 0, 32, 0, 0, inv_d0, 0, 1, y0, xq0, True, amax0))

    # --- Case 1: OP_DEQUANT_REQ with use_tok_scale=1 (uses amax0 written on-chip by Case 0!) + requant=1 ---
    T1, dt1 = T0, 2
    D1 = dt1 * N
    in1_i48 = rng.integers(-(1 << 29), (1 << 29), size=(T1, D1), dtype=np.int64)
    in1_i48[0, :] = 0
    mul1, rsh1 = float_scale_to_mul_shift(0.25 / (127.0 * 32768.0))
    y1, xq1, amax1 = vpu_dequant_req_golden(in1_i48, mul1, rsh1, do_requant=True, tok_amax=amax0)
    write_tile_major_out(out_init, 64, in1_i48, N)
    cases.append(("dequant_dyn", OP_DEQUANT_REQ, 0x3, T1, dt1, 64, 0, 96, 32, 0, mul1, rsh1, 0, y1, xq1, True, amax1))

    # --- Case 2: OP_SWIGLU (T=8, D=2*N, fused requant=1, includes +/-12 asymptotes > +/-8.0) ---
    T2, dt2 = 8, 2
    D2 = dt2 * N
    gate2 = clip_i16(np.rint(rng.uniform(-12.0, 12.0, size=(T2, D2)) * Q78_ONE))
    up2   = clip_i16(np.rint(rng.normal(0.0, 2.0, size=(T2, D2)) * Q78_ONE))
    y2, xq2, amax2 = vpu_swiglu_golden(gate2, up2, do_requant=True)
    write_tile_major_out(out_init, 128, gate2, N)
    write_tile_major_out(out_init, 160, up2, N)
    cases.append(("swiglu_req", OP_SWIGLU, 0x1, T2, dt2, 128, 160, 192, 64, 0, 0, 0, 0, y2, xq2, True, amax2))

    # --- Case 3: OP_ADD (T=8, D=2*N, saturating residual add, no requant) ---
    in3a = clip_i16(rng.integers(-28000, 28000, size=(T2, D2), dtype=np.int64))
    in3b = clip_i16(rng.integers(-28000, 28000, size=(T2, D2), dtype=np.int64))
    y3, _, amax3 = vpu_add_golden(in3a, in3b, do_requant=False)
    write_tile_major_out(out_init, 224, in3a, N)
    write_tile_major_out(out_init, 256, in3b, N)
    cases.append(("add_sat", OP_ADD, 0x0, T2, dt2, 224, 256, 288, 0, 0, 0, 0, 0, y3, None, False, amax3))

    # --- Case 4: OP_ROPE (T=6, D=2*N, per-token cos/sin in gamma_sram, requant=1) ---
    T4, dt4 = 6, 2
    D4 = dt4 * N
    x4 = clip_i16(np.rint(rng.normal(0.0, 2.0, size=(T4, D4)) * Q78_ONE))
    theta = np.linspace(0.0, 3.14, D4 // 2, dtype=np.float64)
    cs4 = np.zeros((T4, D4), dtype=np.int64)
    for t in range(T4):
        cs4[t, 0::2] = clip_i16(np.rint(np.cos((t + 1) * theta) * ROPE_ONE))
        cs4[t, 1::2] = clip_i16(np.rint(np.sin((t + 1) * theta) * ROPE_ONE))
    y4, xq4, amax4 = vpu_rope_golden(x4, cs4, do_requant=True)
    write_tile_major_out(out_init, 320, x4, N)
    gam_base4 = 16
    for t in range(T4):
        for d in range(dt4):
            gam_init[gam_base4 + t * dt4 + d] = cs4[t, d * N:(d + 1) * N]
    cases.append(("rope_pertok", OP_ROPE, 0x9, T4, dt4, 320, 0, 352, 96, gam_base4, 0, 0, 0, y4, xq4, True, amax4))

    # --- Case 5: OP_SOFTMAX (T=8, L=2*N, causal=1, pos_offset=2, static scale) ---
    T5, dt5 = 8, 2
    L5 = dt5 * N
    s5 = rng.integers(-4000, 4000, size=(T5, L5), dtype=np.int64)
    mul5, rsh5 = float_scale_to_mul_shift(1.0 / 8.0)  # Q7.8 scale = 1/8
    exp5, p5 = vpu_softmax_golden(s5, mul5, rsh5, causal=True, pos_offset=2)
    write_tile_major_out(out_init, 384, s5, N)
    cases.append(("softmax_caus", OP_SOFTMAX, 0x5, T5, dt5, 384, 0, 416, 128, 0, mul5, rsh5, 2, exp5, p5, True, None))

    # --- Case 6: OP_SOFTMAX (T=1 decode corner, L=2*N, causal=0) ---
    T6, dt6 = 1, 2
    L6 = dt6 * N
    s6 = rng.integers(-1500, 1500, size=(T6, L6), dtype=np.int64)
    exp6, p6 = vpu_softmax_golden(s6, 1, 0, causal=False, pos_offset=0)
    write_tile_major_out(out_init, 448, s6, N)
    cases.append(("softmax_t1", OP_SOFTMAX, 0x1, T6, dt6, 448, 0, 464, 160, 0, 1, 0, 0, exp6, p6, True, None))

    # Write SRAM initial images
    with open(out_dir / "out_init.hex", "w") as f:
        for row in out_init:
            f.write(pack_u48_row(row) + "\n")
    with open(out_dir / "gam_init.hex", "w") as f:
        for row in gam_init:
            f.write(pack_u16_row(row) + "\n")

    # Build expected out/act flat tables + case descriptor table (16 x 32b words per case)
    exp_out_rows: list[str] = []
    exp_act_rows: list[str] = []
    meta_words: list[int] = [len(cases)]
    for name, op, flags, T, dt, in0, in1, dst, act, gam, mul_q, rsh, aux, exp_o, exp_a, chk_a, _ in cases:
        o_off = len(exp_out_rows)
        for d in range(dt):
            for t in range(T):
                exp_out_rows.append(pack_u48_row(exp_o[t, d * N:(d + 1) * N]))
        a_off = len(exp_act_rows)
        if chk_a and exp_a is not None:
            for d in range(dt):
                for t in range(T):
                    exp_act_rows.append(pack_u8_row(exp_a[t, d * N:(d + 1) * N]))
        meta_words.extend([
            op, flags, T, dt,
            in0, in1, dst, act,
            gam, mul_q, rsh, aux,
            o_off, a_off, 1 if chk_a else 0, 0,
        ])
        print(f"packed {name:12s}: op={op} flags=0x{flags:x} T={T:2d} D={dt*N:3d} "
              f"dst={dst:3d} act={act:3d} chk_act={int(chk_a)}")

    with open(out_dir / "exp_out.hex", "w") as f:
        for s in exp_out_rows:
            f.write(s + "\n")
    with open(out_dir / "exp_act.hex", "w") as f:
        for s in exp_act_rows:
            f.write(s + "\n")
    with open(out_dir / "cases.hex", "w") as f:
        for w in meta_words:
            f.write(f"{w & 0xFFFFFFFF:08x}\n")


if __name__ == "__main__":
    main()
