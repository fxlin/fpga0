#!/usr/bin/env python3
"""Pack a complete Transformer SwiGLU MLP block + Self-Attention program for npu_vpu_core.

Generates:
  - HBM[0] weight image (packed W4A8 Gate/Up/Down + W8A8 K/V^T)
  - HBM[1] initial I/O image (hidden state X Q7.8, RMSNorm gamma, Attention Q int8)
  - Command sequence (12 commands for SwiGLU MLP + 5 commands for W8A8 Attention)
  - Bit-exact golden expected outputs for both MLP and Attention (and float32 cosine similarity)

Every intermediate tensor between LOAD and STORE lives strictly inside on-chip URAM scratchpads
(zero m_axi_io transactions during compute, verified by tb_mlp_block.sv assertions!).
"""
from __future__ import annotations

import os
import struct
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "labs" / "lab20_mxu"))

from common.quant import SCALE_SHIFT, gemv_w4a8_golden, quantize_w4_grouped
from pack_gemm import (
    golden_gemm_w8a8,
    pack_act_tile_major_512b,
    pack_weights_w4a8_512b,
    pack_weights_w8a8_512b,
)
from vpu_golden import (
    OP_ADD,
    OP_DEQUANT_REQ,
    OP_RMSNORM,
    OP_SOFTMAX,
    OP_SWIGLU,
    Q78_ONE,
    clip_i16,
    emit_rom_sv,
    float_scale_to_mul_shift,
    vpu_add_golden,
    vpu_dequant_req_golden,
    vpu_rmsnorm_golden,
    vpu_softmax_golden,
    vpu_swiglu_golden,
)

CMD_NOP            = 0
CMD_DMA_LOAD_OUT   = 1
CMD_DMA_LOAD_GAMMA = 2
CMD_DMA_STORE_OUT  = 3
CMD_DMA_LOAD_ACT   = 4
CMD_MXU_GEMM       = 5
CMD_VPU_OP         = 6
CMD_LOAD_CMDS      = 7
CMD_RUN_SEQ        = 8


def pack_cmd_descriptors_512b(cmds: list[tuple]) -> list[bytes]:
    """Pack 256-bit (32 B) command descriptors, 2 per 512-bit HBM beat."""
    raw = bytearray()
    for c in cmds:
        cw0, cw1, cw2, cw3, cw4, cw5, io_off, w_off = c[:8]
        raw.extend(struct.pack("<8I", cw0, cw1, cw2, cw3, cw4, cw5, io_off, w_off))
    if len(raw) % 64:
        raw.extend(b"\x00" * (64 - len(raw) % 64))
    return [bytes(raw[i:i + 64]) for i in range(0, len(raw), 64)]


def pack_out_tile_major_512b(arr: np.ndarray, N: int) -> list[bytes]:
    """Pack (T, D) int64 into tile-major (D/N, T, N) 512-bit beats (padded to 64B)."""
    T, D = arr.shape
    d_tiles = D // N
    flat = arr.astype(np.int64).reshape(T, d_tiles, N).transpose(1, 0, 2).reshape(-1)
    pad = (-flat.size) % 8
    if pad:
        flat = np.concatenate([flat, np.zeros(pad, dtype=np.int64)])
    raw = flat.tobytes()
    return [raw[i:i + 64] for i in range(0, len(raw), 64)]


def pack_gamma_512b(gam: np.ndarray, N: int) -> list[bytes]:
    """Pack (D,) int16 into 512-bit beats (padded to 64B)."""
    flat = gam.astype(np.int16).reshape(-1)
    pad = (-flat.size) % 32
    if pad:
        flat = np.concatenate([flat, np.zeros(pad, dtype=np.int16)])
    raw = flat.tobytes()
    return [raw[i:i + 64] for i in range(0, len(raw), 64)]


def make_cmd(
    cmd_type: int,
    sub_op: int = 0,
    flags: int = 0,
    T: int = 0,
    w1_lo: int = 0,
    w1_hi: int = 0,
    w2_lo: int = 0,
    rshift: int = 0,
    in0: int = 0,
    in1: int = 0,
    dst: int = 0,
    act: int = 0,
    w5: int = 0,
    io_beat_off: int = 0,
    w_beat_off: int = 0,
    expect_no_io: int = 0,
) -> list[int]:
    cw0 = (cmd_type & 0xF) | ((sub_op & 0xF) << 4) | ((flags & 0xF) << 8) | ((T & 0xFFFF) << 12)
    cw1 = (w1_lo & 0xFFFF) | ((w1_hi & 0xFFFF) << 16)
    cw2 = (w2_lo & 0xFFFF) | ((rshift & 0x3F) << 16)
    cw3 = (in0 & 0xFFFF) | ((in1 & 0xFFFF) << 16)
    cw4 = (dst & 0xFFFF) | ((act & 0xFFFF) << 16)
    cw5 = w5 & 0xFFFFFFFF
    return [cw0, cw1, cw2, cw3, cw4, cw5, io_beat_off, w_beat_off, expect_no_io, 0]


def _cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    af, bf = a.astype(np.float64).ravel(), b.astype(np.float64).ravel()
    return float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf) + 1e-12))


def build_program(N: int, T: int, D: int, D_ff: int, G: int, L_attn: int, d_head: int):
    rng = np.random.default_rng(1234)

    # =========================================================================
    # Workload A: Full W4A8 Transformer SwiGLU MLP Block
    #   RMSNorm -> Gate(W4A8) -> Deq -> Up(W4A8) -> Deq -> SwiGLU+Req -> Down(W4A8) -> Deq -> Add
    # =========================================================================
    x_f = rng.normal(0.0, 1.5, size=(T, D)).astype(np.float32)
    gam_f = rng.uniform(0.6, 1.4, size=(D,)).astype(np.float32)
    W_gate = rng.normal(0.0, 0.25, size=(D_ff, D)).astype(np.float32)
    W_up   = rng.normal(0.0, 0.25, size=(D_ff, D)).astype(np.float32)
    W_down = rng.normal(0.0, 0.25, size=(D, D_ff)).astype(np.float32)

    # Float32 reference
    rms_f = (x_f / np.sqrt(np.mean(x_f**2, axis=-1, keepdims=True) + 1e-5)) * gam_f
    g_f = rms_f @ W_gate.T
    u_f = rms_f @ W_up.T
    mid_f = (g_f / (1.0 + np.exp(-g_f))) * u_f
    mlp_ref_f = x_f + mid_f @ W_down.T

    # Fixed-point / hardware golden
    x_q78 = clip_i16(np.rint(x_f * Q78_ONE))
    gam_q78 = clip_i16(np.rint(gam_f * Q78_ONE))
    inv_d = int(round(65536.0 / D))

    qg, mg, Sg = quantize_w4_grouped(W_gate, G)
    qu, mu, Su = quantize_w4_grouped(W_up, G)
    qd, md, Sd = quantize_w4_grouped(W_down, G)
    mg_q, sg_q = float_scale_to_mul_shift(Sg / (127.0 * (1 << SCALE_SHIFT)))
    mu_q, su_q = float_scale_to_mul_shift(Su / (127.0 * (1 << SCALE_SHIFT)))
    md_q, sd_q = float_scale_to_mul_shift(Sd / (127.0 * (1 << SCALE_SHIFT)))

    rms_q78, rms_xq, rms_amax = vpu_rmsnorm_golden(x_q78, gam_q78, inv_d_q16=inv_d, eps_q=1, do_requant=True)
    gate_i48 = np.stack([gemv_w4a8_golden(qg, mg, rms_xq[t], G) for t in range(T)])
    up_i48   = np.stack([gemv_w4a8_golden(qu, mu, rms_xq[t], G) for t in range(T)])
    gate_q78, _, _ = vpu_dequant_req_golden(gate_i48, mg_q, sg_q, do_requant=False, tok_amax=rms_amax)
    up_q78,   _, _ = vpu_dequant_req_golden(up_i48,   mu_q, su_q, do_requant=False, tok_amax=rms_amax)
    mid_q78, mid_xq, mid_amax = vpu_swiglu_golden(gate_q78, up_q78, do_requant=True)
    down_i48 = np.stack([gemv_w4a8_golden(qd, md, mid_xq[t], G) for t in range(T)])
    down_q78, _, _ = vpu_dequant_req_golden(down_i48, md_q, sd_q, do_requant=False, tok_amax=mid_amax)
    mlp_out_q78, _, _ = vpu_add_golden(x_q78, down_q78, do_requant=False)

    # =========================================================================
    # Workload B: Full W8A8 Self-Attention Block (Q @ K^T -> Causal Softmax -> P @ V)
    # =========================================================================
    Q_i8 = rng.integers(-40, 41, size=(T, d_head), dtype=np.int8)
    K_i8 = rng.integers(-40, 41, size=(L_attn, d_head), dtype=np.int8)  # S = Q @ K^T -> (T, L_attn)
    V_i8 = rng.integers(-40, 41, size=(L_attn, d_head), dtype=np.int8)  # O = P @ V = P @ (V^T)^T
    VT_i8 = np.ascontiguousarray(V_i8.T)                                # (d_head, L_attn)

    S_i48 = golden_gemm_w8a8(K_i8, Q_i8)
    sm_mul, sm_rsh = float_scale_to_mul_shift(Q78_ONE / (40.0 * 40.0 * np.sqrt(d_head)))
    _, P_i8 = vpu_softmax_golden(S_i48, sm_mul, sm_rsh, causal=True, pos_offset=0)
    O_i48 = golden_gemm_w8a8(VT_i8, P_i8)

    # =========================================================================
    # Pack HBM[0] weights and HBM[1] I/O buffers + static URAM slot allocation
    # =========================================================================
    w_beats_all: list[bytes] = []
    def append_w(beats: list[bytes]) -> tuple[int, int]:
        off = len(w_beats_all)
        w_beats_all.extend(beats)
        return off, len(beats)

    wg_off, wg_nb = append_w(pack_weights_w4a8_512b(qg, mg, N, G))
    wu_off, wu_nb = append_w(pack_weights_w4a8_512b(qu, mu, N, G))
    wd_off, wd_nb = append_w(pack_weights_w4a8_512b(qd, md, N, G))
    wk_off, wk_nb = append_w(pack_weights_w8a8_512b(K_i8, N))
    wv_off, wv_nb = append_w(pack_weights_w8a8_512b(VT_i8, N))

    io_beats_all: list[bytes] = []
    def append_io(beats: list[bytes]) -> tuple[int, int]:
        off = len(io_beats_all)
        io_beats_all.extend(beats)
        return off, len(beats)

    x_io_off,   x_io_nb   = append_io(pack_out_tile_major_512b(x_q78, N))
    gam_io_off, gam_io_nb = append_io(pack_gamma_512b(gam_q78, N))
    q_io_off,   q_io_nb   = append_io(pack_act_tile_major_512b(Q_i8, N))
    mlp_out_io_off = len(io_beats_all)
    mlp_out_nb = len(pack_out_tile_major_512b(mlp_out_q78, N))
    io_beats_all.extend([b"\x00" * 64] * mlp_out_nb)
    attn_out_io_off = len(io_beats_all)
    attn_out_nb = len(pack_out_tile_major_512b(O_i48, N))
    io_beats_all.extend([b"\x00" * 64] * attn_out_nb)

    dt_d  = D // N
    dt_ff = D_ff // N
    gt    = G // N
    dt_h  = d_head // N
    dt_l  = L_attn // N

    # Static URAM slot map (tile-rows = d_tiles * T)
    ent_d  = dt_d  * T
    ent_ff = dt_ff * T
    ent_h  = dt_h  * T
    ent_l  = dt_l  * T

    # out_sram slots (all non-overlapping, easily fits in SRAM_DEPTH)
    S_X        = 0
    S_NORM     = S_X + ent_d
    S_GATE_RAW = S_NORM + ent_d
    S_GATE     = S_GATE_RAW + ent_ff
    S_UP_RAW   = S_GATE + ent_ff
    S_UP       = S_UP_RAW + ent_ff
    S_MID      = S_UP + ent_ff
    S_DOWN_RAW = S_MID + ent_ff
    S_DOWN     = S_DOWN_RAW + ent_d
    S_MLP_OUT  = S_DOWN + ent_d
    # Reuse slots from 0 for Attention after MLP completes!
    S_ATTN_S   = 0
    S_ATTN_EXP = S_ATTN_S + ent_l
    S_ATTN_O   = S_ATTN_EXP + ent_l

    # act_sram slots
    A_NORM   = 0
    A_MID    = A_NORM + ent_d
    A_ATTN_Q = 0
    A_ATTN_P = A_ATTN_Q + ent_h

    cmds = [
        # --- MLP Block (steps 0..11; steps 2..10 have ZERO m_axi_io traffic!) ---
        make_cmd(CMD_DMA_LOAD_OUT,   w1_lo=ent_d, w1_hi=x_io_nb,   dst=S_X,    io_beat_off=x_io_off),
        make_cmd(CMD_DMA_LOAD_GAMMA, w1_lo=dt_d,  w1_hi=gam_io_nb, in1=0,      io_beat_off=gam_io_off),
        make_cmd(CMD_VPU_OP, sub_op=OP_RMSNORM,     flags=0x1, T=T, w1_lo=dt_d,  w2_lo=inv_d,
                 in0=S_X, in1=0, dst=S_NORM, act=A_NORM, w5=1, expect_no_io=1),
        make_cmd(CMD_MXU_GEMM, sub_op=0, T=T, w1_lo=dt_d, w1_hi=dt_ff, w2_lo=gt,
                 in0=A_NORM, dst=S_GATE_RAW, w5=wg_nb, w_beat_off=wg_off, expect_no_io=1),
        make_cmd(CMD_VPU_OP, sub_op=OP_DEQUANT_REQ, flags=0x2, T=T, w1_lo=dt_ff, w2_lo=mg_q, rshift=sg_q,
                 in0=S_GATE_RAW, dst=S_GATE, expect_no_io=1),
        make_cmd(CMD_MXU_GEMM, sub_op=0, T=T, w1_lo=dt_d, w1_hi=dt_ff, w2_lo=gt,
                 in0=A_NORM, dst=S_UP_RAW, w5=wu_nb, w_beat_off=wu_off, expect_no_io=1),
        make_cmd(CMD_VPU_OP, sub_op=OP_DEQUANT_REQ, flags=0x2, T=T, w1_lo=dt_ff, w2_lo=mu_q, rshift=su_q,
                 in0=S_UP_RAW, dst=S_UP, expect_no_io=1),
        make_cmd(CMD_VPU_OP, sub_op=OP_SWIGLU,      flags=0x1, T=T, w1_lo=dt_ff,
                 in0=S_GATE, in1=S_UP, dst=S_MID, act=A_MID, expect_no_io=1),
        make_cmd(CMD_MXU_GEMM, sub_op=0, T=T, w1_lo=dt_ff, w1_hi=dt_d, w2_lo=gt,
                 in0=A_MID, dst=S_DOWN_RAW, w5=wd_nb, w_beat_off=wd_off, expect_no_io=1),
        make_cmd(CMD_VPU_OP, sub_op=OP_DEQUANT_REQ, flags=0x2, T=T, w1_lo=dt_d,  w2_lo=md_q, rshift=sd_q,
                 in0=S_DOWN_RAW, dst=S_DOWN, expect_no_io=1),
        make_cmd(CMD_VPU_OP, sub_op=OP_ADD,         flags=0x0, T=T, w1_lo=dt_d,
                 in0=S_X, in1=S_DOWN, dst=S_MLP_OUT, expect_no_io=1),
        make_cmd(CMD_DMA_STORE_OUT,  w1_lo=ent_d, w1_hi=mlp_out_nb, in0=S_MLP_OUT, io_beat_off=mlp_out_io_off),

        # --- Self-Attention Block (steps 12..16; steps 13..15 have ZERO m_axi_io traffic!) ---
        make_cmd(CMD_DMA_LOAD_ACT,   w1_lo=ent_h, w1_hi=q_io_nb, act=A_ATTN_Q, io_beat_off=q_io_off),
        make_cmd(CMD_MXU_GEMM, sub_op=1, T=T, w1_lo=dt_h, w1_hi=dt_l, w2_lo=1,
                 in0=A_ATTN_Q, dst=S_ATTN_S, w5=wk_nb, w_beat_off=wk_off, expect_no_io=1),
        make_cmd(CMD_VPU_OP, sub_op=OP_SOFTMAX, flags=0x5, T=T, w1_lo=dt_l, w2_lo=sm_mul, rshift=sm_rsh,
                 in0=S_ATTN_S, dst=S_ATTN_EXP, act=A_ATTN_P, w5=0, expect_no_io=1),
        make_cmd(CMD_MXU_GEMM, sub_op=1, T=T, w1_lo=dt_l, w1_hi=dt_h, w2_lo=1,
                 in0=A_ATTN_P, dst=S_ATTN_O, w5=wv_nb, w_beat_off=wv_off, expect_no_io=1),
        make_cmd(CMD_DMA_STORE_OUT,  w1_lo=ent_h, w1_hi=attn_out_nb, in0=S_ATTN_O, io_beat_off=attn_out_io_off),
    ]

    cmd_beats = pack_cmd_descriptors_512b(cmds)
    cmd_io_off, cmd_io_nb = append_io(cmd_beats)

    return {
        "w_beats": w_beats_all,
        "io_beats": io_beats_all,
        "cmds": cmds,
        "cmd_io_off": cmd_io_off,
        "cmd_io_nb": cmd_io_nb,
        "mlp_exp": mlp_out_q78,
        "mlp_io_off": mlp_out_io_off,
        "mlp_cos": _cos_sim(mlp_ref_f, mlp_out_q78 / Q78_ONE),
        "attn_exp": O_i48,
        "attn_io_off": attn_out_io_off,
        "max_out_slot": S_MLP_OUT + ent_d,
    }


def main() -> None:
    N = int(os.environ.get("N", "8"))
    T = int(os.environ.get("T", "8"))
    D = int(os.environ.get("D", str(max(32, 2 * N))))
    D_ff = int(os.environ.get("D_FF", str(2 * D)))
    G = int(os.environ.get("G", str(max(32, N))))
    L_attn = int(os.environ.get("L_ATTN", str(max(32, 2 * N))))
    d_head = int(os.environ.get("D_HEAD", str(max(32, 2 * N))))

    emit_rom_sv(HERE / "rtl" / "vpu_rom_tables.sv")
    prog = build_program(N, T, D, D_ff, G, L_attn, d_head)

    out_dir = HERE / "build" / "mlp_vectors"
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(out_dir / "w_mem.hex", "w") as f:
        for b in prog["w_beats"]:
            f.write(f"{int.from_bytes(b, 'little'):0128x}\n")
    with open(out_dir / "io_mem.hex", "w") as f:
        for b in prog["io_beats"]:
            f.write(f"{int.from_bytes(b, 'little'):0128x}\n")

    # Flatten expected tile-major int64 outputs
    mlp_tm = prog["mlp_exp"].reshape(T, D // N, N).transpose(1, 0, 2).reshape(-1)
    attn_tm = prog["attn_exp"].reshape(T, d_head // N, N).transpose(1, 0, 2).reshape(-1)
    with open(out_dir / "exp_mlp.hex", "w") as f:
        for v in mlp_tm.tolist():
            f.write(f"{int(v) & 0xFFFFFFFFFFFFFFFF:016x}\n")
    with open(out_dir / "exp_attn.hex", "w") as f:
        for v in attn_tm.tolist():
            f.write(f"{int(v) & 0xFFFFFFFFFFFFFFFF:016x}\n")

    meta = [
        len(prog["cmds"]),
        prog["mlp_io_off"], len(mlp_tm),
        prog["attn_io_off"], len(attn_tm),
        prog["cmd_io_off"], prog["cmd_io_nb"],
        0, 0, 0,
    ]
    for c in prog["cmds"]:
        meta.extend(c)
    with open(out_dir / "cmds.hex", "w") as f:
        for w in meta:
            f.write(f"{w & 0xFFFFFFFF:08x}\n")

    print(f"packed MLP+Attention: N={N} T={T} D={D} D_ff={D_ff} G={G} L={L_attn} d_h={d_head} "
          f"cmds={len(prog['cmds'])} w_beats={len(prog['w_beats'])} io_beats={len(prog['io_beats'])} "
          f"max_slot={prog['max_out_slot']} mlp_cos_vs_fp32={prog['mlp_cos']:.5f}")


if __name__ == "__main__":
    main()
