#!/usr/bin/env python3
"""Lab 21: Bit-exact fixed-point golden model & ROM generator for the N-lane NPU VPU.

Single source of truth between Python and rtl/vpu_core.sv + rtl/vpu_luts.sv.

Fixed-point conventions:
  - Internal VPU vector format (stored sign-extended in 48-bit out_sram lanes):
      int16 Q7.8  (1.0 = 256, range [-128.0, +127.996], step 1/256)
  - Quantized activation format (stored in 8-bit act_sram lanes):
      int8 symmetric [-127, 127] (matching common/quant.py XMAX = 127)
  - Gamma / RoPE cos-sin parameter buffer (gamma_sram, 16N bits/row):
      * RMSNorm gamma[d]: int16 Q7.8 (1.0 = 256)
      * RoPE (cos, sin) per pair i = 0..D/2-1:
          even lane 2i   holds cos in int16 Q1.14 (1.0 = 16384)
          odd  lane 2i+1 holds sin in int16 Q1.14 (1.0 = 16384)

Six VPU operations (all operate on tile-major (d_tiles, T, N) scratchpad slots):
  OP_DEQUANT_REQ = 0 : int48 -> Q7.8 dequant (mul_q, rshift) + optional dynamic int8 requant
  OP_RMSNORM     = 1 : RMSNorm(x, gamma) + optional fused dynamic int8 requant
  OP_SWIGLU      = 2 : SiLU(gate) * up + optional fused dynamic int8 requant
  OP_ADD         = 3 : residual add clip_i16(in0 + in1) + optional fused dynamic int8 requant
  OP_ROPE        = 4 : pairwise rotary embedding (cos/sin in gamma_sram) + optional int8 requant
  OP_SOFTMAX     = 5 : causal-masked scaled row softmax -> int8 P in [0, 127] into act_sram
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from common.quant import gemv_w4a8_golden, quantize_act_int8, quantize_w4_grouped, SCALE_SHIFT

OP_DEQUANT_REQ = 0
OP_RMSNORM     = 1
OP_SWIGLU      = 2
OP_ADD         = 3
OP_ROPE        = 4
OP_SOFTMAX     = 5

Q78_SHIFT  = 8
Q78_ONE    = 1 << Q78_SHIFT    # 256
ROPE_SHIFT = 14
ROPE_ONE   = 1 << ROPE_SHIFT   # 16384
XMAX       = 127


# =============================================================================
# 1. Exact hardware ROM tables (4 x 256 x 16-bit = 4 RAMB18 / shared BRAMs)
# =============================================================================
def build_silu_rom() -> np.ndarray:
    """256 x int16 Q7.8: exact Lab 04 SiLU(x) for signed int8 Q3.4 input index."""
    raw = np.arange(256, dtype=np.int64)
    x_q = np.where(raw < 128, raw, raw - 256)
    x = x_q / 16.0
    y = x / (1.0 + np.exp(-x))
    return np.clip(np.rint(y * Q78_ONE), -32768, 32767).astype(np.int64)


def build_exp_rom() -> np.ndarray:
    """256 x uint16 Q0.16: round(65535 * exp(-idx / 32.0)) for idx in 0..255 (diff in [-8, 0])."""
    idx = np.arange(256, dtype=np.float64)
    y = np.rint(65535.0 * np.exp(-idx / 32.0))
    return np.clip(y, 0, 65535).astype(np.int64)


def build_rcp_rom() -> np.ndarray:
    """256 x uint16: round(127 * 256 / (1 + idx/256)) for leading-zero-normalized reciprocal.

    For any 30-bit unsigned u >= 1 with msb = floor(log2(u)) and
      idx = ((u << (29 - msb)) >> 21) & 0xFF:
      127 / u ~= rcp_rom[idx] / 2^(msb + 8).
    """
    idx = np.arange(256, dtype=np.float64)
    y = np.rint((127.0 * 256.0) / (1.0 + idx / 256.0))
    return np.clip(y, 0, 65535).astype(np.int64)


def build_rsqrt_rom() -> np.ndarray:
    """256 x uint16: round(32768 / sqrt(m)) for even-shift-normalized rsqrt.

    idx = (parity << 7) | frac7:
      parity = 0 -> m = 1.0 * (1 + frac7/128) in [1, 2)
      parity = 1 -> m = 2.0 * (1 + frac7/128) in [2, 4)
    For mean_sq in Q14.16 (1.0 = 65536) with msb = floor(log2(mean_sq)), k = msb >> 1:
      1 / sqrt(mean_sq / 65536) ~= rsqrt_rom[idx] / 2^(k + 7).
    """
    out = np.zeros(256, dtype=np.int64)
    for idx in range(256):
        parity = (idx >> 7) & 1
        frac7 = idx & 0x7F
        m = (2.0 if parity else 1.0) * (1.0 + frac7 / 128.0)
        out[idx] = int(np.clip(round(32768.0 / math.sqrt(m)), 0, 65535))
    return out


SILU_ROM  = build_silu_rom()
EXP_ROM   = build_exp_rom()
RCP_ROM   = build_rcp_rom()
RSQRT_ROM = build_rsqrt_rom()


def write_rom_hex(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for v in arr.tolist():
            f.write(f"{int(v) & 0xFFFF:04x}\n")


def write_all_roms(out_dir: Path) -> None:
    write_rom_hex(out_dir / "silu_rom.hex",  SILU_ROM)
    write_rom_hex(out_dir / "exp_rom.hex",   EXP_ROM)
    write_rom_hex(out_dir / "rcp_rom.hex",   RCP_ROM)
    write_rom_hex(out_dir / "rsqrt_rom.hex", RSQRT_ROM)


# =============================================================================
# 2. Bit-exact scalar/vector primitives matching RTL
# =============================================================================
def rshift_round(val: np.ndarray | int, sh: int):
    """Arithmetic right shift with half-up rounding: (val + 2^(sh-1)) >> sh."""
    if sh <= 0:
        return val
    return (val + (1 << (sh - 1))) >> sh


def clip_i16(val: np.ndarray) -> np.ndarray:
    return np.clip(val, -32768, 32767).astype(np.int64)


def clip_i8(val: np.ndarray) -> np.ndarray:
    return np.clip(val, -XMAX, XMAX).astype(np.int8)


def rcp_norm_scalar(u: int) -> tuple[int, int]:
    """Exact RTL model of rcp_unit: returns (mant_u16, rshift) for 127 / u."""
    u = int(u) & 0x3FFFFFFF  # 30-bit unsigned
    if u == 0:
        return 0, 8
    msb = u.bit_length() - 1  # 0..29
    u_norm = (u << (29 - msb)) & 0x3FFFFFFF
    idx = (u_norm >> 21) & 0xFF
    return int(RCP_ROM[idx]), msb + 8


def rsqrt_norm_scalar(v: int) -> tuple[int, int]:
    """Exact RTL model of rsqrt_unit: returns (mant_u16, rshift) for 1/sqrt(v / 2^16)."""
    v = int(v) & 0xFFFFFFFF  # 32-bit unsigned
    if v == 0:
        v = 1
    msb = v.bit_length() - 1  # 0..31
    k = msb >> 1
    parity = msb & 1
    v_norm = (v << (31 - msb)) & 0xFFFFFFFF
    frac7 = (v_norm >> 24) & 0x7F
    idx = (parity << 7) | frac7
    return int(RSQRT_ROM[idx]), k + 7


def requant_q78_to_int8(y_q78: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-token symmetric dynamic int8 requantization matching vpu_core Pass 2.

    Args:
        y_q78: (T, D) int64 holding Q7.8 values in [-32768, 32767].
    Returns:
        xq:   (T, D) int8 in [-127, 127]
        amax: (T,)   uint16 per-token absmax (in Q7.8 units; real sx = amax / (256 * 127))
    """
    T, D = y_q78.shape
    xq = np.zeros((T, D), dtype=np.int8)
    amax_arr = np.zeros(T, dtype=np.int64)
    for t in range(T):
        row = y_q78[t].astype(np.int64)
        amax = int(np.max(np.abs(row))) if D > 0 else 0
        # Clamp 32768 -> 32767 to match 15-bit/16-bit unsigned absmax
        amax = min(amax, 32768)
        amax_arr[t] = amax
        if amax == 0:
            xq[t] = 0
        else:
            mant, sh = rcp_norm_scalar(amax)
            xq[t] = clip_i8(rshift_round(row * mant, sh))
    return xq, amax_arr


def silu_q78_vec(g_q78: np.ndarray) -> np.ndarray:
    """Bit-exact SiLU(g) on Q7.8 int16 with linear asymptotes outside (-8.0, +8.0)."""
    g = g_q78.astype(np.int64)
    idx = (g >> 4) & 0xFF
    lut_val = SILU_ROM[idx]
    out = np.where(g >= 2048, g, np.where(g <= -2048, 0, lut_val))
    return out.astype(np.int64)


# =============================================================================
# 3. Bit-exact golden models for all 6 VPU operations
# =============================================================================
def dyn_scale_combine(mul_q: int, rshift: int, tok_amax: int) -> tuple[int, int]:
    """Combine static weight scale (mul_q, rshift) with dynamic on-chip tok_amax[t].

    Computes exact normalized (eff_mul u16, eff_rshift) representing
      (mul_q * tok_amax) / 2^rshift
    with full 15-16 bit mantissa precision for any tok_amax in [1, 32768].
    """
    prod32 = (int(mul_q) & 0xFFFF) * (int(tok_amax) & 0xFFFF)
    if prod32 == 0:
        return 0, 0
    msb = prod32.bit_length() - 1  # 0..31
    sh_dyn = max(0, msb - 15)
    eff_mul = (prod32 >> sh_dyn) & 0xFFFF
    eff_rshift = max(0, int(rshift) - sh_dyn)
    return eff_mul, eff_rshift


def vpu_dequant_req_golden(
    in0_i48: np.ndarray,
    mul_q: int,
    rshift: int,
    do_requant: bool = True,
    tok_amax: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
    """OP_DEQUANT_REQ: scale int48 MXU output -> Q7.8 int16 (+ optional dynamic int8 requant).

    If tok_amax is provided (use_tok_scale=1), combines static (mul_q, rshift) with per-token
    on-chip tok_amax[t] automatically — closing the full dynamic quant loop with zero host sync.
    """
    T, D = in0_i48.shape
    y_q78 = np.zeros((T, D), dtype=np.int64)
    for t in range(T):
        if tok_amax is not None:
            em, es = dyn_scale_combine(mul_q, rshift, int(tok_amax[t]))
        else:
            em, es = int(mul_q), int(rshift)
        prod = in0_i48[t].astype(np.int64) * em
        y_q78[t] = clip_i16(rshift_round(prod, es))
    if do_requant:
        xq, amax = requant_q78_to_int8(y_q78)
    else:
        xq, amax = None, np.max(np.abs(y_q78), axis=1)
    return y_q78, xq, amax


def vpu_rmsnorm_golden(
    x_q78: np.ndarray,
    gamma_q78: np.ndarray,
    inv_d_q16: int | None = None,
    eps_q: int = 1,
    do_requant: bool = True,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
    """OP_RMSNORM: RMSNorm(x, gamma) in Q7.8 (+ optional fused dynamic int8 requant).

    inv_d_q16 = round(65536 / D), passed as a 16-bit parameter so RTL needs zero divider.
    """
    T, D = x_q78.shape
    if inv_d_q16 is None:
        inv_d_q16 = int(round(65536.0 / D))
    x = x_q78.astype(np.int64)
    gam = gamma_q78.astype(np.int64).reshape(1, D)
    y_q78 = np.zeros((T, D), dtype=np.int64)
    for t in range(T):
        sum_sq = int(np.sum(x[t] * x[t]))  # Q14.16 sum (<= D * 2^30)
        mean_sq = ((sum_sq * int(inv_d_q16)) >> 16) + int(eps_q)
        mean_sq = min(mean_sq, 0xFFFFFFFF)
        mant, sh = rsqrt_norm_scalar(mean_sq)
        normed = clip_i16(rshift_round(x[t] * mant, sh))
        y_q78[t] = clip_i16(rshift_round(normed * gam[0], Q78_SHIFT))
    if do_requant:
        xq, amax = requant_q78_to_int8(y_q78)
    else:
        xq, amax = None, np.max(np.abs(y_q78), axis=1)
    return y_q78, xq, amax


def vpu_swiglu_golden(
    gate_q78: np.ndarray,
    up_q78: np.ndarray,
    do_requant: bool = True,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
    """OP_SWIGLU: SiLU(gate) * up in Q7.8 (+ optional fused dynamic int8 requant)."""
    s = silu_q78_vec(gate_q78)
    y_q78 = clip_i16(rshift_round(s * up_q78.astype(np.int64), Q78_SHIFT))
    if do_requant:
        xq, amax = requant_q78_to_int8(y_q78)
    else:
        xq, amax = None, np.max(np.abs(y_q78), axis=1)
    return y_q78, xq, amax


def vpu_add_golden(
    in0_q78: np.ndarray,
    in1_q78: np.ndarray,
    do_requant: bool = False,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
    """OP_ADD: saturating Q7.8 residual addition (+ optional dynamic int8 requant)."""
    y_q78 = clip_i16(in0_q78.astype(np.int64) + in1_q78.astype(np.int64))
    if do_requant:
        xq, amax = requant_q78_to_int8(y_q78)
    else:
        xq, amax = None, np.max(np.abs(y_q78), axis=1)
    return y_q78, xq, amax


def vpu_rope_golden(
    x_q78: np.ndarray,
    cos_sin_q14: np.ndarray,
    do_requant: bool = True,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
    """OP_ROPE: pairwise rotary embedding on adjacent lanes (2i, 2i+1).

    cos_sin_q14 has shape (D,) where lane 2i = cos (Q1.14), lane 2i+1 = sin (Q1.14),
    or shape (T, D) for per-token positions (in hardware, per-token slot in gamma_sram).
    """
    T, D = x_q78.shape
    assert D % 2 == 0
    x = x_q78.astype(np.int64)
    cs = cos_sin_q14.astype(np.int64)
    if cs.ndim == 1:
        cs = np.broadcast_to(cs[None, :], (T, D))
    x_e, x_o = x[:, 0::2], x[:, 1::2]
    c, s = cs[:, 0::2], cs[:, 1::2]
    y = np.zeros((T, D), dtype=np.int64)
    y[:, 0::2] = clip_i16(rshift_round(x_e * c - x_o * s, ROPE_SHIFT))
    y[:, 1::2] = clip_i16(rshift_round(x_e * s + x_o * c, ROPE_SHIFT))
    if do_requant:
        xq, amax = requant_q78_to_int8(y)
    else:
        xq, amax = None, np.max(np.abs(y), axis=1)
    return y, xq, amax


def vpu_softmax_golden(
    scores_i48: np.ndarray,
    mul_q: int,
    rshift: int,
    causal: bool = True,
    pos_offset: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """OP_SOFTMAX: scale scores -> Q7.8, optional causal mask, exp LUT, normalize -> int8 P [0..127].

    Returns:
      exp_u16: (T, L) uint16 intermediate exp values written to out_sram[dst]
      p_i8:    (T, L) int8 quantized attention probabilities in [0, 127] written to act_sram[act_dst]
    """
    T, L = scores_i48.shape
    s_q78 = clip_i16(rshift_round(scores_i48.astype(np.int64) * int(mul_q), int(rshift)))
    exp_u16 = np.zeros((T, L), dtype=np.int64)
    p_i8 = np.zeros((T, L), dtype=np.int8)
    for t in range(T):
        row = s_q78[t].copy()
        if causal:
            for j in range(L):
                if j > t + pos_offset:
                    row[j] = -32768
        rmax = int(np.max(row))
        diff = row - rmax  # <= 0
        # Map diff in (-2048, 0] -> idx = (-diff) >> 3 in [0, 255]; diff <= -2048 -> 0
        neg_d = -diff
        idx = np.clip(neg_d >> 3, 0, 255)
        ev = np.where(diff <= -2048, 0, EXP_ROM[idx]).astype(np.int64)
        exp_u16[t] = ev
        rsum = int(np.sum(ev))
        if rsum == 0:
            p_i8[t] = 0
        else:
            mant, sh = rcp_norm_scalar(rsum)
            p_i8[t] = clip_i8(rshift_round(ev * mant, sh))
    return exp_u16, p_i8


# =============================================================================
# 4. Float-to-fixed helper for choosing (mul_q, rshift) for DEQUANT / SOFTMAX
# =============================================================================
def float_scale_to_mul_shift(scale_float: float) -> tuple[int, int]:
    """Convert positive float multiplier into (mul_q u16 in [1, 65535], rshift in [0, 48])."""
    if scale_float <= 0.0:
        return 0, 0
    # Choose rshift so mul_q sits in [16384, 32768] for maximum 15-bit precision
    exp = math.floor(math.log2(scale_float))
    rshift = max(0, min(48, 14 - exp))
    mul_q = int(round(scale_float * (1 << rshift)))
    while mul_q > 65535 and rshift > 0:
        rshift -= 1
        mul_q = int(round(scale_float * (1 << rshift)))
    mul_q = max(1, min(65535, mul_q))
    return mul_q, rshift


# =============================================================================
# 5. Self-test: float32 accuracy of all 6 VPU ops + full SwiGLU MLP & Attention
# =============================================================================
def _cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    af, bf = a.astype(np.float64).ravel(), b.astype(np.float64).ravel()
    return float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf) + 1e-12))


def self_test() -> None:
    rng = np.random.default_rng(42)
    T, D, D_ff, G = 16, 128, 256, 32

    # 1) RMSNorm vs float32
    x_f = rng.normal(0.0, 1.5, size=(T, D)).astype(np.float32)
    gam_f = rng.uniform(0.5, 1.5, size=(D,)).astype(np.float32)
    rms_ref = (x_f / np.sqrt(np.mean(x_f**2, axis=-1, keepdims=True) + 1e-5)) * gam_f
    x_q78 = clip_i16(np.rint(x_f * Q78_ONE))
    gam_q78 = clip_i16(np.rint(gam_f * Q78_ONE))
    rms_hw, rms_xq, rms_amax = vpu_rmsnorm_golden(x_q78, gam_q78, do_requant=True)
    print(f"RMSNorm    cos_sim={_cos_sim(rms_ref, rms_hw / Q78_ONE):.6f}  "
          f"requant_cos={_cos_sim(rms_ref, rms_xq * (rms_amax[:, None] / (Q78_ONE * 127.0))):.6f}")

    # 2) SwiGLU vs float32
    g_f = rng.normal(0.0, 2.0, size=(T, D_ff)).astype(np.float32)
    u_f = rng.normal(0.0, 1.5, size=(T, D_ff)).astype(np.float32)
    swi_ref = (g_f / (1.0 + np.exp(-g_f))) * u_f
    swi_hw, swi_xq, swi_amax = vpu_swiglu_golden(
        clip_i16(np.rint(g_f * Q78_ONE)), clip_i16(np.rint(u_f * Q78_ONE)), do_requant=True
    )
    print(f"SwiGLU     cos_sim={_cos_sim(swi_ref, swi_hw / Q78_ONE):.6f}  "
          f"requant_cos={_cos_sim(swi_ref, swi_xq * (swi_amax[:, None] / (Q78_ONE * 127.0))):.6f}")

    # 3) RoPE vs float32
    theta = np.linspace(0.0, 3.0, D // 2, dtype=np.float32)
    cs_f = np.zeros((T, D), dtype=np.float32)
    for t in range(T):
        cs_f[t, 0::2] = np.cos((t + 1) * theta)
        cs_f[t, 1::2] = np.sin((t + 1) * theta)
    rope_ref = np.zeros_like(x_f)
    rope_ref[:, 0::2] = x_f[:, 0::2] * cs_f[:, 0::2] - x_f[:, 1::2] * cs_f[:, 1::2]
    rope_ref[:, 1::2] = x_f[:, 0::2] * cs_f[:, 1::2] + x_f[:, 1::2] * cs_f[:, 0::2]
    rope_hw, _, _ = vpu_rope_golden(x_q78, clip_i16(np.rint(cs_f * ROPE_ONE)), do_requant=False)
    print(f"RoPE       cos_sim={_cos_sim(rope_ref, rope_hw / Q78_ONE):.6f}")

    # 4) Causal Softmax vs float32
    L = 64
    s_f = rng.normal(0.0, 2.5, size=(T, L)).astype(np.float32)
    mask = np.triu(np.ones((T, L), dtype=bool), k=1)
    s_m = np.where(mask, -1e9, s_f)
    s_m -= s_m.max(axis=-1, keepdims=True)
    p_ref = np.exp(s_m) / np.exp(s_m).sum(axis=-1, keepdims=True)
    _, p_hw = vpu_softmax_golden(clip_i16(np.rint(s_f * Q78_ONE)), mul_q=1, rshift=0, causal=True)
    print(f"Softmax    cos_sim={_cos_sim(p_ref, p_hw / 127.0):.6f}  "
          f"max_row_sum={p_hw.sum(axis=1).max()} min_row_sum={p_hw.sum(axis=1).min()}")

    # 5) End-to-end W4A8 Transformer SwiGLU MLP Block (RMSNorm -> Gate/Up -> SwiGLU -> Down + Res)
    W_gate = rng.normal(0.0, 0.25, size=(D_ff, D)).astype(np.float32)
    W_up   = rng.normal(0.0, 0.25, size=(D_ff, D)).astype(np.float32)
    W_down = rng.normal(0.0, 0.25, size=(D, D_ff)).astype(np.float32)
    # Float32 reference
    h_f = rms_ref
    g_proj_f = h_f @ W_gate.T
    u_proj_f = h_f @ W_up.T
    mid_f = (g_proj_f / (1.0 + np.exp(-g_proj_f))) * u_proj_f
    out_ref = x_f + mid_f @ W_down.T

    # Hardware fixed-point model (100% on-chip MXU W4A8 + VPU ops with static weight scales!)
    qg, mg, Sg = quantize_w4_grouped(W_gate, G)
    qu, mu, Su = quantize_w4_grouped(W_up, G)
    qd, md, Sd = quantize_w4_grouped(W_down, G)
    # Static compile-time weight scales: C = S / (127 * 2^15); hardware multiplies by on-chip amax[t]!
    mg_q, sg_q = float_scale_to_mul_shift(Sg / (127.0 * (1 << SCALE_SHIFT)))
    mu_q, su_q = float_scale_to_mul_shift(Su / (127.0 * (1 << SCALE_SHIFT)))
    md_q, sd_q = float_scale_to_mul_shift(Sd / (127.0 * (1 << SCALE_SHIFT)))

    gate_i48 = np.stack([gemv_w4a8_golden(qg, mg, rms_xq[t], G) for t in range(T)])
    up_i48   = np.stack([gemv_w4a8_golden(qu, mu, rms_xq[t], G) for t in range(T)])
    gate_q78, _, _ = vpu_dequant_req_golden(gate_i48, mg_q, sg_q, do_requant=False, tok_amax=rms_amax)
    up_q78, _, _   = vpu_dequant_req_golden(up_i48,   mu_q, su_q, do_requant=False, tok_amax=rms_amax)
    mid_q78, mid_xq, mid_amax = vpu_swiglu_golden(gate_q78, up_q78, do_requant=True)
    down_i48 = np.stack([gemv_w4a8_golden(qd, md, mid_xq[t], G) for t in range(T)])
    down_q78, _, _ = vpu_dequant_req_golden(down_i48, md_q, sd_q, do_requant=False, tok_amax=mid_amax)
    out_hw, _, _   = vpu_add_golden(x_q78, down_q78, do_requant=False)
    print(f"Full W4A8 MLP Block cos_sim={_cos_sim(out_ref, out_hw / Q78_ONE):.6f}")


def emit_rom_sv(path: Path) -> None:
    """Emit standalone SystemVerilog ROM modules (zero `include or $readmemh path issues)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tables = [
        ("vpu_silu_rom",  "signed 16-bit Q7.8 SiLU(Q3.4)",            SILU_ROM),
        ("vpu_exp_rom",   "unsigned 16-bit Q0.16 exp(-idx/32)",       EXP_ROM),
        ("vpu_rcp_rom",   "unsigned 16-bit round(127*256/(1+idx/256))", RCP_ROM),
        ("vpu_rsqrt_rom", "unsigned 16-bit round(32768/sqrt(m))",     RSQRT_ROM),
    ]
    lines = [
        "// Auto-generated by labs/lab21_vpu/vpu_golden.py — do not hand-edit.",
        "// Standalone combinational ROM modules wrapped in registered stages inside vpu_luts.sv.",
        "",
    ]
    for mod, desc, arr in tables:
        lines.append(f"// {desc}")
        lines.append(f"module {mod} (")
        lines.append("    input  logic [7:0]  idx,")
        lines.append("    output logic [15:0] dout")
        lines.append(");")
        lines.append("    always_comb begin")
        lines.append("        case (idx)")
        for i, v in enumerate(arr.tolist()):
            lines.append(f"            8'd{i:3d}: dout = 16'h{int(v) & 0xFFFF:04x};")
        lines.append("            default: dout = 16'h0000;")
        lines.append("        endcase")
        lines.append("    end")
        lines.append("endmodule")
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    write_all_roms(HERE / "build" / "roms")
    emit_rom_sv(HERE / "rtl" / "vpu_rom_tables.sv")
    print(f"Wrote 4 ROM hex files to {HERE / 'build' / 'roms'} and {HERE / 'rtl' / 'vpu_rom_tables.sv'}")
    self_test()
