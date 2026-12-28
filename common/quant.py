"""W4A8 quantization helpers shared by Lab 3 (GEMV engine) and Lab 5 (tiny LLM).

Numerics contract between software and hardware (this is the whole "spec"):

  Weights  W (N x K, float)  ->  q[n, k]  int4 in [-8, 7]
                                 m[n, g]  uint16 group scale mantissa, one per G weights
                                 S        float, one per tensor    (Split each group scale into an integer part and a shared float part)
           W[n, k] ~= q[n, k] * m[n, k // G] * S * 2**-SCALE_SHIFT

  Activations x (K, float)   ->  xq[k] int8 in [-127, 127],  sx float
           x[k] ~= xq[k] * sx

  Hardware computes, exactly, in integers:
           psum[n, g] = sum_{k in group g} q[n, k] * xq[k]          (int, |.| <= G * 1024)       fxl: g, group id; sum per group
           y_int[n]   = sum_g psum[n, g] * m[n, g]                  (int48 accumulator)          fxl: sum over all groups for row n

  Software turns it back into a float:
           y[n] = y_int[n] * S * 2**-SCALE_SHIFT * sx

`gemv_w4a8_golden` below is the bit-exact reference the RTL is tested against.
"""
from __future__ import annotations

import numpy as np

SCALE_SHIFT = 15          # m = round(scale / S * 2**15)  ->  m in [0, 32768]
QMIN, QMAX = -8, 7        # int4 range
XMAX = 127                # symmetric int8 range for activations


# ----------------------------------------------------------------------------- activations
def quantize_act_int8(x: np.ndarray) -> tuple[np.ndarray, float]:
    """Symmetric per-vector int8 quantization. Returns (xq int8, sx float)."""
    x = np.asarray(x, dtype=np.float32)
    amax = float(np.max(np.abs(x)))
    sx = amax / XMAX if amax > 0 else 1.0
    xq = np.clip(np.rint(x / sx), -XMAX, XMAX).astype(np.int8)
    return xq, sx


# ----------------------------------------------------------------------------- weights
def quantize_w4_grouped(W: np.ndarray, G: int) -> tuple[np.ndarray, np.ndarray, float]:
    """Symmetric int4 quantization with one scale per group of G consecutive weights in a row.

    Returns q (N, K) int8 holding values in [-8, 7], m (N, K//G) int64 scale mantissas, S float.
    """
    W = np.asarray(W, dtype=np.float32)
    N, K = W.shape
    assert K % G == 0, f"K={K} must be a multiple of the group size G={G}"
    Wg = W.reshape(N, K // G, G)
    s = np.max(np.abs(Wg), axis=-1) / QMAX                      # float scale per group
    s = np.where(s > 0, s, 1e-12)
    q = np.clip(np.rint(Wg / s[..., None]), QMIN, QMAX).astype(np.int8).reshape(N, K)
    S = float(np.max(s))                                        # per-tensor float scale
    m = np.rint(s / S * (1 << SCALE_SHIFT)).astype(np.int64)    # 0 .. 32768, fits in uint16
    assert m.max() <= 0xFFFF
    return q, m, S


def dequantize_w4(q: np.ndarray, m: np.ndarray, S: float, G: int) -> np.ndarray:
    """What the hardware effectively multiplies by (useful for error analysis)."""
    N, K = q.shape
    return (q.reshape(N, K // G, G) * (m[..., None] * S / (1 << SCALE_SHIFT))).reshape(N, K)


# ----------------------------------------------------------------------------- golden GEMV
def gemv_w4a8_golden(q: np.ndarray, m: np.ndarray, xq: np.ndarray, G: int) -> np.ndarray:
    """Bit-exact integer model of the RTL engine. Returns y_int (N,) as int64."""
    N, K = q.shape
    psum = (q.astype(np.int64).reshape(N, K // G, G) * xq.astype(np.int64).reshape(1, K // G, G)).sum(-1)
    return (psum * m).sum(-1)


def dequant_output(y_int: np.ndarray, S: float, sx: float) -> np.ndarray:
    return (y_int.astype(np.float64) * (S * sx / (1 << SCALE_SHIFT))).astype(np.float32)


# ----------------------------------------------------------------------------- bit packing
def pack_lanes(values: np.ndarray, bits: int) -> int:
    """Pack a 1-D array of signed ints into one integer, lane 0 in the least-significant bits.

    This matches SystemVerilog slicing `data[bits*p +: bits]` for lane p.
    """
    word = 0
    mask = (1 << bits) - 1
    for p, v in enumerate(values.tolist()):
        word |= (int(v) & mask) << (bits * p)
    return word


def weight_beats(q: np.ndarray, m: np.ndarray, P: int, G: int) -> list[tuple[int, int]]:
    """Turn one quantized matrix into the beat stream the engine consumes.

    Row-major: row 0's K weights, then row 1's, ... Each beat carries P int4 weights.
    The group scale rides along on the *last* beat of each group (0 on other beats),
    similar to how GGUF Q4_0 stores a scale next to every 32-weight block.
    Returns a list of (w_data, w_scale) integer pairs.
    """
    N, K = q.shape
    assert K % P == 0 and G % P == 0 and K % G == 0
    beats = []
    bpg = G // P                                  # beats per group
    for n in range(N):
        for b in range(K // P):
            w = pack_lanes(q[n, b * P:(b + 1) * P], 4)
            last_in_group = (b % bpg) == bpg - 1
            scale = int(m[n, b // bpg]) if last_in_group else 0
            beats.append((w, scale))
    return beats


def act_words(xq: np.ndarray, P: int) -> list[int]:
    """Activation vector -> list of 8P-bit words for the engine's activation buffer."""
    K = xq.shape[0]
    assert K % P == 0
    return [pack_lanes(xq[i * P:(i + 1) * P], 8) for i in range(K // P)]
