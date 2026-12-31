#!/usr/bin/env python3
"""Lab 20b: Pack W4A8 (1x or 2x DSP-packed) and W8A8 GEMM tensors for systolic_gemm_core.

When PACK_W2=1 (default for USE_DSP=1):
  * W4A8 logical output tile width is M_LANES = 2*N (e.g., 64 outputs per 32x32 DSP array).
    Each k-slice packs M_LANES sequential 4-bit nibbles (byte c = {w[2c+1], w[2c]}), which
    maps directly to DSP column c's packed weight pair (w1, w0).
    Each quantization group starts with SCALE_BEATS = max(1, M_LANES // 32) scale beats.
  * W8A8 (op_flags[3]=1) uses N outputs per tile (byte c = w[c]), identical to Lab 20.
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

SUPPORTED_N = (4, 8, 16, 32, 64)


def pack_weights_w4a8_512b(
    q: np.ndarray, m: np.ndarray, N: int, G: int, pack_w2: int = 1
) -> list[bytes]:
    """Pack (N_out, K) int4 weights and (N_out, K/G) uint16 scales into 64-byte HBM beats."""
    assert N in SUPPORTED_N, f"N={N} must be in {SUPPORTED_N}"
    m_lanes = 2 * N if pack_w2 else N
    N_out, K = q.shape
    assert N_out % m_lanes == 0, f"N_out={N_out} must be a multiple of M_LANES={m_lanes}"
    assert K % G == 0 and G % N == 0, f"K={K}, G={G} must be multiples of N={N}"
    assert m_lanes * G >= 128, f"M_LANES*G={m_lanes*G} must be >= 128 for beat-aligned groups"

    m_tiles = N_out // m_lanes
    n_groups = K // G
    g_tiles = G // N
    scale_beats = max(1, m_lanes // 32)

    q_u4 = (q.astype(np.int16) & 0xF).astype(np.uint8)
    m_u16 = m.astype(np.uint16)
    beats: list[bytes] = []

    for mt in range(m_tiles):
        q_mt = q_u4[mt * m_lanes:(mt + 1) * m_lanes]        # (m_lanes, K)
        m_mt = m_u16[mt * m_lanes:(mt + 1) * m_lanes]       # (m_lanes, n_groups)
        for g in range(n_groups):
            # 1) Scale beat(s): scale_beats * 32 uint16s
            s_arr = np.zeros(scale_beats * 32, dtype=np.uint16)
            s_arr[:m_lanes] = m_mt[:, g]
            s_raw = s_arr.tobytes()
            for sb in range(scale_beats):
                beats.append(s_raw[sb * 64:(sb + 1) * 64])

            # 2) Weight beats for all g_tiles tiles in group g
            grp_chunks: list[bytes] = []
            for gt in range(g_tiles):
                k0 = g * G + gt * N
                q_tile = q_mt[:, k0:k0 + N]                 # (m_lanes, N)
                # Emit k_in_tile = N-1 down to 0; each row has m_lanes nibbles (col 0..m_lanes-1)
                slices = q_tile[:, ::-1].T                  # (N, m_lanes)
                lo = slices[:, 0::2]
                hi = slices[:, 1::2]
                packed = (lo | (hi << 4)).astype(np.uint8)  # (N, m_lanes/2) bytes
                grp_chunks.append(packed.tobytes())
            grp_raw = b"".join(grp_chunks)
            assert len(grp_raw) % 64 == 0
            for off in range(0, len(grp_raw), 64):
                beats.append(grp_raw[off:off + 64])
    return beats


def pack_act_tile_major_512b(X: np.ndarray, N: int) -> list[bytes]:
    """Pack (T, K) int8 activations in tile-major (K/N, T, N) order into 64-byte beats."""
    T, K = X.shape
    assert K % N == 0
    k_tiles = K // N
    flat = X.astype(np.int8).reshape(T, k_tiles, N).transpose(1, 0, 2).reshape(-1)
    pad = (-flat.size) % 64
    if pad:
        flat = np.concatenate([flat, np.zeros(pad, dtype=np.int8)])
    raw = flat.view(np.uint8).tobytes()
    return [raw[i:i + 64] for i in range(0, len(raw), 64)]


def unpack_out_tile_major(raw: bytes, T: int, N_out: int, tile_m: int) -> np.ndarray:
    """Unpack tile-major (N_out/tile_m, T, tile_m) int64 bytes back into (T, N_out) int64."""
    m_tiles = N_out // tile_m
    vals = np.frombuffer(raw, dtype=np.int64)[:T * N_out]
    return vals.reshape(m_tiles, T, tile_m).transpose(1, 0, 2).reshape(T, N_out).copy()


def pack_weights_w8a8_512b(W: np.ndarray, N: int) -> list[bytes]:
    """Pack (N_out, K) signed int8 weights for W8A8 mode (op_flags[3]=1, no scale beats)."""
    assert N in SUPPORTED_N, f"N={N} must be in {SUPPORTED_N}"
    N_out, K = W.shape
    assert N_out % N == 0 and K % N == 0
    m_tiles = N_out // N
    k_tiles = K // N
    W_u8 = W.astype(np.int8).view(np.uint8)
    chunks: list[bytes] = []
    for mt in range(m_tiles):
        w_mt = W_u8[mt * N:(mt + 1) * N]
        for kt in range(k_tiles):
            w_tile = w_mt[:, kt * N:(kt + 1) * N]
            slices = w_tile[:, ::-1].T
            chunks.append(slices.tobytes())
    raw = b"".join(chunks)
    pad = (-len(raw)) % 64
    if pad:
        raw += bytes(pad)
    return [raw[i:i + 64] for i in range(0, len(raw), 64)]


def golden_gemm_w4a8(q: np.ndarray, m: np.ndarray, X: np.ndarray, G: int) -> np.ndarray:
    """Bit-exact (T, N_out) int64 reference using common/quant.py gemv_w4a8_golden."""
    T = X.shape[0]
    N_out = q.shape[0]
    Y = np.empty((T, N_out), dtype=np.int64)
    for t in range(T):
        Y[t] = gemv_w4a8_golden(q, m, X[t], G)
    return Y


def golden_gemm_w8a8(W: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Bit-exact (T, N_out) int64 reference for W8A8 mode (Y = X @ W^T)."""
    return X.astype(np.int64) @ W.astype(np.int64).T


def write_hex512(path: Path, beats: list[bytes]) -> None:
    with open(path, "w") as f:
        for b in beats:
            f.write(f"{int.from_bytes(b, 'little'):0128x}\n")


def main() -> None:
    N = int(os.environ.get("N", "32"))
    sram_depth = int(os.environ.get("SRAM_DEPTH", "512"))
    use_dsp = int(os.environ.get("USE_DSP", "1"))
    pack_w2 = int(os.environ.get("PACK_W2", str(use_dsp)))
    support_w8 = int(os.environ.get("SUPPORT_W8", str(use_dsp)))
    assert N in SUPPORTED_N, f"N={N} must be in {SUPPORTED_N}"

    m_lanes = 2 * N if pack_w2 else N

    out_dir = HERE / "build" / "vectors"
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(2000 + N * 10 + pack_w2)

    g_min = max(32, N)
    t_g128 = min(32, max(4, sram_depth // (2 * (128 // N))))
    k_g128 = min(max(256, 4 * N), (sram_depth // t_g128) * N)
    k_g128 = (k_g128 // 128) * 128
    m_g128 = min(max(2 * m_lanes, 4 * m_lanes), (sram_depth // t_g128) * m_lanes)
    m_g128 = max(m_lanes, (m_g128 // m_lanes) * m_lanes)

    t_fast = min(2 * N + 8, sram_depth // 2)
    k_fast = max(g_min, min(2 * g_min, (sram_depth // t_fast) * N))
    k_fast = (k_fast // g_min) * g_min
    m_fast = max(2 * m_lanes, min(4 * m_lanes, (sram_depth // t_fast) * m_lanes))
    m_fast = max(m_lanes, (m_fast // m_lanes) * m_lanes)

    cases: list[tuple[str, int, int, int, int, int, int]] = [
        ("t1_corner",   1,      2 * g_min, 2 * m_lanes, g_min, 0, 0),
        ("odd_t_1tile", 7,      g_min,     m_lanes,     g_min, 0, 0),
        ("split_multi", 16,     2 * g_min, 2 * m_lanes, g_min, 1, 0),
        ("extreme_sgn", 12,     g_min,     2 * m_lanes, g_min, 0, 0),
        ("tiled_g128",  t_g128, k_g128,    m_g128,      128,   0, 0),
    ]
    if (
        k_fast >= g_min
        and m_fast >= m_lanes
        and t_fast * (k_fast // N) <= sram_depth
        and t_fast * (m_fast // m_lanes) <= sram_depth
    ):
        cases.append(("dbuf_fast", t_fast, k_fast, m_fast, g_min, 1, 0))
    if support_w8:
        t_w8 = min(2 * N + 8, sram_depth // 4)
        cases.append(("attn_w8a8", t_w8, 2 * N, 4 * N, N, 1, 1))
    if os.environ.get("LARGE") == "1" and sram_depth >= 4096:
        cases.append((
            "llm_scale", 64,
            min(1024, (sram_depth // 64) * N),
            min(2048, (sram_depth // 64) * m_lanes),
            128, 1, 0,
        ))

    w_all: list[bytes] = []
    act_all: list[bytes] = []
    exp_all: list[int] = []
    meta_rows: list[tuple[int, ...]] = []

    for name, T, K, N_out, G, split_mode, mode_w8 in cases:
        tile_m = N if mode_w8 else m_lanes
        k_tiles = K // N
        m_tiles = N_out // tile_m
        g_tiles = G // N
        assert T * k_tiles <= sram_depth, f"{name}: T*k_tiles={T*k_tiles} > SRAM_DEPTH={sram_depth}"
        assert T * m_tiles <= sram_depth, f"{name}: T*m_tiles={T*m_tiles} > SRAM_DEPTH={sram_depth}"

        if name == "extreme_sgn":
            # Worst-case signed borrow/overflow stress test: all combinations of -8/+7 x -128/+127
            X_q = np.where((np.arange(T)[:, None] + np.arange(K)[None, :]) % 2 == 0, -128, 127).astype(np.int8)
            q = np.full((N_out, K), -8, dtype=np.int8)
            q[1::2, :] = -8
            q[0::4, 1::2] = 7
            q[3::4, :] = 7
            m = np.full((N_out, K // G), 32767, dtype=np.uint16)
            Y_gold = golden_gemm_w4a8(q, m, X_q, G)
            w_beats = pack_weights_w4a8_512b(q, m, N, G, pack_w2=pack_w2)
        elif mode_w8:
            X_f = rng.standard_normal((T, K)).astype(np.float32)
            X_q = np.stack([quantize_act_int8(X_f[t])[0] for t in range(T)], axis=0)
            W_i8 = rng.integers(-128, 128, size=(N_out, K), dtype=np.int8)
            Y_gold = golden_gemm_w8a8(W_i8, X_q)
            w_beats = pack_weights_w8a8_512b(W_i8, N)
        else:
            X_f = rng.standard_normal((T, K)).astype(np.float32)
            X_q = np.stack([quantize_act_int8(X_f[t])[0] for t in range(T)], axis=0)
            W_f = rng.standard_normal((N_out, K)).astype(np.float32)
            q, m, _ = quantize_w4_grouped(W_f, G)
            Y_gold = golden_gemm_w4a8(q, m, X_q, G)
            w_beats = pack_weights_w4a8_512b(q, m, N, G, pack_w2=pack_w2)

        Y_tm = Y_gold.reshape(T, m_tiles, tile_m).transpose(1, 0, 2).reshape(-1)

        w_off = len(w_all)
        act_off = len(act_all)
        y_off = len(exp_all)

        act_beats = pack_act_tile_major_512b(X_q, N)

        w_all.extend(w_beats)
        act_all.extend(act_beats)
        exp_all.extend(int(v) for v in Y_tm)

        meta_rows.append((
            T, k_tiles, m_tiles, g_tiles, len(w_beats),
            w_off, act_off, y_off, split_mode, mode_w8,
        ))

        bpw = (len(w_beats) * 512) / (N_out * K)
        mode_s = "W8A8" if mode_w8 else f"W4G{G:<3d}"
        print(f"packed {name:12s} ({mode_s}, P2={pack_w2}): N={N:2d} M={tile_m:3d} T={T:3d} "
              f"K={K:4d} N_out={N_out:4d} w_beats={len(w_beats):5d} ({bpw:.3f} b/w) split={split_mode}")

    write_hex512(out_dir / "weights.hex", w_all)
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
        f.write(f"localparam int W_MEM_BEATS = {len(w_all)};\n")
        f.write(f"localparam int ACT_BEATS   = {len(act_all)};\n")
        f.write(f"localparam int EXP_VALS    = {len(exp_all)};\n")


if __name__ == "__main__":
    main()
