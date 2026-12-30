#!/usr/bin/env python3
"""Lab 10: Pack W4A8 GEMM tensors (X, W, scales) for systolic_gemm_core (build-time N).

HBM weight+scale stream layout (512-bit little-endian beats on m_axi_w):
  For each output tile mt in 0..N_out/N - 1:
    For each quantization group g in 0..K/G - 1:
      1) SCALE_BEATS = max(1, N // 32) beat(s): uint16 m[mt*N + col, g] in bits [16*col +: 16]
      2) (N * G) // 128 dense weight beats: g_tiles = G // N consecutive N x N int4 tiles.
         Each tile emits N slices for k_in_tile = N-1 down to 0 (systolic top-down shift order),
         each slice = 4*N bits with col c in bits [4*c +: 4], packed LSB-first into 512b beats.

Activation staging layout (512-bit beats on m_axi_io -> act_sram):
  Tile-major (k_tiles, T, N) signed int8, padded at the end to a 64-byte beat boundary.

Output staging layout (512-bit beats from out_sram -> m_axi_io):
  Tile-major (m_tiles, T, N) signed int64 (sign-extended int48), matching gemv_w4a8_golden.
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


def pack_weights_w4a8_512b(q: np.ndarray, m: np.ndarray, N: int, G: int) -> list[bytes]:
    """Pack (N_out, K) int4 weights and (N_out, K/G) uint16 scales into 64-byte HBM beats."""
    assert N in SUPPORTED_N, f"N={N} must be in {SUPPORTED_N}"
    N_out, K = q.shape
    assert N_out % N == 0, f"N_out={N_out} must be a multiple of N={N}"
    assert K % G == 0 and G % N == 0, f"K={K}, G={G} must be multiples of N={N}"
    assert N * G >= 128, f"N*G={N*G} must be >= 128 for beat-aligned groups"

    m_tiles = N_out // N
    n_groups = K // G
    g_tiles = G // N
    scale_beats = 2 if N == 64 else 1

    q_u4 = (q.astype(np.int16) & 0xF).astype(np.uint8)
    m_u16 = m.astype(np.uint16)
    beats: list[bytes] = []

    for mt in range(m_tiles):
        q_mt = q_mt_all = q_u4[mt * N:(mt + 1) * N]       # (N, K)
        m_mt = m_u16[mt * N:(mt + 1) * N]                  # (N, n_groups)
        _ = q_mt_all
        for g in range(n_groups):
            # 1) Scale beat(s): SCALE_BEATS * 32 uint16s
            s_arr = np.zeros(scale_beats * 32, dtype=np.uint16)
            s_arr[:N] = m_mt[:, g]
            s_raw = s_arr.tobytes()
            for sb in range(scale_beats):
                beats.append(s_raw[sb * 64:(sb + 1) * 64])

            # 2) Weight beats for all g_tiles tiles in group g
            grp_chunks: list[bytes] = []
            for gt in range(g_tiles):
                k0 = g * G + gt * N
                q_tile = q_mt[:, k0:k0 + N]                # (N, N): [col, k_in_tile]
                # Emit k_in_tile = N-1 down to 0; each row is N nibbles (col 0..N-1)
                slices = q_tile[:, ::-1].T                 # (N, N)
                lo = slices[:, 0::2]
                hi = slices[:, 1::2]
                packed = (lo | (hi << 4)).astype(np.uint8) # (N, N/2) bytes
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


def unpack_out_tile_major(raw: bytes, T: int, N_out: int, N: int) -> np.ndarray:
    """Unpack tile-major (N_out/N, T, N) int64 bytes back into (T, N_out) int64."""
    m_tiles = N_out // N
    vals = np.frombuffer(raw, dtype=np.int64)[:T * N_out]
    return vals.reshape(m_tiles, T, N).transpose(1, 0, 2).reshape(T, N_out).copy()


def pack_weights_w8a8_512b(W: np.ndarray, N: int) -> list[bytes]:
    """Pack (N_out, K) signed int8 weights for W8A8 mode (op_flags[3]=1, no scale beats).

    Emits tiles in (m_tiles, k_tiles) order; within each N x N tile, emits k = N-1 down to 0
    (each slice = N signed int8 bytes) densely packed into 64-byte beats (padded at the very end).
    """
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
            w_tile = w_mt[:, kt * N:(kt + 1) * N]          # (N, N): [col, k_in_tile]
            slices = w_tile[:, ::-1].T                     # (N, N): k = N-1..0, col = 0..N-1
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
    support_w8 = int(os.environ.get("USE_DSP", "0"))
    assert N in SUPPORTED_N, f"N={N} must be in {SUPPORTED_N}"

    out_dir = HERE / "build" / "vectors"
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(1000 + N)

    g_min = max(32, N)
    # Build diverse test cases guaranteed to fit inside sram_depth for every N in {4,8,16,32,64}:
    #   (name, T, K, N_out, G, split_mode, mode_w8)
    #   split_mode=0 -> single call op_flags=0x7 (LOAD_ACT|COMPUTE|STORE_OUT)
    #   split_mode=1 -> 3 calls: 0x1 (LOAD_ACT), 0x2 (pure SRAM COMPUTE), 0x4 (STORE_OUT)
    t_g128 = min(32, max(4, sram_depth // (2 * (128 // N))))
    k_g128 = min(max(256, 4 * N), (sram_depth // t_g128) * N)
    k_g128 = (k_g128 // 128) * 128
    m_g128 = min(max(64, 4 * N), (sram_depth // t_g128) * N)
    m_g128 = (m_g128 // N) * N

    # Fast-path zero-bubble double-buffered case: T = 2*N + 8 (fits in sram_depth for 2+ tiles)
    t_fast = min(2 * N + 8, sram_depth // 2)
    k_fast = max(g_min, min(2 * g_min, (sram_depth // t_fast) * N))
    k_fast = (k_fast // g_min) * g_min
    m_fast = max(2 * N, min(4 * N, (sram_depth // t_fast) * N))
    m_fast = (m_fast // N) * N

    cases: list[tuple[str, int, int, int, int, int, int]] = [
        ("t1_corner",     1,      2 * g_min,  2 * N,  g_min, 0, 0),
        ("odd_t_1tile",   7,      g_min,      N,      g_min, 0, 0),
        ("split_multi",   16,     2 * g_min,  2 * N,  g_min, 1, 0),
        ("tiled_g128",    t_g128, k_g128,     m_g128, 128,   0, 0),
    ]
    if k_fast >= g_min and m_fast >= N and t_fast * (k_fast // N) <= sram_depth and t_fast * (m_fast // N) <= sram_depth:
        cases.append(("dbuf_fast", t_fast, k_fast, m_fast, g_min, 1, 0))
    if support_w8:
        t_w8 = min(2 * N + 8, sram_depth // 4)
        cases.append(("attn_w8a8", t_w8, 2 * N, 4 * N, N, 1, 1))
    if os.environ.get("LARGE") == "1" and sram_depth >= 4096:
        cases.append(("llm_scale", 64, min(1024, (sram_depth // 64) * N),
                      min(1024, (sram_depth // 64) * N), 128, 1, 0))

    w_all: list[bytes] = []
    act_all: list[bytes] = []
    exp_all: list[int] = []
    meta_rows: list[tuple[int, ...]] = []

    for name, T, K, N_out, G, split_mode, mode_w8 in cases:
        k_tiles = K // N
        m_tiles = N_out // N
        g_tiles = G // N
        assert T * k_tiles <= sram_depth, f"{name}: T*k_tiles={T*k_tiles} > SRAM_DEPTH={sram_depth}"
        assert T * m_tiles <= sram_depth, f"{name}: T*m_tiles={T*m_tiles} > SRAM_DEPTH={sram_depth}"

        X_f = rng.standard_normal((T, K)).astype(np.float32)
        X_q = np.stack([quantize_act_int8(X_f[t])[0] for t in range(T)], axis=0)

        if mode_w8:
            W_i8 = rng.integers(-128, 128, size=(N_out, K), dtype=np.int8)
            Y_gold = golden_gemm_w8a8(W_i8, X_q)
            w_beats = pack_weights_w8a8_512b(W_i8, N)
        else:
            W_f = rng.standard_normal((N_out, K)).astype(np.float32)
            q, m, _ = quantize_w4_grouped(W_f, G)
            Y_gold = golden_gemm_w4a8(q, m, X_q, G)
            w_beats = pack_weights_w4a8_512b(q, m, N, G)

        # Store expected outputs in tile-major (m_tiles, T, N) order matching out_sram -> m_axi_io
        Y_tm = Y_gold.reshape(T, m_tiles, N).transpose(1, 0, 2).reshape(-1)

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
        print(f"packed {name:12s} ({mode_s}): N={N:2d} T={T:3d} K={K:4d} N_out={N_out:4d} "
              f"w_beats={len(w_beats):5d} ({bpw:.3f} b/w) split={split_mode}")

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
