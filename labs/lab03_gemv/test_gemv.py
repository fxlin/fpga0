"""Lab 3 testbench: W4A8 GEMV engine vs the bit-exact numpy golden model in common/quant.py."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root, for `common`

import os
import random

import cocotb
import numpy as np
from cocotb.clock import Clock
from cocotb.triggers import ClockCycles, ReadOnly, RisingEdge
from cocotb.utils import get_sim_time

from common.quant import (act_words, dequant_output, gemv_w4a8_golden, quantize_act_int8,
                          quantize_w4_grouped, weight_beats)

P = int(os.getenv("LANES", "16"))
MAX_K_BEATS = 16


async def reset(dut):
    Clock(dut.clk, 10, unit="ns").start()
    for sig in (dut.rst, dut.clear, dut.act_we, dut.w_valid, dut.y_ready):
        sig.value = 0
    dut.rst.value = 1
    dut.act_addr.value = 0
    dut.act_wdata.value = 0
    dut.w_data.value = 0
    dut.w_scale.value = 0
    dut.cfg_k_beats.value = 1
    dut.cfg_g_beats.value = 1
    await ClockCycles(dut.clk, 3)
    dut.rst.value = 0


async def load_job(dut, xq, K, G):
    """Configure the engine and write the activation vector into its buffer (one word per cycle)."""
    await RisingEdge(dut.clk)
    dut.clear.value = 1
    dut.cfg_k_beats.value = K // P
    dut.cfg_g_beats.value = G // P
    await RisingEdge(dut.clk)
    dut.clear.value = 0
    for addr, word in enumerate(act_words(xq, P)):    # fxl: load x to the engine's act buffer
        dut.act_we.value = 1
        dut.act_addr.value = addr
        dut.act_wdata.value = word
        await RisingEdge(dut.clk)
    dut.act_we.value = 0


async def stream_weights(dut, beats, valid_prob):
    i, holding = 0, False
    while i < len(beats):
        await RisingEdge(dut.clk)
        if holding or random.random() < valid_prob:
            dut.w_data.value, dut.w_scale.value = beats[i]
            dut.w_valid.value = 1
        else:
            dut.w_valid.value = 0
        await ReadOnly()
        holding = dut.w_valid.value == 1
        if holding and dut.w_ready.value == 1:
            i += 1
            holding = False
    await RisingEdge(dut.clk)
    dut.w_valid.value = 0


async def collect(dut, n, ready_prob, out):
    while len(out) < n:
        await RisingEdge(dut.clk)
        dut.y_ready.value = int(random.random() < ready_prob)
        await ReadOnly()
        if dut.y_valid.value == 1 and dut.y_ready.value == 1:
            out.append(dut.y_data.value.to_signed())


async def run_gemv(dut, W, x, G, valid_prob=1.0, ready_prob=1.0):
    """Quantize, run on the DUT, check bit-exactness. Returns (y_float_hw, cycles)."""
    N, K = W.shape
    q, m, S = quantize_w4_grouped(W, G)
    xq, sx = quantize_act_int8(x)
    want = gemv_w4a8_golden(q, m, xq, G)

    await load_job(dut, xq, K, G)
    got = []
    mon = cocotb.start_soon(collect(dut, N, ready_prob, got))
    t0 = get_sim_time("ns")
    await stream_weights(dut, weight_beats(q, m, P, G), valid_prob)
    await mon
    cycles = (get_sim_time("ns") - t0) / 10
    got = np.array(got, dtype=np.int64)
    bad = np.nonzero(got != want)[0]
    assert len(bad) == 0, f"row {bad[0]}: got {got[bad[0]]} want {want[bad[0]]}"
    return dequant_output(got, S, sx), cycles


@cocotb.test()
async def bit_exact_random_shapes(dut):
    """Many shapes and group sizes, with random input bubbles and output backpressure."""
    await reset(dut)
    rng = np.random.default_rng(4)
    for trial in range(12):
        K = int(rng.choice([32, 64, 128, 192, 256]))
        G = int(rng.choice([g for g in (16, 32, 64) if g % P == 0 and K % g == 0]))
        N = int(rng.integers(1, 40))
        W = rng.standard_normal((N, K)).astype(np.float32)
        x = rng.standard_normal(K).astype(np.float32)
        y_hw, _ = await run_gemv(dut, W, x, G, valid_prob=0.7, ready_prob=0.6)
        rel = np.linalg.norm(y_hw - W @ x) / np.linalg.norm(W @ x)
        dut._log.info(f"trial {trial:2d}: N={N:3d} K={K:3d} G={G:2d}  bit-exact OK, "
                      f"rel. error vs float = {rel:.3%}")


@cocotb.test()
async def throughput(dut):
    """A 256x256 GEMV with no stalls: how close to 1 beat/cycle do we get?"""
    await reset(dut)
    rng = np.random.default_rng(5)
    N = K = 256
    W = rng.standard_normal((N, K)).astype(np.float32)
    x = rng.standard_normal(K).astype(np.float32)
    _, cycles = await run_gemv(dut, W, x, G=32)
    beats = N * K // P
    dut._log.info(f"P={P}: {beats} weight beats in {cycles:.0f} cycles "
                  f"-> {beats / cycles:.1%} of peak; at 300 MHz that is "
                  f"{beats / cycles * P / 2 * 300e6 / 1e9:.2f} GB/s of int4 weights")
    assert beats / cycles > 0.98


# ------------------------------------------------------------------ runner
def test_gemv_runner():
    from common.sim import run
    for reg_prod in (1, 0):                     # both pipeline variants must be bit-exact
        run(lab_dir=Path(__file__).resolve().parent, toplevel="gemv_w4a8", sources=["rtl/gemv_w4a8.sv"],
            test_module="test_gemv", parameters={"P": P, "MAX_K_BEATS": MAX_K_BEATS, "REG_PROD": reg_prod},
            extra_env={"LANES": str(P)}, build_tag=f"regprod{reg_prod}")


if __name__ == "__main__":
    test_gemv_runner()
