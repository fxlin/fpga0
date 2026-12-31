"""Lab 20b cocotb testbench: 2x-packed W4A8 + runtime W8A8 + PIPE_MREG systolic MXU."""
import os
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import cocotb
import numpy as np
from cocotb.clock import Clock
from cocotb.triggers import ClockCycles, ReadOnly, RisingEdge
from cocotb.utils import get_sim_time

from common.quant import pack_lanes

N = int(os.getenv("ARRAY_N", "4"))
M_LANES = 2 * N
OUT_W = 24


def unpack_signed(val: int, count: int, width: int) -> list[int]:
    mask = (1 << width) - 1
    sign = 1 << (width - 1)
    out = []
    for i in range(count):
        v = (val >> (i * width)) & mask
        if v >= sign:
            v -= 1 << width
        out.append(v)
    return out


async def reset(dut):
    Clock(dut.clk, 10, unit="ns").start()
    dut.rst.value = 1
    dut.mode_w8.value = 0
    dut.load_w.value = 0
    dut.w_in.value = 0
    dut.in_valid.value = 0
    dut.in_a.value = 0
    dut.out_ready.value = 0
    dut.in_swap.value = 0
    await ClockCycles(dut.clk, 3)
    dut.rst.value = 0


async def load_w4_packed(dut, W4: np.ndarray):
    """Load (2*N, N) int4 weight tile: byte c = {W4[2c+1, k], W4[2c, k]}."""
    for k in range(N - 1, -1, -1):
        await RisingEdge(dut.clk)
        dut.mode_w8.value = 0
        dut.load_w.value = 1
        dut.in_valid.value = 0
        word = 0
        for c in range(N):
            lo = int(W4[2 * c, k]) & 0xF
            hi = int(W4[2 * c + 1, k]) & 0xF
            word |= ((hi << 4) | lo) << (8 * c)
        dut.w_in.value = word
    await RisingEdge(dut.clk)
    dut.load_w.value = 0
    dut.w_in.value = 0


async def load_w8(dut, W8: np.ndarray):
    for k in range(N - 1, -1, -1):
        await RisingEdge(dut.clk)
        dut.mode_w8.value = 1
        dut.load_w.value = 1
        dut.in_valid.value = 0
        dut.w_in.value = pack_lanes(W8[:, k], 8)
    await RisingEdge(dut.clk)
    dut.load_w.value = 0
    dut.w_in.value = 0


async def drive_x(dut, X: np.ndarray, valid_prob: float):
    i = 0
    holding = False
    while i < len(X):
        await RisingEdge(dut.clk)
        if holding or random.random() < valid_prob:
            dut.in_a.value = pack_lanes(X[i], 8)
            dut.in_valid.value = 1
        else:
            dut.in_valid.value = 0
        await ReadOnly()
        holding = dut.in_valid.value == 1
        if holding and dut.in_ready.value == 1:
            i += 1
            holding = False
    await RisingEdge(dut.clk)
    dut.in_valid.value = 0


async def monitor_y(dut, n_tokens: int, active_m: int, ready_prob: float, results: list):
    while len(results) < n_tokens:
        await RisingEdge(dut.clk)
        dut.out_ready.value = int(random.random() < ready_prob)
        await ReadOnly()
        if dut.out_valid.value == 1 and dut.out_ready.value == 1:
            results.append(unpack_signed(int(dut.out_y.value), active_m, OUT_W))


@cocotb.test()
async def packed_w4_and_w8_random_stalls(dut):
    """Verify 2x-packed W4A8 (N x 2N) and runtime W8A8 (N x N) with stalls & signed corners."""
    await reset(dut)
    rng = np.random.default_rng(202)
    for trial, T in enumerate((1, 7, 16)):
        W4 = rng.integers(-8, 8, size=(M_LANES, N), dtype=np.int8)
        X = rng.integers(-128, 128, size=(T, N), dtype=np.int8)
        want = X.astype(np.int64) @ W4.astype(np.int64).T
        await load_w4_packed(dut, W4)
        got = []
        mon = cocotb.start_soon(monitor_y(dut, T, M_LANES, ready_prob=0.6, results=got))
        await drive_x(dut, X, valid_prob=0.7)
        await mon
        assert np.array_equal(np.array(got, dtype=np.int64), want), f"W4 trial {trial} mismatch"

    # W8A8 mode
    W8 = rng.integers(-128, 128, size=(N, N), dtype=np.int8)
    X = rng.integers(-128, 128, size=(12, N), dtype=np.int8)
    want = X.astype(np.int64) @ W8.astype(np.int64).T
    await load_w8(dut, W8)
    got = []
    mon = cocotb.start_soon(monitor_y(dut, 12, N, ready_prob=0.6, results=got))
    await drive_x(dut, X, valid_prob=0.7)
    await mon
    assert np.array_equal(np.array(got, dtype=np.int64), want), "W8A8 mismatch"


@cocotb.test()
async def packed_peak_throughput(dut):
    """Verify 2*N^2 W4A8 MACs/cycle steady-state with PIPE_MREG=1."""
    await reset(dut)
    rng = np.random.default_rng(203)
    T = 64
    W4 = rng.integers(-8, 8, size=(M_LANES, N), dtype=np.int8)
    X = rng.integers(-128, 128, size=(T, N), dtype=np.int8)
    want = X.astype(np.int64) @ W4.astype(np.int64).T
    await load_w4_packed(dut, W4)
    got = []
    mon = cocotb.start_soon(monitor_y(dut, T, M_LANES, ready_prob=1.0, results=got))
    await RisingEdge(dut.clk)
    t0 = get_sim_time("ns")
    await drive_x(dut, X, valid_prob=1.0)
    await mon
    cycles = (get_sim_time("ns") - t0) / 10
    assert np.array_equal(np.array(got, dtype=np.int64), want)
    assert T / cycles > 0.75


def test_mxu_scale_runner():
    from common.sim import run
    for n in (4, 8):
        run(
            lab_dir=Path(__file__).resolve().parent,
            toplevel="systolic_gemm",
            sources=["rtl/pe_ws.sv", "rtl/systolic_gemm.sv"],
            test_module="test_mxu_scale",
            parameters={
                "N": n, "W_BITS": 8, "OUT_W": OUT_W,
                "USE_DSP": 1, "PACK_W2": 1, "SUPPORT_W8": 1, "PIPE_MREG": 1,
            },
            extra_env={"ARRAY_N": str(n)},
            build_tag=f"N{n}_p2",
        )


if __name__ == "__main__":
    test_mxu_scale_runner()
