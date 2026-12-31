"""Lab 10 cocotb testbench: N x N weight-stationary systolic GEMM verified against numpy."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import os
import random

import cocotb
import numpy as np
from cocotb.clock import Clock
from cocotb.triggers import ClockCycles, ReadOnly, RisingEdge
from cocotb.utils import get_sim_time

from common.quant import pack_lanes

N = int(os.getenv("ARRAY_N", "4"))
ACC_W = 32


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
    dut.load_w.value = 0
    dut.w_in.value = 0
    dut.in_valid.value = 0
    dut.in_a.value = 0
    dut.out_ready.value = 0
    dut.in_swap.value = 0
    await ClockCycles(dut.clk, 3)
    dut.rst.value = 0


async def load_weights(dut, W: np.ndarray):
    """Load an (N_out=N, K=N) int8 weight tile (PyTorch/Labs 3-9 layout: row n = output neuron n).

    Shifts W^T top-down (column W[:, N-1] first, W[:, 0] last) so PE column n holds W[n, :].
    """
    for k in range(N - 1, -1, -1):
        await RisingEdge(dut.clk)
        dut.load_w.value = 1
        dut.in_valid.value = 0
        dut.w_in.value = pack_lanes(W[:, k], 8)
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


async def monitor_y(dut, n_tokens: int, ready_prob: float, results: list):
    while len(results) < n_tokens:
        await RisingEdge(dut.clk)
        dut.out_ready.value = int(random.random() < ready_prob)
        await ReadOnly()
        if dut.out_valid.value == 1 and dut.out_ready.value == 1:
            results.append(unpack_signed(int(dut.out_y.value), N, ACC_W))


@cocotb.test()
async def random_stalls_and_reload(dut):
    """Multiple random weight tiles + random stalls and backpressure match numpy bit-for-bit."""
    await reset(dut)
    rng = np.random.default_rng(10)
    for trial, T in enumerate((1, 7, 16, 24)):
        W = rng.integers(-128, 128, size=(N, N), dtype=np.int8)
        X = rng.integers(-128, 128, size=(T, N), dtype=np.int8)
        want = X.astype(np.int64) @ W.astype(np.int64).T

        await load_weights(dut, W)
        got = []
        mon = cocotb.start_soon(monitor_y(dut, T, ready_prob=0.6, results=got))
        await drive_x(dut, X, valid_prob=0.7)
        await mon
        got_arr = np.array(got, dtype=np.int64)
        assert np.array_equal(got_arr, want), f"trial {trial} mismatch:\n{got_arr}\nvs\n{want}"
    dut._log.info(f"N={N}: all random-stall & weight-reload GEMMs bit-exact")


@cocotb.test()
async def full_throughput_prefill(dut):
    """With no stalls, streaming T=64 tokens sustains ~N^2 MACs/cycle."""
    await reset(dut)
    rng = np.random.default_rng(11)
    T = 64
    W = rng.integers(-128, 128, size=(N, N), dtype=np.int8)
    X = rng.integers(-128, 128, size=(T, N), dtype=np.int8)
    want = X.astype(np.int64) @ W.astype(np.int64).T

    await load_weights(dut, W)
    got = []
    mon = cocotb.start_soon(monitor_y(dut, T, ready_prob=1.0, results=got))
    await RisingEdge(dut.clk)
    t0 = get_sim_time("ns")
    await drive_x(dut, X, valid_prob=1.0)
    await mon
    cycles = (get_sim_time("ns") - t0) / 10
    assert np.array_equal(np.array(got, dtype=np.int64), want)
    macs_per_cycle = (T * N * N) / cycles
    dut._log.info(f"N={N}: {T} tokens in {cycles:.0f} cycles -> {macs_per_cycle:.1f}/{N*N} MACs/cycle")
    assert T / cycles > 0.75


# ------------------------------------------------------------------ runner
def test_mxu_runner():
    from common.sim import run
    for n in (4, 8):
        run(
            lab_dir=Path(__file__).resolve().parent,
            toplevel="systolic_gemm",
            sources=["rtl/pe_ws.sv", "rtl/systolic_gemm.sv"],
            test_module="test_mxu",
            parameters={"N": n},
            extra_env={"ARRAY_N": str(n)},
            build_tag=f"N{n}",
        )


if __name__ == "__main__":
    test_mxu_runner()
