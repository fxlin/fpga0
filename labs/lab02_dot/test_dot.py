"""Lab 2 testbench: a valid/ready driver, a monitor, random stalls on both sides, and a throughput check."""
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

from common.quant import pack_lanes

P = int(os.getenv("LANES", "8"))


async def reset(dut):
    Clock(dut.clk, 10, unit="ns").start()
    dut.rst.value = 1
    dut.in_valid.value = 0
    dut.in_last.value = 0
    dut.in_a.value = 0
    dut.in_b.value = 0
    dut.out_ready.value = 0
    await ClockCycles(dut.clk, 3)
    dut.rst.value = 0


async def drive(dut, beats, valid_prob):
    """Send (a_word, b_word, last) beats. A beat is consumed at an edge where valid && ready.

    Protocol rule: once valid goes high with a beat, it stays high (same data) until accepted.
    The producer may only *start* an idle gap between beats.
    """
    i = 0
    holding = False                             # True while a presented beat waits for ready
    while i < len(beats):
        await RisingEdge(dut.clk)
        if holding or random.random() < valid_prob:
            a, b, last = beats[i]
            dut.in_a.value, dut.in_b.value, dut.in_last.value = a, b, last
            dut.in_valid.value = 1
        else:
            dut.in_valid.value = 0
        await ReadOnly()
        holding = dut.in_valid.value == 1
        if holding and dut.in_ready.value == 1:
            i += 1                              # handshake completes at the next edge
            holding = False
    await RisingEdge(dut.clk)
    dut.in_valid.value = 0


async def monitor(dut, n_results, ready_prob, results):
    """Collect n_results outputs, randomly applying backpressure with out_ready."""
    while len(results) < n_results:
        await RisingEdge(dut.clk)
        dut.out_ready.value = int(random.random() < ready_prob)
        await ReadOnly()
        if dut.out_valid.value == 1 and dut.out_ready.value == 1:
            results.append(dut.out_data.value.to_signed())


def make_vectors(rng, n_vec, max_beats):
    vecs, beats = [], []
    for _ in range(n_vec):
        nb = int(rng.integers(1, max_beats + 1))
        a = rng.integers(-128, 128, nb * P)
        b = rng.integers(-128, 128, nb * P)
        vecs.append(int(np.dot(a, b)))
        for j in range(nb):
            sl = slice(j * P, (j + 1) * P)
            beats.append((pack_lanes(a[sl], 8), pack_lanes(b[sl], 8), int(j == nb - 1)))
    return vecs, beats


@cocotb.test()
async def random_stalls(dut):
    """Random bubbles on the input AND random backpressure on the output. Results must still be exact."""
    await reset(dut)
    rng = np.random.default_rng(2)
    want, beats = make_vectors(rng, n_vec=200, max_beats=6)
    got = []
    mon = cocotb.start_soon(monitor(dut, len(want), ready_prob=0.6, results=got))
    await drive(dut, beats, valid_prob=0.7)
    await mon
    assert got == want, f"first mismatch at {next(i for i, (g, w) in enumerate(zip(got, want)) if g != w)}"
    dut._log.info(f"P={P}: {len(want)} dot products correct under random stalls")


@cocotb.test()
async def full_throughput(dut):
    """With no stalls the engine must accept one beat every cycle."""
    await reset(dut)
    rng = np.random.default_rng(3)
    want, beats = make_vectors(rng, n_vec=64, max_beats=8)
    got = []
    mon = cocotb.start_soon(monitor(dut, len(want), ready_prob=1.0, results=got))
    await RisingEdge(dut.clk)
    t0 = get_sim_time("ns")
    await drive(dut, beats, valid_prob=1.0)
    await mon
    cycles = (get_sim_time("ns") - t0) / 10
    assert got == want
    eff = len(beats) / cycles
    dut._log.info(f"P={P}: {len(beats)} beats in {cycles:.0f} cycles -> {eff:.3f} beats/cycle "
                  f"= {eff * P:.1f} MACs/cycle")
    assert eff > 0.95


# ------------------------------------------------------------------ runner
def test_dot_runner():
    from common.sim import run
    for lanes in (4, 8, 16):
        run(lab_dir=Path(__file__).resolve().parent, toplevel="dot_stream", sources=["rtl/dot_stream.sv"],
            test_module="test_dot", parameters={"P": lanes}, extra_env={"LANES": str(lanes)},
            build_tag=f"P{lanes}")


if __name__ == "__main__":
    test_dot_runner()
