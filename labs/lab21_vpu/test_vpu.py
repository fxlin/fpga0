"""Lab 21 cocotb testbench: verifies standalone vpu_core (all 6 ops) against vpu_golden.py."""
from __future__ import annotations

import os
from pathlib import Path
import numpy as np
import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge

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

N = int(os.environ.get("VPU_N", "8"))
SRAM_DEPTH = 256
GAMMA_DEPTH = 64


def pack_lanes(vals: np.ndarray, bits: int) -> int:
    w = 0
    mask = (1 << bits) - 1
    for i, v in enumerate(vals.tolist()):
        w |= (int(v) & mask) << (bits * i)
    return w


def unpack_signed(word: int, n: int, bits: int) -> np.ndarray:
    mask = (1 << bits) - 1
    sign = 1 << (bits - 1)
    out = np.zeros(n, dtype=np.int64)
    for i in range(n):
        v = (word >> (bits * i)) & mask
        out[i] = v - (1 << bits) if (v & sign) else v
    return out


class SramModel:
    """2-cycle OREG synchronous SRAM model for cocotb."""
    def __init__(self, dut):
        self.dut = dut
        self.out_mem = [0] * SRAM_DEPTH
        self.act_mem = [0] * SRAM_DEPTH
        self.gam_mem = [0] * GAMMA_DEPTH
        self._out_raw = 0
        self._gam_raw = 0

    async def run(self):
        while True:
            await RisingEdge(self.dut.clk)
            if int(self.dut.out_we.value):
                self.out_mem[int(self.dut.out_waddr.value)] = int(self.dut.out_wdata.value)
            if int(self.dut.act_we.value):
                self.act_mem[int(self.dut.act_waddr.value)] = int(self.dut.act_wdata.value)
            next_out_raw = self.out_mem[int(self.dut.out_raddr.value)]
            next_gam_raw = self.gam_mem[int(self.dut.gam_raddr.value)]
            self.dut.out_rdata.value = self._out_raw
            self.dut.gam_rdata.value = self._gam_raw
            self._out_raw = next_out_raw
            self._gam_raw = next_gam_raw


async def issue_op(dut, op, flags, T, dt, in0=0, in1=0, dst=0, act=0, gam=0, mul_q=0, rsh=0, aux=0):
    dut.cfg_op.value = op
    dut.cfg_flags.value = flags
    dut.cfg_T.value = T
    dut.cfg_d_tiles.value = dt
    dut.cfg_in0_base.value = in0
    dut.cfg_in1_base.value = in1
    dut.cfg_dst_base.value = dst
    dut.cfg_act_base.value = act
    dut.cfg_gam_base.value = gam
    dut.cfg_mul_q.value = mul_q
    dut.cfg_rshift.value = rsh
    dut.cfg_aux.value = aux
    dut.cmd_start.value = 1
    await RisingEdge(dut.clk)
    dut.cmd_start.value = 0
    for _ in range(20000):
        await RisingEdge(dut.clk)
        if int(dut.done.value):
            await RisingEdge(dut.clk)
            return
    raise AssertionError(f"VPU op={op} timed out")


@cocotb.test()
async def all_six_vpu_ops_bit_exact(dut):
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    sram = SramModel(dut)
    cocotb.start_soon(sram.run())

    dut.rst_n.value = 0
    dut.cmd_start.value = 0
    dut.tok_amax_host_we.value = 0
    dut.tok_amax_host_addr.value = 0
    dut.tok_amax_host_wdata.value = 0
    dut.out_rdata.value = 0
    dut.gam_rdata.value = 0
    for _ in range(4):
        await RisingEdge(dut.clk)
    dut.rst_n.value = 1
    await RisingEdge(dut.clk)

    rng = np.random.default_rng(7)
    T, dt = 4, 2
    D = dt * N

    # 1) RMSNorm + fused requant
    x = clip_i16(np.rint(rng.normal(0.0, 2.0, size=(T, D)) * Q78_ONE))
    g = clip_i16(np.rint(rng.uniform(0.5, 1.5, size=(D,)) * Q78_ONE))
    inv_d = int(round(65536.0 / D))
    y_rms, xq_rms, amax_rms = vpu_rmsnorm_golden(x, g, inv_d_q16=inv_d, eps_q=1, do_requant=True)
    for d in range(dt):
        sram.gam_mem[d] = pack_lanes(g[d*N:(d+1)*N], 16)
        for t in range(T):
            sram.out_mem[d*T + t] = pack_lanes(x[t, d*N:(d+1)*N], 48)
    await issue_op(dut, OP_RMSNORM, 0x1, T, dt, in0=0, dst=16, act=0, gam=0, mul_q=inv_d, aux=1)
    for d in range(dt):
        for t in range(T):
            assert np.array_equal(unpack_signed(sram.out_mem[16 + d*T + t], N, 48), y_rms[t, d*N:(d+1)*N])
            assert np.array_equal(unpack_signed(sram.act_mem[d*T + t], N, 8), xq_rms[t, d*N:(d+1)*N])

    # 2) Dequant using on-chip tok_amax from step 1
    in_i48 = rng.integers(-(1 << 28), (1 << 28), size=(T, D), dtype=np.int64)
    mul_q, rsh = float_scale_to_mul_shift(0.25 / (127.0 * 32768.0))
    y_dq, xq_dq, _ = vpu_dequant_req_golden(in_i48, mul_q, rsh, do_requant=True, tok_amax=amax_rms)
    for d in range(dt):
        for t in range(T):
            sram.out_mem[32 + d*T + t] = pack_lanes(in_i48[t, d*N:(d+1)*N], 48)
    await issue_op(dut, OP_DEQUANT_REQ, 0x3, T, dt, in0=32, dst=48, act=16, mul_q=mul_q, rsh=rsh)
    for d in range(dt):
        for t in range(T):
            assert np.array_equal(unpack_signed(sram.out_mem[48 + d*T + t], N, 48), y_dq[t, d*N:(d+1)*N])
            assert np.array_equal(unpack_signed(sram.act_mem[16 + d*T + t], N, 8), xq_dq[t, d*N:(d+1)*N])

    # 3) SwiGLU + Add + RoPE + Causal Softmax
    gate = clip_i16(np.rint(rng.uniform(-10.0, 10.0, size=(T, D)) * Q78_ONE))
    up   = clip_i16(np.rint(rng.normal(0.0, 1.5, size=(T, D)) * Q78_ONE))
    y_sw, xq_sw, _ = vpu_swiglu_golden(gate, up, do_requant=True)
    y_add, _, _ = vpu_add_golden(gate, up, do_requant=False)
    for d in range(dt):
        for t in range(T):
            sram.out_mem[64 + d*T + t] = pack_lanes(gate[t, d*N:(d+1)*N], 48)
            sram.out_mem[80 + d*T + t] = pack_lanes(up[t, d*N:(d+1)*N], 48)
    await issue_op(dut, OP_SWIGLU, 0x1, T, dt, in0=64, in1=80, dst=96, act=32)
    await issue_op(dut, OP_ADD,    0x0, T, dt, in0=64, in1=80, dst=112)
    for d in range(dt):
        for t in range(T):
            assert np.array_equal(unpack_signed(sram.out_mem[96 + d*T + t], N, 48), y_sw[t, d*N:(d+1)*N])
            assert np.array_equal(unpack_signed(sram.act_mem[32 + d*T + t], N, 8), xq_sw[t, d*N:(d+1)*N])
            assert np.array_equal(unpack_signed(sram.out_mem[112 + d*T + t], N, 48), y_add[t, d*N:(d+1)*N])

    # RoPE
    theta = np.linspace(0.0, 2.0, D // 2)
    cs = np.zeros((T, D), dtype=np.int64)
    for t in range(T):
        cs[t, 0::2] = clip_i16(np.rint(np.cos((t + 1) * theta) * ROPE_ONE))
        cs[t, 1::2] = clip_i16(np.rint(np.sin((t + 1) * theta) * ROPE_ONE))
    y_rp, _, _ = vpu_rope_golden(gate, cs, do_requant=False)
    for t in range(T):
        for d in range(dt):
            sram.gam_mem[16 + t*dt + d] = pack_lanes(cs[t, d*N:(d+1)*N], 16)
    await issue_op(dut, OP_ROPE, 0x8, T, dt, in0=64, dst=128, gam=16)
    for d in range(dt):
        for t in range(T):
            assert np.array_equal(unpack_signed(sram.out_mem[128 + d*T + t], N, 48), y_rp[t, d*N:(d+1)*N])

    # Causal Softmax
    scores = rng.integers(-2000, 2000, size=(T, D), dtype=np.int64)
    exp_sm, p_sm = vpu_softmax_golden(scores, mul_q=1, rshift=0, causal=True, pos_offset=1)
    for d in range(dt):
        for t in range(T):
            sram.out_mem[144 + d*T + t] = pack_lanes(scores[t, d*N:(d+1)*N], 48)
    await issue_op(dut, OP_SOFTMAX, 0x5, T, dt, in0=144, dst=160, act=48, mul_q=1, rsh=0, aux=1)
    for d in range(dt):
        for t in range(T):
            assert np.array_equal(unpack_signed(sram.out_mem[160 + d*T + t], N, 48), exp_sm[t, d*N:(d+1)*N])
            assert np.array_equal(unpack_signed(sram.act_mem[48 + d*T + t], N, 8), p_sm[t, d*N:(d+1)*N])


def test_vpu_runner():
    from common.sim import run
    here = Path(__file__).resolve().parent
    emit_rom_sv(here / "rtl" / "vpu_rom_tables.sv")
    run(
        lab_dir=here,
        toplevel="vpu_core",
        sources=["rtl/vpu_rom_tables.sv", "rtl/vpu_luts.sv", "rtl/vpu_core.sv"],
        test_module="test_vpu",
        parameters={"N": 8, "SRAM_DEPTH": 256, "GAMMA_DEPTH": 64, "MAX_TOKENS": 32},
        extra_env={"VPU_N": "8"},
        build_tag="N8",
    )


if __name__ == "__main__":
    test_vpu_runner()
