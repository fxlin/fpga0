# Lab 21 · Vector Processing Unit (VPU) & On-Chip Requantization

**Goal:** close the on-chip `out_sram → act_sram` loop around [Lab 20](../lab20_mxu/README.md)'s
double-buffered `W4A8`/`W8A8` **MXU** (*Matrix Multiply Unit*) by adding a parameterized `N`-lane
fixed-point **VPU** (*Vector Processing Unit*) and an on-chip `cmd_sram` command sequencer
(Phase 1 of [PLAN-npu-roadmap.md](../../PLAN-npu-roadmap.md)). A complete **Transformer SwiGLU MLP
block** (`RMSNorm → Gate → Up → SwiGLU → Down + Residual`) and **W8A8 Causal Self-Attention**
(`Q @ K^T → Softmax → P @ V`) execute **100% inside on-chip `URAM288` scratchpads** in a single
`ap_start`, with zero intermediate HBM2 (*High Bandwidth Memory*) spills and zero host scale
round-trips.

## 1. VPU design principles

Vector ops (`RMSNorm`, `RoPE`, `SiLU`/`SwiGLU`, `Softmax`, residual `Add`, dequant/requant) are
`<1%` of LLM FLOPs, yet an $N \times N$ MXU scales compute as $N^2$ while an $N$-lane VPU scales
as $N$. That asymmetry determines when vector ops stay negligible vs. become the bottleneck:

- **Prefill MLP (`D = 4096, D_ff = 11008`):** `3` GEMMs take `~132K` cycles/token on a `32×32` MXU
  vs. `~2K` cycles/token on a `32`-lane VPU (`~1.5%`; `~3%` at `N = 64`).
- **Attention (`Q @ K^T → Softmax → P @ V`):** per score element the MXU performs $2 d_{\text{head}}$
  MACs ($\frac{2 d_{\text{head}}}{N^2}$ cyc) while a $k$-pass Softmax takes $\frac{k}{N}$ cyc,
  giving $T_{\text{softmax}} / T_{\text{attn-MXU}} \approx \frac{k \cdot N}{2 d_{\text{head}}}$. At
  $d_{\text{head}} = 128, k = 3$, Softmax is `37.5%` of MXU time at `N = 32`, `75%` at `N = 64`,
  and `150%` at `N = 128` (`2×` higher at $d_{\text{head}} = 64$).

Six principles guide the VPU architecture across Labs 21–23:

1. **Zero off-chip round-trips & zero host sync:** keep activations resident in on-chip SRAM
   between MXU projections and track dynamic per-token quantization scales (`amax_t`) on chip so
   neither intermediate tensors nor scales cross HBM2 or PCIe.
2. **Protect MXU $F_{\max}$ and area ("first, do no harm"):** the MXU delivers `99%` of useful
   compute, so the VPU must stay cheap in LUTs/DSPs (fixed-point + compact `256 × 16b` ROMs +
   leading-zero normalization instead of FP32 units) and match or exceed the MXU clock (balanced
   pipelined reduction trees, split shifters, registered DSPs).
3. **Zero-transpose layout match:** match VPU lane width (`N`) and SRAM access stride directly to
   the MXU scratchpad layout so both engines read/write `1 row/cycle` with no layout conversion.
4. **Minimize passes via fusion & online reductions:** fuse dequantization, elementwise ops, and
   `int8` requantization into single passes (`do_req`); use tiled online Softmax + running rescale
   in Lab 23 to avoid materializing `[T, L]` at long context.
5. **Overlap VPU with MXU:** hide VPU latency by running VPU ops on tile $j$ while the MXU
   computes tile $j+1$ across double-buffered SRAM slots (`SiLU(Gate)` during `Up`; Softmax during
   `P @ V`).
6. **Guard numerical boundaries against outliers:** use wide accumulators (`32–48b`) for `sum(x²)`
   and `row_sum`, subtract `row_max` before `exp`, and budget dynamic range for activation outliers
   (`Q7.8` in Lab 21; BF16 or block-floating exponents when scaling to 1B–70B models).

| Regime | Is VPU time significant? | Top design priority |
|---|---|---|
| **Prefill MLP** (`N ≤ 64`) | Small (`1.5–4%` if on-chip) | Zero HBM2/host spills, preserve MXU $F_{\max}$/area, fuse requant |
| **Prefill / Long-Context Attention** | **Yes** (`35–150%` of MXU) | Parallel `exp`, online Softmax (no `[T, L]` spill), MXU↔VPU overlap |
| **Batch-1 Decode** | Tiny (HBM2-bound on weights) | Zero host launch overhead (on-chip sequencer), no extra HBM2 traffic |

## 2. System architecture

[Lab 20](../lab20_mxu/README.md) and [Lab 20b](../lab20b_mxu_scale/README.md) (`1.457 TOPS` `1×`
packed CU; **`4.99–5.44 TOPS`** across `4×` CUs on Alveo U50) scale matrix compute to the chip's
DSP ceiling, but only emit raw `int48` products in `out_sram`. Returning those products to the host
CPU for `RMSNorm`, `SwiGLU`, `Softmax`, and `int8` requantization turns PCIe/HBM2 transfers and
per-op launches into an immediate Amdahl bottleneck.

Lab 21 is orthogonal to Lab 20b's compute scale-out: it attaches a parameterized `N`-lane VPU to
**Lab 20's single-CU `32 × 32` MXU** (`mxu_engine.sv`) over shared `URAM288` scratchpads
(`out_sram`, `act_sram`) plus a `BRAM36` parameter buffer (`gamma_sram` for `RMSNorm` $\gamma$ and
`RoPE` $\cos/\sin$). Keeping the base MXU at `1×` `32 × 32` isolates the VPU cleanly while leaving
`94.9%` LUTs and `78.4%` `DSP48E2`s free; because `vpu_core` is parameterized by `N`, the same RTL
pairs with Lab 20b's `PACK_W2 = 1` (`2N`-lane) and multi-CU arrays in Lab 23:

![Lab 21 Integrated MXU + VPU Architecture](vpu_arch.svg)

- **Shared-SRAM dataflow:** MXU writes raw `int48` results into `out_sram` slots; VPU reads those
  slots directly, writes `Q7.8` intermediates back to `out_sram`, and writes requantized `int8`
  activations into `act_sram` for the next MXU projection — zero HBM2 spills between ops.
- **Zero-transpose stride-`T` streaming:** both scratchpads use Lab 20's tile-major `(d_tiles, T, N)`
  layout (`addr = base + d * T + t`). The MXU walks **tile-outer, token-inner** (`stride = +1`)
  holding a weight tile stationary; the VPU walks **token-outer, tile-inner** (`for t: for pass:
  for d:`, `stride = +T`) so every per-token reduction (`sum_sq`, `row_max`, `row_sum`, `amax`)
  finishes one token at a time using a single scalar accumulator and scalar LUT (`rsqrt`/`rcp`),
  with zero transpose cost because `URAM288` supports `1 row/cycle` random access at any stride.
- **On-chip `cmd_sram` sequencer (`512 × 256b` = `4 BRAM36`):** each engine op (`DMA`, `MXU`,
  `VPU`) packs into a 256-bit descriptor (`{cw0..cw5, io_off_beats, w_off_beats}`, 2 per 512-bit
  HBM2 beat). The host burst-loads descriptors once (`CMD_LOAD_CMDS = 7`) and executes an entire
  MLP or Attention block in **one `ap_start`** (`CMD_RUN_SEQ = 8`, `3` cycles / `10 ns` per-op
  fetch overhead vs. `~48 µs` per-op host XRT dispatch — cutting on-chip MLP wall time by
  **`1.89–3.73×`**). Lab 22 extends this to async `DMA ∥ MXU ∥ VPU` overlap (`SYNC`), KV-cache /
  dynamic `seq_len`, a Python compiler, and full `TinyLLM` inference.

## 3. Inside the VPU

### Two-stage hardware command decode (no soft-core CPU)

`cfg_op` is a **coarse-grained CISC macro-op**: one 3-bit opcode runs an entire `(T, D)` multi-pass
tensor op over thousands of cycles, decoded in pure combinational/FSM hardware across two layers:

```text
Host / Compiler (Python: pack_mlp.py)
  └─ packs cmd_word0 = {..., T[27:12], flags[11:8], cfg_op[6:4], cmd_type=6[3:0]}
        │  (via AXI4-Lite reg 0x28 per op, OR 256b descriptors in on-chip cmd_sram)
        ▼
npu_vpu_core.sv  [Top Dispatcher / Sequencer]
  └─ decodes cmd_type[3:0] only: sees CMD_VPU_OP (6) -> pulses vpu_start
     and wires cmd_word0[6:4] straight into u_vpu.cfg_op
        │
        ▼
vpu_core.sv      [VPU Macro-Op FSM]
  └─ latches cfg_op -> op_q; expands op_q into pass modes (pmode):
     e.g., OP_RMSNORM -> PM_RMS_SUMSQ -> scalar rsqrt -> PM_RMS_APPLY (-> PM_REQUANT)
```

### Shared streaming shell + hybrid `N`-lane datapath

Internally, `vpu_core.sv` is neither 6 separate hardware engines nor a single ALU time-multiplexed
across everything. It is **one shared SIMD streaming shell wrapping a hybrid datapath** — shared
where widths and access patterns match, parallel where wide input muxes would hurt FPGA $F_{\max}$:

```text
  ┌─────────────────────────────────────────────────────────────────────┐
  │ 1. SHARED Streaming Shell (100% shared across all 6 ops)            │
  │    Token/Pass FSM · stride-T SRAM reader · 2-phase (in0/in1) buffer │
  └──────────────────────────────┬──────────────────────────────────────┘
                                 │  1 vector (N elements) / cycle
                                 ▼
  ┌─────────────────────────────────────────────────────────────────────┐
  │ 2. N-Lane Datapath (hybrid: shared heavy units + parallel branches) │
  │    SHARED:   • 48×16 dequant mult + 65b shifter (DEQUANT, SM_MAX)   │
  │              • 17×17 vector mult  + 34b shifter (RMS, SWIGLU, REQ)  │
  │    PARALLEL: • x² squarer (RMS) · 16b add (ADD) · ×γ mult (RMS E3)  │
  │              • 4× pair mults (ROPE) · SiLU ROM & Exp ROM per lane   │
  └──────────────┬───────────────────────────────────┬──────────────────┘
                 │                                   │
                 ▼                                   ▼
  ┌──────────────────────────────┐    ┌─────────────────────────────────┐
  │ 3. SHARED Writeback Mux      │    │ 4. Reductions & Scalar Units    │
  │    picks pmode output ->     │    │    • 4 balanced trees (amax is  │
  │    out_sram or act_sram      │    │      shared by 5 of 6 ops)      │
  └──────────────────────────────┘    │    • SHARED scalar units:       │
                                      │      1× rsqrt, 1× rcp (SM+REQ), │
                                      │      1× dyn_scale, tok_amax_mem │
                                      └─────────────────────────────────┘
```

| Layer | Sharing model | Details in `rtl/vpu_core.sv` |
|---|---|---|
| **Control & SRAM I/O** | **100% shared** | Single token/pass FSM, address generator, and `out_sram` / `act_sram` / `gamma_sram` ports. |
| **Scalar math & scale state** | **100% shared** | `1× vpu_rcp_unit` (shared by `SOFTMAX` and `REQUANT`), `1× vpu_rsqrt_unit`, `1× vpu_dyn_scale_unit`, `1× tok_amax_mem[256]`. |
| **Main lane mults & shifters** | **Shared across ops** | `e1m_prod34` (`17×17` + 2-stage shifter) serves `RMS_APPLY`, `SWIGLU`, `REQUANT`; `e1m_deq_lo/hi` (`48×16` + 65b shifter) serves `DEQUANT` and `SOFTMAX` Pass 0. |
| **Op-specific lane math** | **Parallel branches** | `x²` (`e1m_sq32`), `RoPE` (`4×` pair mults), `ADD` (`sum17`), `RMS × γ` (`e3m_rms_prod`), `vpu_silu_lane`, and `vpu_exp_lane` run in parallel; the writeback mux selects the active `pmode`. |
| **Reduction trees** | **Mostly parallel** | `amax` tree is shared by `DEQUANT`, `SWIGLU`, `ADD`, `ROPE`, and `RMS_APPLY`; `row_max`, `sum_sq`, and `row_sum` are separate narrow trees. |

**Why hybrid on FPGA (vs. a TPU VPU):**
- **Timing beats aggressive DSP muxing:** placing 6-way operand muxes in front of `DSP48E2`s across
  mismatched widths (`48×16` dequant vs. `17×17` vs. even/odd pair-swapped `RoPE`) adds LUT levels
  and routing congestion on the critical path. Keeping those few branches parallel costs only
  `~7N` DSPs (`+223` `DSP48E2` = `3.75%` of Alveo U50 at `N = 32`) while closing cleanly at
  **`300 MHz`**. (If DSPs ever became scarce, `sq32`, `RoPE`, and `× γ` never run in the same pass
  as `deq`/`prod34` and could fold onto `2N` shared DSPs at the cost of muxes and 1 extra pass.)
- **Macro-op FPGA VPU vs. VLIW TPU VPU:** a TPU VPU uses general-purpose VLIW SIMD FMA lanes so a
  compiler can emit arbitrary new ops without changing silicon; Lab 21's macro-op FSM trades that
  generality for tiny control overhead, zero instruction-fetch pressure, and clean FPGA timing.

## 4. Six VPU operations & fixed-point math

### Six VPU operations (`cfg_op`)

| `cfg_op` | Name | Passes / token | Function | Cosine vs. FP32 |
|---:|---|---:|---|---:|
| `0` | `OP_DEQUANT_REQ` | 1 (+1 if `do_req`) | `int48` MXU output $\times \text{eff\_mul} \gg \text{eff\_rsh} \to \text{Q7.8}$ (+ optional `int8` requant) | `0.99999+` |
| `1` | `OP_RMSNORM` | 2 (+1 if `do_req`) | Pass 0: $\sum x^2$; scalar `mean_sq` + `rsqrt`; Pass 1: $x \cdot \text{rsqrt} \cdot \gamma \to \text{Q7.8}$ | `0.999998` (`0.999964` req) |
| `2` | `OP_SWIGLU` | 1 (+1 if `do_req`) | 2-phase read (`gate` → `vpu_silu_lane`, `up` → multiply) $\to \text{Q7.8}$ | `0.999915` (`0.999793` req) |
| `3` | `OP_ADD` | 1 (+1 if `do_req`) | 2-phase read, saturating `Q7.8` residual `in0 + in1` | `1.000000` |
| `4` | `OP_ROPE` | 1 (+1 if `do_req`) | Pairwise `Q1.14` rotation $(x_e c - x_o s,\; x_e s + x_o c)$ from `gamma_sram` | `0.999999` |
| `5` | `OP_SOFTMAX` | 3 | Pass 0: scale + causal mask + `row_max`; Pass 1: `exp` + `row_sum`; Pass 2: `rcp` → `act_sram` $[0, 127]$ | `0.999954` |

End-to-end **W4A8 SwiGLU MLP block** (`RMSNorm → Gate → Up → SwiGLU → Down + Residual`) cosine
similarity against an FP32 reference: **`0.986112`** (error dominated by 4-bit weights, not VPU
fixed-point math).

### Fixed-point formats (zero FP32 units)

| Buffer / Domain | Format | Range / Resolution | Purpose |
|---|---|---|---|
| `out_sram` (MXU raw) | signed `int48` | $\pm 1.4 \times 10^{14}$ | Exact W4A8/W8A8 dot-product accumulators ([`common/quant.py`](../../common/quant.py)) |
| `out_sram` (VPU vectors) | signed `int16` **`Q7.8`** (sign-extended to `48b`) | $[-128.0, +127.996]$, step $2^{-8}$ | Inter-op activations (`RMSNorm`, `SwiGLU`, `Add`, `RoPE`, pre-softmax scores) |
| `act_sram` | symmetric signed **`int8`** | $[-127, +127]$ | MXU input activations and normalized attention weights $P \in [0, 127]$ |
| `gamma_sram` | `int16` `Q7.8` or `Q1.14` | `Q7.8` ($1.0 = 256$) / `Q1.14` ($1.0 = 16384$) | `RMSNorm` weights $\gamma$; interleaved `(cos, sin)` pairs for `RoPE` |
| `tok_amax_mem` | `256 × uint16` (`LUTRAM`) | `[0, 32768]` in `Q7.8` | On-chip per-token $\text{amax}_t = \max_d |x_{t,d}|$ saved during requantization |

### Four shared `256 × 16b` ROM tables (`vpu_rom_tables.sv` + `vpu_luts.sv`)

Nonlinearities and normalizers use four `256 × 16`-bit lookup tables (`0.5 KiB` each), paired with
**LZC** (*leading-zero count*) normalization so 256 entries cover 30–32 bits of dynamic range at
`<0.4%` error:

| Unit | Input → Output | Normalization / Method |
|---|---|---|
| `vpu_silu_lane` (`N` lanes, 1 cyc) | `Q7.8` → `Q7.8` | Exact Lab 04 `SiLU` ROM indexed by `x[11:4]` (`Q3.4`); linear asymptotes $y = x$ ($x \ge 8$) and $y = 0$ ($x \le -8$) |
| `vpu_exp_lane` (`N` lanes, 2 cyc) | `Q7.8` $\Delta \ge 0$ (`row_max − s`) → `uint16 Q0.16` | S1 clamps/registers `idx = Δ[10:3]`; S2 reads $\lfloor 65535 \cdot e^{-\text{idx}/32} \rceil$ for $\Delta \in [0, 8)$ (`0` for $\Delta \ge 8$) |
| `vpu_rcp_unit` (1 scalar, 3 cyc) | `30b` unsigned $u$ → `(mant_u16, rshift)` | LZC shifts $u$ to $[1, 2)$, indexes `rcp_rom` for $127 / u \approx \text{mant} \cdot 2^{-(\text{msb}+8)}$ |
| `vpu_rsqrt_unit` (1 scalar, 3 cyc) | `32b` unsigned $v$ → `(mant_u16, rshift)` | Even-shift LZC splits $\text{msb} = 2k + p$, indexes `rsqrt_rom` with `{p, frac7}` for $1/\sqrt{v / 2^{16}} \approx \text{mant} \cdot 2^{-(k+7)}$ |

### On-chip dynamic scale combining (zero host sync)

Whenever a VPU op runs with `do_req = 1`, its main pass tracks each token's `amax_t` on the fly,
saves `amax_t` into `tok_amax_mem[t]`, and runs a streaming requant pass:

$$q_{t,d} = \text{clip}_{[-127, 127]}\!\left(\text{round}\!\left(x_{t,d} \cdot \frac{\text{rcp\_mant}_t}{2^{\text{rcp\_rsh}_t}}\right)\right) \;\longrightarrow\; \text{act\_sram}$$

On the subsequent `MXU_GEMM` → `DEQUANT_REQ` (`use_tok_scale = 1`), the descriptor supplies only
the static weight scale `(mul_q, rshift)` representing $S_w \cdot 2^{-15} / 127$. Before streaming
each token `t`, `vpu_dyn_scale_unit` multiplies `mul_q * tok_amax_mem[t]` on chip and normalizes it
back to a 16-bit `(eff_mul, eff_rshift)` — completely eliminating host scale readback between
layers.

## 5. Timing closure: `70 MHz` → `254 MHz` → `300 MHz` (`4.29×`, `WNS +0.010 ns`)

The first Alveo U50 build of `vpu_core.sv` passed silicon bit-exact with `0` mismatches, but Vitis
auto-scaled `DATA_CLK` down to **`70 MHz`** (`WNS = −10.772 ns` @ `300 MHz`, `49,287` LUTs,
`1,381` `DSP48E2`). Three targeted RTL fixes closed timing cleanly at **`300 MHz`** (`0` failing
endpoints out of `285,692`):

1. **Serial `for`-loop reductions → 3-stage registered 4-way balanced trees:** writing
   `for (i = 0; i < N; i++) if (e2_abs16[i] > c_amax) c_amax = e2_abs16[i];` inside `always_comb`
   synthesized a 32-stage serial comparator chain (`57` logic levels: `23` `CARRY8` + `34` LUTs,
   **`14.205 ns`**). Replacing all four reductions (`amax`, `row_max`, `sum_sq`, `row_sum`) with
   registered 4-way trees (`R1: N → N/4`, `R2: N/4 → N/16`, `R3: ≤4 → 1`) capped every stage at
   `≤2` logic levels across `N = 4..64`.
2. **Single-cycle `48×16` mults & `65`-bit variable shifters → split `24×16` `MREG+PREG` DSPs +
   2-stage byte/bit shifters:** `(v + (1 << (sh - 1))) >>> sh` in one cycle burned LUTs and left
   cascaded DSPs with `MREG = 0` (see
   [Lab 20b](../lab20b_mxu_scale/README.md#2-mreg--1-bcoutpcout-shape-conflict-fix--450-mhz-control-cleanup)).
   Splitting each `48×16` into two parallel `24×16` `DSP48E2`s with explicit `E0 → E1m (MREG) → E1p
   (PREG)` stages and splitting variable rounding shifts into coarse byte shift (`sh_m1[5:3] × 8`)
   + fine bit shift (`sh_m1[2:0]` + `(+1) >>> 1` + clip) via the bit-exact identity
   `((v >>> (sh - 1)) + 1) >>> 1 == (v + (1 << (sh - 1))) >>> sh` jumped `DATA_CLK` to **`254 MHz`**
   (`WNS = −0.590 ns` @ `300 MHz`).
3. **2-cycle `vpu_exp_lane` (`sm_diff` register before `RAMB18E2`):** the remaining `3.564 ns` path
   (`8` levels) ran `out_mem_reg_uram → sm_diff → vpu_exp_rom/ADDRARDADDR`. Computing
   `row_max_t − lane_q78` directly and registering the clamped index before `vpu_exp_rom` split the
   path in half.

**Final result (`u50_lab21_vpu_N32_seq`):** **`DATA_CLK = 300 MHz`** (**`WNS = +0.010 ns`**,
`WHS = +0.010 ns`, `WPWS = +0.967 ns`, `0` violations), while cutting LUTs (`49,287` → **`44,559`**,
`5.11%`) and DSPs (`1,381` → **`1,284`**, `21.57%`). The VPU is off the critical path; the worst
path (`2.824 ns`, `5` levels) is now `u_mxu/tq_head_reg → out_mem_reg_uram/ADDR_A`.

## Code map

| File | Role |
|---|---|
| [`vpu_golden.py`](vpu_golden.py) | Single-source-of-truth fixed-point golden model for all 6 ops, FP32 accuracy check, and ROM table generator |
| [`rtl/vpu_rom_tables.sv`](rtl/vpu_rom_tables.sv) | Auto-generated standalone `256×16b` ROM leaf modules (`vpu_silu_rom`, `vpu_exp_rom`, `vpu_rcp_rom`, `vpu_rsqrt_rom`) |
| [`rtl/vpu_luts.sv`](rtl/vpu_luts.sv) | `vpu_silu_lane` (1 cyc), `vpu_exp_lane` (2 cyc), and 3-cycle LZC-normalized `vpu_rcp_unit`, `vpu_rsqrt_unit`, `vpu_dyn_scale_unit` |
| [`rtl/vpu_core.sv`](rtl/vpu_core.sv) | Parameterized `N`-lane pipelined VPU (all 6 ops, balanced reduction trees, `tok_amax_mem[256]`) |
| [`rtl/mxu_engine.sv`](rtl/mxu_engine.sv) | Slot-addressed extraction of Lab 20's double-buffered `W4A8`/`W8A8` MXU sharing `act_sram` / `out_sram` |
| [`rtl/npu_vpu_core.sv`](rtl/npu_vpu_core.sv) | Integrated MXU + VPU + shared `URAM288`/`BRAM36` scratchpads + `cmd_sram` (`512 × 256b`) in-order sequencer + HBM2 DMAs |
| [`rtl/npu_vpu_u50_top.sv`](rtl/npu_vpu_u50_top.sv) | Flat-port Vitis AXI4/AXI4-Lite top (`s_axi_control`, `m_axi_io`, `m_axi_w`) |
| [`gen_vpu_vectors.py`](gen_vpu_vectors.py), [`tb/tb_vpu.sv`](tb/tb_vpu.sv), [`test_vpu.py`](test_vpu.py) | Standalone 6-op VPU test vector generator, self-checking SV TB (`N = 4..32`), and cocotb suite |
| [`pack_mlp.py`](pack_mlp.py), [`tb/tb_mlp_block.sv`](tb/tb_mlp_block.sv) | End-to-end W4A8 SwiGLU MLP + W8A8 Causal Attention command stream & zero-HBM-spill TB |
| [`u50/build_u50_xclbin.sh`](u50/build_u50_xclbin.sh), [`u50/bench_u50.py`](u50/bench_u50.py) | Alveo U50 `.xo`/`.xclbin` build script (`FREQ=300`) and `pyxrt` silicon verifier/benchmark |
| [`vpu_arch.svg`](vpu_arch.svg) | Integrated Lab 21 MXU + VPU + shared URAM scratchpad architecture diagram |

---

## How to run

```bash
# 1. Verify fixed-point accuracy vs. FP32 and regenerate rtl/vpu_rom_tables.sv
python3 vpu_golden.py

# 2. Standalone 6-op VPU simulation (N in {4, 8, 16, 32}; SIM=xsim default, auto-falls back to verilator)
SIM=verilator ./run_sim.sh                  # default N=32
N=8 SIM=verilator ./run_sim.sh              # fast N=8
pytest labs/lab21_vpu                       # cocotb suite (from repo root)

# 3. Integrated MXU + VPU end-to-end SwiGLU MLP + Causal Attention (verifies 0 m_axi_io traffic)
SIM=verilator ./run_mlp_sim.sh              # default N=8
N=32 T=16 D=128 D_FF=256 L_ATTN=128 D_HEAD=128 SIM=verilator ./run_mlp_sim.sh

# 4. Vivado OOC implementation (KU5P / U55C / VU47P)
PART=xcku5p-ffvb676-2-e ./run_impl.sh

# 5. Build & benchmark on physical Alveo U50 (akita-fpga-va, Vitis 2022.1 + XRT)
N=32 SRAM_DEPTH=4096 GAMMA_DEPTH=512 USE_DSP=1 FREQ=300 ./u50/build_u50_xclbin.sh
source /opt/xilinx/xrt/setup.sh
python3 u50/bench_u50.py \
    --xclbin /data00/scratch/ido/u50_lab21_vpu_N32_seq/npu_vpu_kernel.xclbin \
    --T 32 --D 256 --D_ff 512 --G 128 --L 256 --d_head 128 --iters 20 --compare-per-op
```

## Results

### Simulation (Verilator 5.054, `-Wall` 0 RTL warnings, 0 mismatches)

- **Standalone VPU (`run_sim.sh`, all 6 ops):** `TEST PASSED` (`0` mismatches) across
  `N = 4, 8, 16, 32`; `pytest labs/lab21_vpu` passes (`1 passed in 3.25s`).
- **Integrated MXU + VPU + Sequencer (`run_mlp_sim.sh`, 0 `m_axi_io` transactions during compute):**
  - `N = 8` (`T=8, D=32, D_ff=64, L=32, d_h=32`): direct `4,016` / `1,345` cyc; sequenced `1×`
    `ap_start` **`4,052` cyc e2e (`3,840` on-chip, 0 IO)** MLP & **`1,360` cyc** Attention
    (`3` cyc/op fetch overhead, `0` mismatches).
  - `N = 32` (`T=16, D=128, D_ff=256, L=128, d_h=128`): direct `8,953` / `3,043` cyc; sequenced `1×`
    `ap_start` **`8,989` cyc e2e (`8,568` on-chip, 0 IO)** MLP & **`3,058` cyc** Attention
    (`0` mismatches).

### Real Alveo U50 silicon (`akita-fpga-va`, `N = 32, USE_DSP = 1`, Vitis 2022.1 + XRT, 2026-12-30)

- **Final build (`u50_lab21_vpu_N32_seq`):** **`DATA_CLK = 300 MHz`** (**`WNS = +0.010 ns`**,
  `WHS = +0.010 ns`, `WPWS = +0.967 ns`, `0` violations across `285,692` endpoints), **`44,559` LUTs
  (`5.11%`)**, **`39,483` FFs (`2.26%`)**, **`2,825` `CARRY8`**, **`1,284` `DSP48E2` (`21.57%`)**,
  **`26` `URAM288` (`4.06%`, `+0` over Lab 20)**, **`21` `BRAM36` (`1.56%`, incl. `4` for `cmd_sram`)**.
- **Total VPU + Sequencer delta over Lab 20's MXU (`8,338` LUT / `1,061` DSP / `26` URAM / `0` BRAM):**
  `+36.2k` LUTs (`+4.15%`), `+223` `DSP48E2` (`+3.75%`), `+0` `URAM288`, `+21` `BRAM36` — leaving
  **`94.9%` LUTs, `78.4%` DSPs, and `95.9%` URAMs** free on U50.
- **Thermals:** `84 °C` FPGA, `79 °C` HBM2, `19.5 W` board power (measured immediately after
  back-to-back benchmarks on a warm card).

| Workload `(T, D, D_ff)` / `(T, L, d_h)` | `m_axi_io` spills | Per-op host dispatch | **`1× ap_start` (`CMD_RUN_SEQ`, on-chip / e2e)** | Seq speedup | Errs |
|---|---:|---:|---:|---:|---:|
| W4A8 SwiGLU MLP `(16, 512, 1024)` (9 / 12 ops) | **0** | `0.791 ms` | **`0.417 ms`** / `0.433 ms` (**`120.6 GOPS`**) | **1.89×** | **0** |
| W4A8 SwiGLU MLP `(32, 256, 512)` (9 / 12 ops) | **0** | `0.502 ms` | **`0.163 ms`** / `0.181 ms` (**`154.5 GOPS`**) | **3.08×** | **0** |
| W4A8 SwiGLU MLP `(64, 128, 256)` (9 / 12 ops) | **0** | `0.435 ms` | **`0.117 ms`** / `0.132 ms` (**`107.9 GOPS`**) | **3.73×** | **0** |
| W8A8 Causal Attention `(16, 256, 128)` (3 ops) | **0** | `0.160 ms` | **`0.067 ms`** (`31.3 GOPS`) | **2.39×** | **0** |
| W8A8 Causal Attention `(32, 256, 128)` (3 ops) | **0** | `0.150 ms` | **`0.066 ms`** (`63.5 GOPS`) | **2.28×** | **0** |
| W8A8 Causal Attention `(64, 256, 128)` (3 ops) | **0** | `0.151 ms` | **`0.071 ms`** (**`118.2 GOPS`**) | **2.12×** | **0** |

Replacing per-op host XRT launches (`~48 µs/op × 9 ≈ 0.43 ms`, matching Lab 20b's `~60 µs` launch
floor) with on-chip `CMD_RUN_SEQ` cuts on-chip MLP wall time by **`1.89–3.73×`** (`0.117–0.417 ms`
total, `0` intermediate HBM2 spills) and boosts Attention by **`2.12–2.39×`** (`0.066–0.071 ms`).
