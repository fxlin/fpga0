# Lab 10 · Systolic array GEMM: scaling compute for prefill and batching

**Goal:** build a parameterized $N \times N$ **weight-stationary systolic array** (the core
architecture behind Google TPUs and compute-bound FPGA matrix engines), contrast it with Lab 3/9's
adder-tree GEMV engines, and wrap it into a build-time-parameterized **W4A8 Alveo U50 HBM + SRAM
GEMM kernel** (`N ∈ {4, 8, 16, 32, 64}`, `USE_DSP ∈ {0, 1}`). For the full architectural theory
(WS/OS/IS dataflows, square vs. rectangular $R \times C$ sizing, double-buffering cadence, and FPGA
timing closure), read [docs/08-systolic-arrays.md](../../docs/08-systolic-arrays.md).

## Overall design

Labs 2–3 built a 1D streaming dot-product engine for **batch-1 decode (`GEMV`)**, where each
weight is used once per token and discarded. During **LLM prefill** or **batched decode (`B > 1`)**,
a weight matrix multiplies $T$ token vectors at once (**GEMM**). Keeping the same weight layout as
PyTorch `nn.Linear` and Labs 3–9 (`W` has shape `(N_out, K)`, where each row `W[n, :]` is one
output neuron's weight vector), the layer computes:

$$Y = X W^T, \qquad Y[t, n] = \sum_{k=0}^{K-1} X[t, k] \cdot W[n, k] = X[t, :] \cdot W[n, :]$$

Every output element is one activation row `X[t, :]` dotted with one weight row `W[n, :]` — identical
to Labs 3–9's $y = W x$.

This module is an **$N \times N$ tile engine** for that GEMM: it holds one $N \times N$ weight tile
$W_{\text{tile}} \in \mathbb{Z}^{N \times N}$ stationary and streams $T$ token slices
$X_{\text{tile}} \in \mathbb{Z}^{T \times N}$ through it (`K = N`, `N_out = N`, where `N` is the
hardware array size). A 2D systolic array turns that 2D data reuse directly into silicon geometry:

![4×4 Weight-Stationary Systolic Array](systolic_array_4x4.svg)

**How `W` maps onto the PE grid (why `W` sits transposed):**
- **PE column `n` holds weight row `W[n, 0..N-1]` vertically** (`PE[k, n]` stores `W[n, k]`) and
  accumulates the dot product `Y[t, n] = X[t, :] · W[n, :]` top → bottom. Weight rows sit vertically
  rather than horizontally so partial-sum accumulation matches AMD FPGA vertical DSP cascade columns
  (`PCIN → PCOUT`) and standard TPU MXU layout.
- **PE row `k` carries input channel `X[t, k]` horizontally** (`left → right`) so all `N` output
  neurons reuse that activation element without a broadcast wire.

Each Processing Element (`pe_ws`) holds one stationary signed weight (`w_reg`, parameterized by
`W_BITS = 8` for standalone unit tests or `W_BITS = 4` for the W4A8 kernel) and performs one
signed `int8 × int{W_BITS}` MAC per active cycle:
- **Horizontal hop (`left → right`):** `a_out <= a_in` passes `X[t, k]` to the right neighbor.
- **Vertical hop (`top → bottom`):** `p_out <= p_in + a_in * w_reg` adds its local product to the
  running partial sum arriving from above and passes it down.
- **Build-time LUT vs. DSP toggle (`USE_DSP`):** `USE_DSP = 0` maps `int4 × int8` MACs into LUTs +
  `CARRY8` (~42 LUTs/PE, avoiding idle bits in a `27×18` multiplier); `USE_DSP = 1` maps 1
  `DSP48E2` per PE to leverage vertical `PCIN → PCOUT` silicon cascades.

Operation splits into two phases:
1. **Weight load (`load_w = 1`, $N$ cycles):** weights shift vertically top-to-bottom through
   `w_reg` with zero broadcast wiring. Because `PE[k, n]` holds `W[n, k]` (i.e., $W^T[k, n]$), the
   loader feeds one column of `W` (= one row of $W^T$) per cycle from `k = N-1` down to `0`
   (`W[:, N-1]` first, `W[:, 0]` last; offline compilers pre-transpose `W` in DRAM/HBM so each load
   is a contiguous burst).
2. **Compute stream (`load_w = 0`, `valid`/`ready`):** one $N$-element activation vector `X[t, :]`
   enters on `in_a` per beat, and one $N$-element output vector `Y[t, :]` exits on `out_y` per beat.
   Because partial sums flow feedforward with no in-place accumulation across tokens, bubbles
   (`in_valid = 0`) and global-stall backpressure (`out_ready = 0`) work without accumulator
   clear logic.

## Why systolic arrays beat adder trees for GEMM

- **$O(N^2)$ compute from $O(N)$ edge bandwidth.** An $N \times N$ array executes $N^2$ MACs every
  cycle while reading only $N$ activations on the left edge and writing $N$ results on the bottom
  edge. Loading the $N^2$ weights takes $N$ cycles; streaming $T$ tokens reuses every weight $T$
  times (`T = 64` amortizes load overhead by 64×).
- **Constant critical-path length as $N$ grows.** In Lab 6, widening Lab 3's adder-tree GEMV to
  `P = 64` pushed routing to 61% of the critical path and dropped Fmax from 454 MHz (`P = 8`) to
  252 MHz (`P = 64`). In `systolic_gemm`, every wire connects strictly adjacent PEs through a
  register — no global broadcast fan-out and no wide reduction tree. Critical-path delay stays
  fixed at one local MAC + one neighbor hop regardless of $N$.
- **Direct fit for FPGA DSP cascades.** On AMD UltraScale+ (`DSP48E2`) and Versal (`DSP58`),
  vertical DSP columns have hardwired silicon cascades (`PCIN → PCOUT`) that match `p_in → p_out`
  in `pe_ws` directly without touching general routing fabric (see
  [docs/FINDING-u55c-dsp-tutorial.md](../../docs/FINDING-u55c-dsp-tutorial.md)).

## Wavefront skewing, deskewing, and tiling

Because activations hop one column right per cycle and partial sums hop one row down per cycle,
inputs must enter as a **diagonal wavefront**:

- **Input skew:** PE row `k` is delayed by `k` cycles (`k = 0..N-1`). Token `t`'s element `X[t, k]`
  therefore reaches `PE[k, n]` on cycle `t + k + n` — the exact cycle that `PE[k-1, n]`'s partial
  sum arrives from above.
- **Output deskew:** PE column `n` finishes at the bottom edge on cycle `t + (N - 1) + n`. Delaying
  column `n` by `(N - 1) - n` cycles aligns all `N` columns of `Y[t, :]` onto the same output cycle,
  giving a uniform pipeline latency of **`2N - 1` cycles** (`7` cycles at `N = 4`, `15` at
  `N = 8`) and steady-state throughput of **1 output vector/cycle (`N²` MACs/cycle)**.
- **Tiling larger matrices:** real LLM projections (`K, N_out ≫ N`) decompose into $N \times N$
  weight tiles: loop over output row tiles `nt` and reduction tiles `kt`, load `W[nt, kt]`
  (transposed into the grid), stream `X[:, kt]`, and accumulate partial results across `kt`
  (`tb_systolic.sv` verifies a `(16 × 2N) @ (2N × 2N)^T` tiled GEMM).

## W4A8 HBM + on-chip SRAM kernel (`systolic_gemm_core`)

Wrapping the $N \times N$ tile engine into a full Alveo U50 kernel solves three problems that
batch-1 GEMV (Lab 9) did not face: storing 2D activations and partial outputs on chip, applying
per-group W4A8 scales without an extra partial-sum buffer, and supporting arbitrary tiled shapes
$K = K_{\text{tiles}} \cdot N$ and $N_{\text{out}} = M_{\text{tiles}} \cdot N$ across any
build-time $N \in \{4, 8, 16, 32, 64\}$.

```text
  Host (XRT / s_axi_control, ap_ctrl_hs; INFO @ 0x6C exposes build-time N, USE_DSP, SRAM_DEPTH)

  m_axi_io (512b, HBM[1]) ─► [LOAD_ACT] ─► act_sram (SRAM_DEPTH × 8N b, BRAM/URAM)
                          ◄─ [STORE_OUT] ◄─ out_sram (SRAM_DEPTH × 48N b, BRAM/URAM)
                                               ▲       │
                                               │ 3-stg │ (kt == 0 overwrite, kt > 0 RMW add)
                                               │  RMW  ▼
                                            [N × DSP48E2 scale multipliers: psum_24b × m_16b]
                                               ▲
                                               │ out_y (24N b/cyc)
  act_sram ──(in_a: 8N b/cyc)──► systolic_gemm (N × N PEs, W_BITS=4, USE_DSP=0|1)
                                               ▲
                                               │ w_in (4N b/cyc, single-buffered load_w)
  m_axi_w (512b, HBM[0]) ─► axi_rd_dma_512 ─► scale parser + 512b→4N gearbox
```

- **Bit-exact W4A8 via distributivity (`common/quant.py`):** for any group size $G$ that is a
  multiple of $N$ ($G = \text{BPG} \cdot N$, e.g., `G = 128` for all $N \in \{4..64\}$), integer
  multiplication distributes with zero rounding:
  $$\left(\sum_{j=0}^{\text{BPG}-1} p_{\text{tile}}[t, n, g\cdot\text{BPG}+j]\right) \cdot m[n, g] = \sum_{j=0}^{\text{BPG}-1} \Big(p_{\text{tile}}[t, n, g\cdot\text{BPG}+j] \cdot m[n, g]\Big)$$
  The PE grid stays narrow (`int4 × int8 → 24`-bit vertical `psum`), while **`N` bottom-edge
  `DSP48E2` slices** multiply each column's 24-bit `psum` by `uint16` `m[n, g]` and accumulate
  directly into a single `48N`-bit **URAM** (*UltraRAM*) / **BRAM** `out_sram` through a
  zero-hazard 3-stage Read-Modify-Write pipeline (`kt == 0` overwrites; `kt > 0` adds).
- **One 512-bit HBM2 weight channel (`m_axi_w → HBM[0]`):** because each weight tile is reused $T$
  times, even `N = 32` (`1,024` PEs) at `T = 32` consumes under `1.3 GB/s` of weight bandwidth
  (`4.125 b/w` at `G = 128`), easily fed by a single HBM2 PC (`14.4 GB/s` peak) via Lab 9's
  `axi_rd_dma_512` (128-beat continuous prefetch FIFO). Every quantization group `(mt, g)` starts
  with `max(1, N / 32)` 512-bit scale beat(s) followed by `(N × G) / 128` dense int4 weight beats
  (always beat-aligned for $N \cdot G \ge 128$).
- **Decoupled SRAM staging (`op_flags`):** `op_flags` (`bit0 = LOAD_ACT`, `bit1 = COMPUTE`,
  `bit2 = STORE_OUT`) lets the host run end-to-end (`0x7`) or split (`0x1` → `0x2` → `0x4`) so
  `COMPUTE` executes strictly **on-chip `act_sram` × HBM weights → on-chip `out_sram`** with zero
  `m_axi_io` traffic (`PERF_COMPUTE` @ `0x68` reports compute-only cycles).
- **Single-call capacity at default `N = 32`, `SRAM_DEPTH = 4096` (`26` URAM288 = 4.1% of U50):**
  `T × (K / N) ≤ SRAM_DEPTH` and `T × (N_out / N) ≤ SRAM_DEPTH` — e.g., `T = 32, K = 4096,
  N_out = 4096` (`128 × 128` tiles) or `T = 16, K = 8192, N_out = 8192` in one kernel call.

## Weight-stationary vs. output-stationary

| Dataflow | Stationary in PE | Flows horizontally / vertically | Best fit | Trade-off |
|---|---|---|---|---|
| **Weight-stationary** *(this lab, TPU)* | Weight `w_reg` | Activations `a` right / partial sums `p` down | Prefill & batched decode (`T ≫ N`) | $N$-cycle weight reload; zero drain flush needed between tokens |
| **Output-stationary** | Partial sum `acc` | Activations `a` right / weights `w` down | Long reduction `K` with small `T` | No reload across `K`, but must drain `acc` out of the grid when `K` ends |

## Code map

| File | Role |
|---|---|
| [`rtl/pe_ws.sv`](rtl/pe_ws.sv) | Single weight-stationary PE (`W_BITS = 4|8`, `USE_DSP = 0|1` LUT vs. `DSP48E2`) |
| [`rtl/systolic_gemm.sv`](rtl/systolic_gemm.sv) | $N \times N$ array with triangular input skew, PE grid, output deskew, and `valid`/`ready` |
| [`rtl/systolic_gemm_core.sv`](rtl/systolic_gemm_core.sv) | W4A8 tiled GEMM kernel core: `s_axi_control`, `act_sram`/`out_sram`, HBM weight DMA, `N` scale DSPs, 3-stage RMW |
| [`rtl/systolic_gemm_u50_top.sv`](rtl/systolic_gemm_u50_top.sv) | Flat-port Vitis AXI4/AXI4-Lite top (`s_axi_control`, `m_axi_w`, `m_axi_io`) parameterized by `N`, `SRAM_DEPTH`, `USE_DSP` |
| [`pack_gemm.py`](pack_gemm.py) | Packs `(T, K) × (N_out, K)^T` W4A8 tensors into 512b HBM beats + `common/quant.py` golden outputs |
| [`tb/tb_systolic.sv`](tb/tb_systolic.sv) | Self-checking tile-engine TB: random stalls, `-128×-128` corners, tiled `(16×2N)@(2N×2N)^T`, throughput |
| [`tb/tb_systolic_kernel.sv`](tb/tb_systolic_kernel.sv) | Self-checking kernel TB: 512b HBM + I/O BFMs, AXI4 protocol assertions, `0x7` and split `0x1→0x2→0x4` runs |
| [`test_systolic.py`](test_systolic.py) | Optional cocotb (Python/numpy) testbench sweeping `N = 4` and `N = 8` |
| [`u50/systolic_gemm_kernel.v`](u50/systolic_gemm_kernel.v), [`u50/kernel.xml`](u50/kernel.xml) | Verilog-2001 top (build-time `N`/`USE_DSP` via generated header) + Vitis `ap_ctrl_hs` descriptor |
| [`u50/package_u50_xo.tcl`](u50/package_u50_xo.tcl), [`u50/u50_hbm.cfg`](u50/u50_hbm.cfg) | Vivado 2022.1 `package_xo` + `HBM[0]` weights / `HBM[1]` staging connectivity for Alveo U50 |
| [`u50/build_u50_xclbin.sh`](u50/build_u50_xclbin.sh), [`u50/bench_u50.py`](u50/bench_u50.py) | Alveo U50 `.xclbin` builder (`N`, `USE_DSP`, `SRAM_DEPTH`) and `pyxrt` verifier/benchmark |
| [`systolic_array_4x4.svg`](systolic_array_4x4.svg) | Architecture diagram showing weight rows/columns, activation rows, input skew, and output deskew |
| [`systolic_demo.html`](systolic_demo.html) | Offline interactive cycle-accurate web simulator (open directly in any browser; Phase 1/2, bubbles, stalls) |

---

## How to run

```bash
# 1. Tile-engine unit simulation & cocotb
./run_sim.sh                                         # N=4 (16 PEs), random stalls, tiled GEMM
GENERICS="N=8" ./run_sim.sh                          # N=8 (64 PEs)
pytest labs/lab10_systolic_gemm                      # cocotb suite for N=4 and N=8 (from repo root)

# 2. Full W4A8 kernel simulation (build-time N in {4, 8, 16, 32, 64}, USE_DSP in {0, 1})
SIM=verilator ./run_kernel_sim.sh                    # default N=32, USE_DSP=0, SRAM_DEPTH=512
N=16 USE_DSP=1 SIM=verilator ./run_kernel_sim.sh     # N=16 with 1 DSP48E2/PE
N=32 SRAM_DEPTH=4096 LARGE=1 SIM=verilator ./run_kernel_sim.sh  # adds 32x1024x1024 split SRAM run
N=64 SIM=verilator ./run_kernel_sim.sh               # N=64 (4,096 PEs)

# 3. Vivado OOC synth + P&R (tile engine or full W4A8 kernel)
./run_impl.sh                                        # systolic_gemm N=4 (default 4.0 ns)
N=8 ./run_impl.sh                                    # systolic_gemm N=8
TOP=systolic_gemm_u50_top N=32 USE_DSP=0 ./run_impl.sh  # full W4A8 kernel (LUT PEs)
TOP=systolic_gemm_u50_top N=32 USE_DSP=1 ./run_impl.sh  # full W4A8 kernel (DSP48E2 PEs)

# 4. Build & benchmark on Alveo U50 (akita-fpga-va, Vitis 2022.1 + XRT)
N=32 USE_DSP=0 ./u50/build_u50_xclbin.sh             # LUT PEs -> u50_systolic_N32_dsp0/
N=32 USE_DSP=1 ./u50/build_u50_xclbin.sh             # DSP PEs -> u50_systolic_N32_dsp1/
source /opt/xilinx/xrt/setup.sh
python3 u50/bench_u50.py \
    --xclbin /data00/scratch/ido/u50_systolic_N32_dsp0/systolic_gemm_kernel.xclbin \
    --N 32 --T 32 --K 4096 --N_out 4096 --G 128 --iters 20
```

## Results

Verified with Verilator 5.054 (`-Wall` lint-clean, 0 warnings) and cocotb 2.1 (`pytest` passing for
both `N = 4` and `N = 8`):

```text
N=4 (16 PEs): 172 random+corner tokens + tiled (16x8)@(8x8)^T bit-exact
peak stream: 64 tokens in 71 cycles (0.901 vec/cycle = 14.4 MACs/cycle, latency=7)
TEST PASSED

N=8 (64 PEs): 174 random+corner tokens + tiled (16x16)@(16x16)^T bit-exact
peak stream: 64 tokens in 79 cycles (0.810 vec/cycle = 51.8 MACs/cycle, latency=15)
TEST PASSED
```

64 tokens complete in `64 + (2N - 1)` cycles (`71` at `N = 4`, `79` at `N = 8`): exactly 1 vector
per cycle in steady state plus the `2N - 1`-cycle wavefront fill/drain.

### W4A8 kernel simulation (Verilator 5.054, `-Wall` 0 warnings, 12-cycle HBM latency)

Verified bit-exact against `common/quant.py` (`gemv_w4a8_golden`) across all supported build-time
`N ∈ {4, 8, 16, 32, 64}`, both `USE_DSP = 0` and `1`, `SRAM_DEPTH = 512` (BRAM) and `4096` (URAM),
with 0 mismatches, 0 AXI4 protocol errors, and verified 0 `m_axi_io` transactions during split
pure-SRAM `COMPUTE` (`op_flags = 0x2`):

```text
N= 4 (  16 PEs, G=128): T= 8 K= 256 N_out=  64  comp_cyc= 22703  eff=  5.8/  16 MACs/cyc  mismatches=0
N= 8 (  64 PEs, G=128): T=16 K= 256 N_out=  64  comp_cyc= 10911  eff= 24.0/  64 MACs/cyc  mismatches=0
N=16 ( 256 PEs, G=128): T=32 K= 256 N_out=  64  comp_cyc=  5335  eff= 98.3/ 256 MACs/cyc  mismatches=0
N=32 (1024 PEs, G=128): T=32 K=1024 N_out=1024  comp_cyc=134415  eff=249.6/1024 MACs/cyc  mismatches=0 (split 0x1->0x2->0x4, 4.125 b/w)
N=64 (4096 PEs, G=128): T=32 K= 256 N_out= 256  comp_cyc=  3663  eff=572.5/4096 MACs/cyc  mismatches=0 (4.125 b/w)
```

*(Single-buffered `load_w` pays `3N + 2` cycles of drain + reload per tile; at `N = 32, T = 32`,
`32 / (32 + 98) = 24.6%` → `249.6 / 1024` MACs/cycle.)*

### Real Alveo U50 silicon: `USE_DSP=0` (LUT) vs. `USE_DSP=1` (`DSP48E2`) at `N = 32` (`akita-fpga-va`, Vitis 2022.1 + XRT, 225 MHz, 2026-12-29)

Both `N = 32, SRAM_DEPTH = 4096` variants (`1,024` PEs, `460.8 GOPS` peak @ 225 MHz, `HBM[0]`
weights + `HBM[1]` staging) were built in Vitis 2022.1 and verified bit-exact on the physical Alveo
U50 card (**0 mismatches** across every shape in both end-to-end `0x7` and split SRAM `0x1 → 0x2 →
0x4` modes; full run report & critical-path analysis in
[docs/FINDINGS-2026-12-29-u50-systolic-gemm.md](../../docs/FINDINGS-2026-12-29-u50-systolic-gemm.md)):

| Metric | `USE_DSP=0` (LUT PEs, `SLR1`) | `USE_DSP=1` (`DSP48E2` PEs, `SLR0`) | Ratio (`LUT / DSP`) |
|---|---:|---:|---:|
| **Build wall time (`v++ -l`)** | `49m11s` (`JOBS=32`) | `52m49s` (`JOBS=16`) | — |
| **Achieved kernel / HBM clock** | `225 / 450 MHz` | `225 / 450 MHz` | `1.00×` |
| **Kernel `WNS` / chip `WNS` / `WHS`** | `+0.252 / +0.054 / +0.009 ns` | `+0.071 / +0.055 / +0.009 ns` | — |
| **Failing endpoints** | **0 / 614,980** | **0 / 631,664** | — |
| **Kernel LUTs** (`%` of 871,680) | `56,004` (`6.43%`) | **`5,413` (`0.62%`)** | **10.3×** |
| **Kernel `CARRY8`** | `7,068` (`6.49%`) | **`84` (`0.08%`)** | **84.1×** |
| **Kernel FFs** (`%` of 1,743,360) | `40,296` (`2.31%`) | **`14,200` (`0.81%`)** | **2.84×** |
| **Kernel `LUTRAM` / `SRL`** | `2,680` (`1,758 + 922`) | `2,640` (`1,758 + 882`) | `1.02×` |
| **Kernel `URAM288` / `BRAM36`** | **`26` (`4.06%`) / `0`** | **`26` (`4.06%`) / `0`** | `1.00×` |
| **Kernel `DSP48E2`** (`%` of 5,952) | **`36` (`0.60%`)** | `1,060` (`17.81%`) | `0.034×` |
| **Board power / `Vccint` / FPGA °C** | `17.39 W` / `7.47 W` / `66 °C` | `17.58 W` / `6.71 W` / `65 °C` | — |

On-board bit-exact benchmarks (`u50/bench_u50.py`, `G = 128`, `4.125 b/w`, 0 mismatches):

| Shape `(T × K × N_out)` | Packed W | `USE_DSP=0` @ 225 MHz (`0x7` / `0x2`) | `USE_DSP=1` @ 225 MHz (`0x7` / `0x2`) | **`USE_DSP=1` pipelined @ 322 MHz (`0x7` / `0x2`)** | Errs |
|---|---:|---:|---:|---:|---:|
| `16 × 8,192 × 8,192` | `34.60 MB` | `34.28` / `34.34 ms` (`62.7` / `62.5 GOPS`) | `34.14` / `34.27 ms` (`62.9` / `62.7 GOPS`) | **`24.64` / `24.94 ms` (`87.1` / `86.1 GOPS`)** | **0** |
| `32 × 4,096 × 4,096` | `8.65 MB` | `9.98` / `9.85 ms` (`107.6` / `109.1 GOPS`) | `9.90` / `9.79 ms` (`108.5` / `109.7 GOPS`) | **`7.28` / `7.14 ms` (`147.5` / `150.3 GOPS`)** | **0** |
| `64 × 2,048 × 2,048` | `2.16 MB` | `3.42` / `3.27 ms` (`157.2` / `164.3 GOPS`) | `3.35` / `3.08 ms` (`160.1` / `174.5 GOPS`) | **`2.55` / `2.41 ms` (`210.4` / `222.5 GOPS`)** | **0** |
| `128 × 1,024 × 1,024` | `0.54 MB` | `1.34` / `1.14 ms` (`199.8` / `236.2 GOPS`) | `1.31` / `1.13 ms` (`205.6` / `236.8 GOPS`) | **`0.986` / `0.837 ms` (`272.2` / `320.6 GOPS`)** | **0** |

**LUT vs. `DSP48E2` & Fmax silicon takeaways:**
- **SLR congestion favors `DSP48E2` in SLR0:** `USE_DSP=1` uses only `5,380–5,413` LUTs (`0.62%`)
  and `84` `CARRY8`s, routing cleanly inside SLR0 alongside HBM2 + shell. `USE_DSP=0` (`56,004`
  LUTs + `7,068` `CARRY8`s) congested SLR0's HBM/shell `axi_regslice` corridor (1 overlap when
  unpinned), so `build_u50_xclbin.sh` defaults `USE_DSP=0` (`N ≥ 32`) to **SLR1** (`+0.252 ns`
  kernel slack @ 225 MHz, `19.4%` SLL usage).
- **Boundary pipelining lifts `USE_DSP=1` from `225 → 322 MHz` (+43.1%):** registering `act_sram`
  (`URAM288 OREG` + CLB FF), `sys_w_in_q`, and `out_sram` (`OREG` + `S3` RMW writeback) eliminated
  the initial `4.276 ns` `URAM288 → DSP48E2` bottleneck (`5,380` LUTs, `14,255` FFs, `1,060`
  `DSP48E2`, `26` `URAM288`, `17.04 W` board / `5.94 W` `Vccint`), delivering **`1.35–1.38×`**
  real-silicon speedup up to **`320.6 GOPS`** (`0.837 ms` @ `T = 128`, `<1.40 GB/s` HBM2). The
  next limiter at `322 MHz` is a single `fo = 13,893` `~sys_load_w_q` `CEA1` net (`96.1%` route).
- **Exact URAM inference:** all builds map `act_sram` (`4096 × 256b`) + `out_sram`
  (`4096 × 1536b`) to the exact theoretical `4 + 22 = 26` `URAM288`s (`4.06%`) and `0` BRAMs.
- **Compute efficiency scales linearly with `T`:** single-buffered `load_w` pays `3N + 5 = 101`
  cycles of drain + reload per tile, so efficiency climbs from `13.2%` at `T = 16` (`87.1 GOPS`)
  to `22.8%` at `T = 32` (`150.3 GOPS`) to **`48.6%`** at `T = 128` (**`320.6 GOPS`**) — all
  while consuming under **`1.40 GB/s`** of HBM2 weight bandwidth (`<10%` of 1 PC). Adding
  double-buffered `w_shadow` registers is the direct next step to approach the `659.5 GOPS` peak
  at small `T` — implemented in **[Lab 20 (`labs/lab20_mxu`)](../lab20_mxu/README.md)**
  (`358 MHz`, `624.9 GOPS` W4A8 / `602.2 GOPS` W8A8 at `N = 32` on U50; **`250 MHz`, `2,040.0 GOPS`
  HW / `1,981–1,983 GOPS` wall (`99.6%` peak) at `N = 64, USE_DSP = 1` on AWS EC2 F2** —
  `agfi-0c611ff1328992c4d`, [docs/FINDINGS-2026-12-30-f2-n64-mxu.md](../../docs/FINDINGS-2026-12-30-f2-n64-mxu.md)).

### Post-route OOC implementation (Vivado 2025.2, Alveo U50 `xcu50-fsvh2104-2-e`, `akita-fpga-va`, 2026-12-29)

| Config | Target `T_period` | `WNS` | `WHS` | `Fmax` est. | `LUT` | `FF` | `LUTRAM` (`SRL`) | `DSP` | Critical path |
|---|---|---|---|---|---|---|---|---|---|
| `N = 4` (16 PEs) | `4.0 ns` (250 MHz) | `+1.215 ns` | `+0.044 ns` | **359 MHz** | 1,220 | 652 | 21 | 0 | `w_reg → out_deskew` (9 lvls, 43% logic / 57% route) |
| `N = 8` (64 PEs) | `4.0 ns` (250 MHz) | `+0.209 ns` | `+0.048 ns` | **264 MHz** | 5,254 | 2,584 | 153 | 0 | `v_pipe[14] → CE` (global `advance` stall net, 95% route) |
| `N = 4` (16 PEs) | `2.5 ns` (400 MHz) | `+0.148 ns` | `+0.047 ns` | **425 MHz** | 1,234 | 664 | 21 | 0 | `w_reg → p_out` (10 lvls, 45% logic / 55% route) |
| `N = 8` (64 PEs) | `2.5 ns` (400 MHz) | `−0.079 ns` | `+0.046 ns` | **388 MHz** | 5,280 | 2,671 | 153 | 0 | `w_reg → out_deskew` (9 lvls, 40% logic / 60% route; 2 failing endpoints) |

Key takeaways:
- **Near-flat `Fmax` scaling vs. adder trees:** 4× more compute (`16 → 64` MACs/cycle) drops `Fmax`
  by only **8.7%** (`425 → 388 MHz` at `2.5 ns`), vs. Lab 6's `P = 64` adder-tree GEMV dropping to
  `252 MHz`. Every PE stays strictly nearest-neighbor (~9–10 logic levels).
- **`DSP = 0` by default:** Vivado maps small `int8 × int8 + int32` MACs into LUTs + `CARRY8`
  (~77–82 LUTs/PE) rather than spending a `27×18` `DSP48E2` per PE; `(* use_dsp = "yes" *)` trades
  LUTs for `N²` `DSP48E2` cascade slices.
- **`LUTRAM` holds skew/deskew:** Vivado packs the triangular `in_skew` / `out_deskew` shift
  registers into **SRL** (*Shift-Register LUT*) primitives (`21` at `N = 4`, `153` at `N = 8`).
- **Target-dependent optimization:** at `4.0 ns`, `N = 8` stops optimizing once `WNS > 0` with the
  global `advance` **CE** (*Clock Enable*) net dominating (`264 MHz` est.); tightening to `2.5 ns`
  triggers `phys_opt_design` fan-out replication (`+87` FFs) and recovers **388 MHz**.
