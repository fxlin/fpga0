# Lab 10 · Systolic array GEMM: scaling compute for prefill and batching

**Goal:** build a parameterized $N \times N$ **weight-stationary systolic array** (the core
architecture behind Google TPUs and compute-bound FPGA matrix engines) and contrast it with Lab 3's
1D adder-tree GEMV engine.

## Overall design

Labs 2–3 built a 1D streaming dot-product engine for **batch-1 decode (`GEMV`)**, where each
weight is used once per token and discarded. During **LLM prefill** or **batched decode (`B > 1`)**,
the same weight matrix $W$ multiplies $T$ token vectors at once (**GEMM**: $Y = X W$, with
$X \in \mathbb{Z}^{T \times N}$ and $W \in \mathbb{Z}^{N \times N}$). A 2D systolic array turns
that 2D data reuse directly into silicon geometry:

```
                            w_in[0..N-1] (shifted down during load_w)
                              │         │         │         │
                              ▼         ▼         ▼         ▼
  in_a[0] ──(0 cyc)──────► [PE 0,0]─►[PE 0,1]─►[PE 0,2]─►[PE 0,3]
                              │         │         │         │
  in_a[1] ──(1 cyc)──────► [PE 1,0]─►[PE 1,1]─►[PE 1,2]─►[PE 1,3]
                              │         │         │         │
  in_a[2] ──(2 cyc)──────► [PE 2,0]─►[PE 2,1]─►[PE 2,2]─►[PE 2,3]
                              │         │         │         │
  in_a[3] ──(3 cyc)──────► [PE 3,0]─►[PE 3,1]─►[PE 3,2]─►[PE 3,3]
                              │         │         │         │
                           (3 cyc)   (2 cyc)   (1 cyc)   (0 cyc)     output deskew
                              ▼         ▼         ▼         ▼
                           out_y[0]  out_y[1]  out_y[2]  out_y[3]
```

Each Processing Element (`pe_ws`) holds one stationary `int8` weight (`w_reg`) and performs one
signed `int8 × int8` MAC per active cycle:
- **Horizontal hop (`left → right`):** `a_out <= a_in` passes the activation to the right neighbor.
- **Vertical hop (`top → bottom`):** `p_out <= p_in + a_in * w_reg` adds its local product to the
  running partial sum arriving from above and passes it down.

Operation splits into two phases:
1. **Weight load (`load_w = 1`, $N$ cycles):** weights shift vertically top-to-bottom through
   `w_reg` (feeding bottom row `W[N-1, :]` first and top row `W[0, :]` last), requiring zero
   broadcast wiring.
2. **Compute stream (`load_w = 0`, `valid`/`ready`):** one $N$-element activation vector `X[t]`
   enters on `in_a` per beat, and one $N$-element output vector `Y[t]` exits on `out_y` per beat.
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

- **Input skew:** row `r` is delayed by `r` cycles (`r = 0..N-1`). Token `t`'s element `X[t, r]`
  therefore reaches `PE[r][c]` on cycle `t + r + c` — the exact cycle that `PE[r-1][c]`'s partial
  sum arrives from above.
- **Output deskew:** column `c` finishes at the bottom edge on cycle `t + (N - 1) + c`. Delaying
  column `c` by `(N - 1) - c` cycles aligns all `N` columns of `Y[t]` onto the same output cycle,
  giving a uniform pipeline latency of **`2N - 1` cycles** (`7` cycles at `N = 4`, `15` at
  `N = 8`) and steady-state throughput of **1 output vector/cycle (`N²` MACs/cycle)**.
- **Tiling larger matrices:** real LLM projections (`K, M ≫ N`) decompose into $N \times N$ weight
  tiles: loop over output column tiles `mt` and reduction tiles `kt`, load `W[kt, mt]`, stream
  `X[:, kt]`, and accumulate partial results across `kt` (`tb_systolic.sv` verifies a `(16 × 2N) @
  (2N × 2N)` tiled GEMM).

## Weight-stationary vs. output-stationary

| Dataflow | Stationary in PE | Flows horizontally / vertically | Best fit | Trade-off |
|---|---|---|---|---|
| **Weight-stationary** *(this lab, TPU)* | Weight `w_reg` | Activations `a` right / partial sums `p` down | Prefill & batched decode (`T ≫ N`) | $N$-cycle weight reload; zero drain flush needed between tokens |
| **Output-stationary** | Partial sum `acc` | Activations `a` right / weights `w` down | Long reduction `K` with small `T` | No reload across `K`, but must drain `acc` out of the grid when `K` ends |

## Code map

| File | Role |
|---|---|
| [`rtl/pe_ws.sv`](rtl/pe_ws.sv) | Single weight-stationary PE (`w_reg` shift load + nearest-neighbor `a`/`p` MAC hop) |
| [`rtl/systolic_gemm.sv`](rtl/systolic_gemm.sv) | $N \times N$ array with triangular input skew, PE grid, output deskew, and `valid`/`ready` |
| [`tb/tb_systolic.sv`](tb/tb_systolic.sv) | Self-checking SV testbench: random stalls, `-128×-128` corners, tiled `(16×2N)@(2N×2N)`, throughput |
| [`test_systolic.py`](test_systolic.py) | Optional cocotb (Python/numpy) testbench sweeping `N = 4` and `N = 8` |

---

## How to run

```bash
./run_sim.sh                      # N=4 (16 PEs), random stalls, tiled GEMM, peak throughput
GENERICS="N=8" ./run_sim.sh       # N=8 (64 PEs)
./run_impl.sh                     # Vivado OOC synth + P&R for N=4 (default 4.0 ns)
N=8 ./run_impl.sh                 # Vivado OOC synth + P&R for N=8 (compare Fmax scaling vs Lab 6)
pytest labs/lab10_systolic_gemm   # optional cocotb suite for N=4 and N=8 (from repo root)
```

## Results

Verified with Verilator 5.054 (`-Wall` lint-clean, 0 warnings) and cocotb 2.1 (`pytest` passing for
both `N = 4` and `N = 8`):

```text
N=4 (16 PEs): 172 random+corner tokens + tiled (16x8)@(8x8) bit-exact
peak stream: 64 tokens in 71 cycles (0.901 vec/cycle = 14.4 MACs/cycle, latency=7)
TEST PASSED

N=8 (64 PEs): 174 random+corner tokens + tiled (16x16)@(16x16) bit-exact
peak stream: 64 tokens in 79 cycles (0.810 vec/cycle = 51.8 MACs/cycle, latency=15)
TEST PASSED
```

64 tokens complete in `64 + (2N - 1)` cycles (`71` at `N = 4`, `79` at `N = 8`): exactly 1 vector
per cycle in steady state plus the `2N - 1`-cycle wavefront fill/drain.

*(Note: Vivado `run_impl.sh` has not yet been run on KU5P/VU47P for this lab.)*
