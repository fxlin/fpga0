# 08 · Systolic arrays and MXU design on FPGAs

Read alongside **Lab 10** ([`labs/lab10_systolic_gemm`](../labs/lab10_systolic_gemm/README.md)) and
**Lab 10b** ([`labs/lab10b_mxu`](../labs/lab10b_mxu/README.md)). Builds on
[02-fpga-memory.md](02-fpga-memory.md), [03-llm-on-fpga-math.md](03-llm-on-fpga-math.md),
[05-hbm.md](05-hbm.md), and [06-fpga-timing.md](06-fpga-timing.md).

An **MXU** (*Matrix Multiply Unit*) is the 2D **systolic array** at the heart of Google TPUs, AWS
Trainium/Inferentia, and compute-bound FPGA LLM accelerators. In a systolic array, a regular grid of
identical **PEs** (*Processing Elements*, each performing one **MAC**, *multiply-accumulate*, per
clock) pumps operands rhythmically from neighbor to neighbor through local registers — eliminating
global broadcast wires and wide reduction trees.

---

## 1. Why systolic arrays win for GEMM (and lose for batch-1 GEMV)

A linear layer with weight matrix $W \in \mathbb{Z}^{N_{\text{out}} \times K}$ (matching PyTorch
`nn.Linear` and Labs 3–10) and $T$ input token vectors $X \in \mathbb{Z}^{T \times K}$ computes:

$$Y = X W^T, \qquad Y[t, n] = \sum_{k=0}^{K-1} X[t, k] \cdot W[n, k]$$

- **Batch-1 decode (`T = 1`, GEMV):** every weight is read from **HBM** (*High Bandwidth Memory*),
  used once, and discarded. Performance is strictly memory-bandwidth bound; a 1D multi-channel
  adder-tree engine (Lab 9) saturates HBM directly.
- **Prefill and batched decode (`T ≫ 1`, GEMM):** each weight is reused across all $T$ tokens.
  Scaling a 1D adder tree to hundreds of parallel MACs hits two walls: wide fan-out to broadcast
  inputs and a deep reduction tree whose routing delay crushes **Fmax** (*maximum clock frequency*,
  dropping from `454 MHz` at `P = 8` to `252 MHz` at `P = 64` in Lab 6).
- **2D systolic array ($R \times C$ PEs):** executes $R \cdot C$ MACs/cycle from only $R + C$ edge
  connections. Every internal wire spans one adjacent PE hop through a register, so critical-path
  delay stays constant as the array grows from `16` to `4,096+` PEs.

Peak compute throughput (1 MAC = 2 ops: 1 multiply + 1 add):

$$\text{GOPS}_{\text{peak}} = 2 \cdot R \cdot C \cdot f_{\text{clk}}$$

At `32 × 32` (`1,024` PEs) and `358 MHz` (Lab 10b on Alveo U50), $\text{GOPS}_{\text{peak}} =
2 \times 1{,}024 \times 0.358 = \mathbf{733.2\text{ GOPS}}$.

---

## 2. Dataflow taxonomy: WS vs. OS vs. IS

A GEMM has three tensors — activations $X$, weights $W$, and output partial sums $Y$. A 2D systolic
dataflow is defined by which one stays **stationary** inside each PE register while the other two
move across the grid:

| Dataflow | Stays in PE | Moves horizontally | Moves vertically | Strengths | Weaknesses |
|---|---|---|---|---|---|
| **Weight-Stationary (WS)** *(TPU, Lab 10/10b)* | $W[n, k]$ | Activations $X[t, k]$ | Partial sums $Y[t, n]$ | Zero broadcast; vertical `psum` maps directly to FPGA `DSP48E2` hard cascade (`PCIN → PCOUT`); handles arbitrary $T$ seamlessly | Needs weight-load phase (solved by double-buffering); requires bottom-edge RMW accumulator when $K > R$ |
| **Output-Stationary (OS)** *(Gemmini default)* | Accumulator $Y[t, n]$ | Activations $X[t, k]$ | Weights $W[n, k]$ | Accumulator stays local (zero external partial-sum RMW across $K$); great for long $K$ and small $T$ | Each PE needs a wide `32–48`-bit local accumulator + drain path; breaks `DSP48E2` vertical `PCIN → PCOUT` cascade; `T < R` leaves rows idle |
| **Input-Stationary (IS)** | Activations $X[t, k]$ | Weights $W[n, k]$ | Partial sums $Y[t, n]$ | Reuses activations across huge output channels ($N_{\text{out}} \gg T$) | Same reload overhead as WS, but $X$ is typically much smaller than $W$ in LLM inference |

**Why Lab 10 / Lab 10b choose WS:**
1. **Direct match to AMD `DSP48E2` silicon:** UltraScale+ DSP slices are arranged in tall vertical
   columns connected by dedicated hardwired `48`-bit `PCIN → PCOUT` cascade wires
   ([FINDING-u55c-dsp-tutorial.md](FINDING-u55c-dsp-tutorial.md)). Passing `p_in → p_out` top-to-bottom
   in `pe_ws` maps straight onto that cascade without touching general routing fabric.
2. **Narrow PE state:** each PE holds only a 4-bit or 8-bit stationary weight (plus a 4/8-bit shadow
   register when double-buffered), while full `48`-bit accumulation and quantization scaling live
   once per column at the bottom edge rather than inside all $R \cdot C$ PEs.
3. **Arbitrary token count $T$:** tokens stream continuously through the grid; $T$ does not have to
   match a hardware array dimension.

```text
                       w_in, p_in (from PE above)
                             │
                             ▼
                 ┌───────────────────────┐
   a_in (left) ─►│  w_reg (stationary)   ├─► a_out (right, +1 cycle)
                 │  p_out <= p_in + a*w  │
                 └───────────┬───────────┘
                             │
                             ▼
                       w_out, p_out (to PE below)
```

---

## 3. Array geometry ($R \times C$): square vs. rectangular

An MXU does **not** have to be square. Any $R \times C$ grid works:
- **$R$ (rows)** tiles the reduction dimension $K$ (each column reduces $R$ terms top → bottom).
- **$C$ (columns)** tiles the output-channel dimension $N_{\text{out}}$ (each column produces one
  output neuron $Y[t, n]$).

### Why square ($R = C$) is the common default

- **Minimum total edge width:** for a fixed PE budget $A = R \cdot C$, total boundary ports $R + C$
  is minimized at $R = C$ (AM-GM inequality).
- **Symmetric system integration:** when $R = C = N$, activation SRAM (`act_sram`), output SRAM
  (`out_sram`), and downstream **VPU** (*Vector Processing Unit*, Lab 11) all share the same $N$-lane
  width. Layer outputs and attention transposes ($Q K^T$, $P V$) feed back into the MXU without
  re-packing.

### When rectangular ($R \neq C$) wins

Left-edge and bottom-edge costs are **not** symmetric in a quantized WS MXU:
- **Left edge (scales with $R$):** `int8` activations (`8R` bits/cycle), input skew registers
  ($4R(R-1)$ bits), and weight-shift depth ($R$ cycles).
- **Bottom edge (scales with $C$):** `int24` partial sums (`24C` bits/cycle), output deskew
  registers ($12C(C-1)$ bits — $3\times$ wider per element than input skew), $C$ scale-multiplier
  DSPs, and `int48` **RMW** (*Read-Modify-Write*) accumulator SRAM (`48C` bits/cycle).

Comparing four `1,024`-PE shapes (`733.2 GOPS` peak @ `358 MHz`, W4A8 `G = 128`, double-buffered):

| Shape ($R \times C$) | Edge sum ($R + C$) | Min cadence ($2R + 2$) | `act_sram` ($8R$ b) | `out_sram` ($48C$ b) | Scale DSPs ($C$) | Skew + deskew bits | RMWs per $G=128$ group | Sweet spot |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`16 × 64`** *(short & wide)* | `80` | **`34` cyc** | `128 b` | `3,072 b` | `64` | `49.3 kb` | `8` | Small $T$ (hits ~100% util at $T \ge 34$) |
| **`32 × 32`** *(square, Lab 10b)* | **`64`** | `66` cyc | `256 b` | `1,536 b` | `32` | **`15.9 kb`** | `4` | Balanced prefill + symmetric SRAM/VPU |
| **`64 × 16`** *(tall & narrow)* | `80` | `130` cyc | `512 b` | `768 b` | `16` | `19.0 kb` | `2` | Large $T$; cheap bottom edge & low RMW |
| **`128 × 8`** *(full-group column)* | `136` | `258` cyc | `1,024 b` | `384 b` | `8` | `66.4 kb` | **`1`** | Zero intra-group scale RMW; very large $T$ |

Four practical rules for choosing $R$ and $C$:
1. **Small-batch / short-prefill $T$ favors shorter $R$:** double-buffered tile cadence depends on
   **height $R$ alone** ($2R + 2$, Section 5), not width $C$. Halving $R$ from `32` to `16` cuts the
   full-utilization $T$ threshold in half (`66 → 34`).
2. **SRAM and scale-DSP budgets favor taller $R$:** widening $C$ expands `out_sram` (`48` b/col),
   output deskew storage ($O(C^2)$), and scale DSPs linearly.
3. **Model & quantization alignment:** pick $R$ dividing the weight group size ($G = 128$) and $C$
   dividing projection widths and attention head dimension ($d_h = 64$ or `128`) so boundary tiles
   never waste lanes.
4. **Physical silicon alignment:** UltraScale+ `DSP48E2` columns run vertically in strips of 24–48
   DSPs per clock region, and each **URAM288** (*UltraRAM*) port is `72` bits wide. Real silicon
   often picks rectangular tiles for these exact reasons — e.g., NVIDIA Tensor Cores (`m16n8k16`,
   `m16n8k32`) and Intel AMX (`16 × 64` for `int8`).

---

## 4. Wavefront timing, skewing, and tiling

Because activations step one column right per cycle and partial sums step one row down per cycle,
operands must meet at `PE[r][c]` on the exact same cycle:

- **Input skew (left edge):** delay activation row $r \in [0, R-1]$ by $r$ cycles. Token $t$'s
  element $X[t, r]$ reaches `PE[r][c]` on cycle $t + r + c$ — the exact cycle `PE[r-1][c]`'s partial
  sum arrives from above.
- **Output deskew (bottom edge):** column $c \in [0, C-1]$ finishes at `PE[R-1][c]` on cycle
  $t + R + c$. Delaying column $c$ by $(C - 1) - c$ cycles aligns all $C$ elements of $Y[t, :]$ onto
  the same output cycle.
- **Pipeline latency:** $R + C - 1$ cycles (`2N - 1` when square: `7` cycles at `N = 4`, `63` at
  `N = 32`).
- **Steady-state throughput:** `1` aligned $C$-element output vector per cycle ($R \cdot C$
  MACs/cycle).

```text
  Cycle (t = 0 enters row 0):
         col 0    col 1    col 2    col 3
  row 0:  t=0 ───► t=1 ───► t=2 ───► t=3       (0-cycle input skew)
           │        │        │        │
  row 1:  t=1 ───► t=2 ───► t=3 ───► t=4       (1-cycle input skew)
           │        │        │        │
  row 2:  t=2 ───► t=3 ───► t=4 ───► t=5       (2-cycle input skew)
           │        │        │        │
  row 3:  t=3 ───► t=4 ───► t=5 ───► t=6       (3-cycle input skew)
           ▼        ▼        ▼        ▼
  deskew: +3 cyc   +2 cyc   +1 cyc   +0 cyc   ──► all 4 cols of Y[0, :] emerge on cycle 7 (2N-1)
```

### Tiling large matrices (`K ≫ R`, `N_out ≫ C`)

Real LLM projections (`K, N_out ∈ [1024, 8192+]`) decompose into $R \times C$ weight tiles:

```text
for nt in 0 .. (N_out / C) - 1:          // output-channel tile (owns one out_sram slice)
    for kt in 0 .. (K / R) - 1:          // reduction tile (accumulates into same out_sram slice)
        load weight tile W[nt, kt] into PE grid (transposed: col c holds W[nt*C + c, kt*R ..])
        stream all T tokens of X[:, kt] from act_sram through MXU
        scale bottom-edge psums and accumulate into out_sram[t, nt]:
            kt == 0: overwrite out_sram[t, nt]
            kt >  0: read-modify-write out_sram[t, nt] += scaled_psum
```

Keeping `kt` as the inner loop means `out_sram` only needs space for the current output slice (or
all $T \times N_{\text{out}}$ when chained to an on-chip VPU) and every token vector $X[t, kt]$ is
read sequentially from `act_sram` at 1 beat/cycle.

**Why `W` is stored transposed in HBM:** `PE[r][c]` holds `W[c, r]`. Shifting weights top-to-bottom
fills `r = R-1` first and `r = 0` last, so the offline packer ([`pack_gemm.py`](../labs/lab10b_mxu/pack_gemm.py))
stores each weight tile in column-major order of $W$ (rows of $W^T$ from `r = R-1` down to `0`).
The hardware **DMA** (*Direct Memory Access*) reads one contiguous `512`-bit HBM burst with zero
on-chip transpose buffer.

---

## 5. Eliminating tile bubbles: double-buffering and the three regimes

### The single-buffered bubble (Lab 10)

When `w_reg` both shifts new weights (`load_w = 1`) and feeds the multiplier (`load_w = 0`), the
array cannot load tile $i+1$ until tile $i$'s last token has fully drained through all $R + C - 1$
stages, and cannot start tile $i+1$'s compute until $R$ new weight rows have shifted in:

$$\text{cycles/tile}_{\text{single-buf}} = T + \underbrace{(R + C - 1)}_{\text{drain}} + \underbrace{R}_{\text{shift}} + \text{pipe overhead} \approx T + 2R + C$$

At `N = 32` (`T + 101` cycles in Lab 10 pipelined), `T = 64` achieves only $64 / 165 = 38.8\%$ PE
utilization (`222.5 GOPS` out of `659.5 GOPS` peak).

### Wave-pipelined `w_shadow` double-buffering (Lab 10b)

Adding a background shadow register `w_shadow` per PE removes the drain and shift stall with **zero
combinational mux** on the MAC multiplier input ([`pe_ws.sv`](../labs/lab10b_mxu/rtl/pe_ws.sv)). On
`USE_DSP = 1`, this matches `DSP48E2`'s built-in `B1 → B2` dual input registers and `BCIN → BCOUT`
cascade directly inside the DSP silicon
([FINDING-u55c-dsp-tutorial.md](FINDING-u55c-dsp-tutorial.md#internal-pipeline-and-double-buffered-shadow-registers)):

1. **Concurrent shadow shift:** `load_w` shifts the next tile's weights top → bottom through
   `w_shadow` while the current tile computes out of `w_reg`.
2. **Diagonal pre-swap (`swap_in`):** a 1-bit `swap_in` pulse rides horizontally alongside `in_a`
   (receiving the exact same $r$-cycle row skew and $c$-cycle horizontal hops). Asserting `in_swap`
   on token `T - 1` of the outgoing tile executes `w_reg <= w_shadow` on the same clock edge that
   finishes token `T - 1` — so token `0` of the new tile immediately sees the new weight on the very
   next cycle with **zero bubble**.
3. **Column-skewed `(load_w, w_in[c])`:** `swap_in` reaches `PE[r][c]` on cycle $t_{\text{swap}} + r + c$.
   - Without column skew, `load_w` would have to wait for the far corner `PE[R-1][C-1]` to swap
     ($R + C - 1$ cycles) before shifting $R$ rows, capping minimum tile cadence at $\approx 2R + C$
     (`3N = 96` cycles at `N = 32`).
   - Delaying column $c$'s `load_w` and `w_in[c]` by $c$ cycles along the top edge (implemented in
     compact **SRL**, *Shift Register LUT*, primitives) matches the diagonal swap wavefront. Every
     column $c$ finishes swapping its bottom row `PE[R-1][c]` at $t_{\text{swap}} + (R - 1) + c$,
     starts shifting its next `w_shadow` at $t_{\text{swap}} + R + 1 + c$, and finishes loading all
     $R$ rows at $t_{\text{swap}} + 2R + 1 + c$ — right before the next tile's `swap_in` arrives at
     `PE[0][c]` on cycle $t_{\text{next\_swap}} + c$. The $c$ cancels out:

$$\text{min cadence}_{\text{double-buf}} = 2R + 2$$

At `N = 32`, minimum tile cadence drops from `T + 101` to **`max(T, 66)`**, jumping measured U50
utilization at `T = 64` from `38.8%` (`222.5 GOPS`) to **`85.2%` of peak (`624.9 GOPS` including
XRT host dispatch, `95.4%` pure array utilization in simulation)**.

```text
  Single-buffered (Lab 10, N=32, T=64): 165 cyc/tile (38.8% util)
  |── compute tile 0 (64) ──|── drain + shift tile 1 (101) ──|── compute tile 1 (64) ──|

  Double-buffered + col-skewed load_w (Lab 10b, N=32, T=64): 66 cyc/tile (95.4% util)
  compute: |── tile 0 (64) ──|··|── tile 1 (64) ──|··|── tile 2 (64) ──|   (·· = 2 cyc @ T=64; 0 @ T≥66)
  w_shadow:|  cool(33) | ld 1 (32) |  cool(33) | ld 2 (32) |  cool(33) |
                       ▲swap 0→1               ▲swap 1→2
```

### The three performance regimes

With double-buffering, steady-state cycles per $R \times C$ tile are governed by three bounds:

$$\text{cycles/tile} = \max\!\left(\underbrace{T}_{\text{compute-bound}},\quad \underbrace{2R + 2}_{\text{cadence-bound}},\quad \underbrace{\frac{R \cdot C \cdot b_w}{B_{\text{HBM}}}}_{\text{HBM-bound}}\right)$$

where $b_w$ is bytes/weight (`0.5156 B/w` for W4A8 @ `G = 128`, `1.0 B/w` for W8A8) and
$B_{\text{HBM}}$ is sustained HBM weight bandwidth in bytes/cycle (`1` U50/F2 **PC**,
*pseudo-channel*, at `14.4 GB/s` delivers $14.4 / 0.358 = 40.2\text{ B/cycle}$ at `358 MHz`):

| Configuration (`358 MHz`, 1 HBM PC = `40.2 B/cyc`) | Shift cadence ($2R + 2$) | HBM fetch (W4A8) | HBM fetch (W8A8) | Bottleneck at `T = 64` | Bottleneck at `T = 1` (decode) |
|---|---:|---:|---:|---|---|
| **`32 × 32` (`1,024` PEs, Lab 10b)** | `66` cyc | `13.1` cyc | `25.5` cyc | Compute/cadence (`66` cyc) | Cadence (`1.5%` util) |
| **`64 × 64` (`4,096` PEs)** | `130` cyc | `52.5` cyc | `101.8` cyc | Cadence (`130` cyc) | Cadence (`0.8%` util) |
| **`128 × 128` (`16,384` PEs)** | `258` cyc | `210.1` cyc | **`407.4` cyc** | HBM-bound in W8A8 (needs 2–4 PCs) | HBM-bound |

Two key takeaways:
1. A single `512`-bit HBM PC (`14.4 GB/s`) easily feeds both `32 × 32` and `64 × 64` MXUs in W4A8
   and W8A8 (Lab 10b draws only `2.52 GB/s` at `624.9 GOPS` W4A8). Multi-PC weight sharding only
   becomes necessary beyond `N = 64` (or if `DSP48E2` 2× INT8 packing doubles MACs/DSP).
2. At `T = 1`, even a double-buffered `32 × 32` MXU stalls `65` of every `66` cycles — which is why
   an LLM accelerator pairs a systolic MXU (prefill / batched decode) with a multi-PC GEMV path
   (Lab 9, batch-1 decode) or batches $T \ge 2R + 2$.

---

## 6. Quantization (`W4A8`) and runtime `W8A8` attention

### Keeping PEs narrow via integer distributivity

In [`common/quant.py`](../common/quant.py), W4A8 weights share one `uint16` scale $m[n, g]$ per
group of $G = 128$ reduction elements. Whenever $R$ divides $G$ ($G = \text{BPG} \cdot R$, e.g.,
$\text{BPG} = 4$ at $R = 32$), integer multiplication distributes with **zero rounding error**:

$$\left(\sum_{j=0}^{\text{BPG}-1} p_{\text{tile}}[t, n, g\cdot\text{BPG} + j]\right) \cdot m[n, g] = \sum_{j=0}^{\text{BPG}-1} \Big(p_{\text{tile}}[t, n, g\cdot\text{BPG} + j] \cdot m[n, g]\Big)$$

That lets the $R \times C$ PE grid stay purely narrow integer (`int4 × int8 → 24`-bit vertical
`psum`), while only **$C$ bottom-edge `DSP48E2` multipliers** compute `psum_24b × m_16b` and
accumulate into `48`-bit `out_sram` — avoiding an extra partial-sum buffer and keeping PE bit-width
independent of `ACC_W = 48`.

### Bit-width sizing

- **PE product:** `int8 × int4` is `12` bits (`[-896, 1024]`); `int8 × int8` is `16` bits
  (`[-16,256, 16,384]`).
- **Vertical partial sum (`ACC_W = 24`):** summing $R$ signed `int8 × int8` products reaches at most
  $R \cdot 16{,}384$, fitting safely in signed `24` bits ($[-2^{23}, 2^{23}-1]$) for all $R \le 256$.
- **Accumulator SRAM (`48` bits):** `24`-bit `psum` × `16`-bit `m` = signed `41`-bit product,
  leaving `7` guard bits (up to `128` group accumulations = `K = 16,384` worst-case, far more in
  practice).

### Free runtime `W8A8` for Attention (`Q @ K^T` and `P @ V`)

Transformer linear layers use `W4A8` weights, but self-attention multiplies two `int8` activation
matrices (`W8A8`, `scale = 1`). Because a `DSP48E2` multiplier is natively `27 × 18` bits, widening
`w_reg` and `w_shadow` from `4` to `8` bits costs **0 extra PE DSPs** — only `4` extra flip-flops
per PE and a mux in the weight gearbox (`op_flags[3]` in Lab 10b). Measured on Alveo U50:
**`602.2 GOPS`** `W8A8` (`128 × 1,024 × 1,024`, 0 mismatches) on the exact same `358 MHz` bitstream.

---

## 7. FPGA physical implementation: LUT vs. DSP, SLR congestion, and timing walls

Systolic arrays look trivial in RTL, yet real silicon Fmax and routability are dominated by four
physical effects observed directly on Alveo U50
([FINDINGS-2026-12-29-u50-systolic-gemm.md](FINDINGS-2026-12-29-u50-systolic-gemm.md)):

### 1. LUT (`USE_DSP = 0`) vs. `DSP48E2` (`USE_DSP = 1`)

Each `int4 × int8` PE can run in fabric **LUTs** (*Look-Up Tables*) + `CARRY8` chains or in a hard
`DSP48E2` slice (`N = 32`, `1,024` PEs, Alveo U50):

| Metric | `USE_DSP = 0` (`SLR1`, `225 MHz`) | `USE_DSP = 1` (`SLR0`, `225 MHz`) | Lab 10b `USE_DSP = 1` (`SLR0`, **`358 MHz`**) |
|---|---:|---:|---:|
| **Kernel LUTs** (`%` of 871,680) | `56,004` (`6.43%`) | `5,413` (`0.62%`) | **`8,338` (`0.96%`)** |
| **Kernel `CARRY8`** | `7,068` (`6.49%`) | `84` (`0.08%`) | **`98` (`0.09%`)** |
| **Kernel FFs** | `40,296` (`2.31%`) | `14,200` (`0.81%`) | `19,741` (`1.13%`) |
| **Kernel `DSP48E2`** (`%` of 5,952) | `36` (`0.60%`) | `1,060` (`17.8%`) | `1,061` (`17.8%`) |
| **Kernel `URAM288` / `BRAM36`** | `26` / `0` | `26` / `0` | `26` / `0` |
| **Board power / FPGA °C** | `17.4 W` / `66 °C` | `17.6 W` / `65 °C` | `17.1 W` / `66 °C` |

- **`USE_DSP = 1`** uses `10×` fewer LUTs and `84×` fewer `CARRY8`s, leaving `99%` of chip LUTs
  free for VPU, DMA, and sequencer logic, and enables `W8A8` for free. (For reclaiming the remaining
  unused bits in `DSP48E2` via 2× INT8 packing or Versal `DSP58` 3× INT8 mode, see
  [FINDING-u55c-dsp-tutorial.md](FINDING-u55c-dsp-tutorial.md).)
- **`USE_DSP = 0`** preserves DSPs (useful when combining a LUT W4A8 array with DSP-heavy engines or
  scaling past the chip's DSP count), but watch **SLR** (*Super Logic Region*) routing congestion.

### 2. SLR0 HBM corridor congestion

On Alveo U50 / U55C / AWS F2, all HBM AXI ports and the platform shell's `axi_regslice` corridor
live in **SLR0**. Placing a dense LUT/CARRY8 array (`USE_DSP = 0`, `N ≥ 32`) unpinned in SLR0 caused
level-5 routing congestion and an unroutable overlap with shell nets; pinning the kernel to **`SLR1`**
(`slr=<cu>:SLR1`) dropped congestion to zero and closed timing with `+0.252 ns` slack. By contrast,
`USE_DSP = 1` routes cleanly inside SLR0 because MACs sit in dedicated DSP columns rather than fabric
LUTs. Scaling to `N = 64` (`4,096` DSPs on U50's `5,952` total) spans both SLR0 and SLR1, requiring
pipeline registers across **SLL** (*Super Long Line*) die crossings.

### 3. Boundary pipelining (URAM `OREG` & gearbox registers)

The interior of a systolic array rarely limits Fmax first — its **edges** do. In Lab 10's initial
`225 MHz` U50 build, the critical path (`4.276 ns`) was not PE-to-PE; it was an unregistered
`URAM288` read (`1.272 ns`) feeding straight into row 0's `DSP48E2` (`1.405 ns`) across a `fo = 70`
sign-extension net (`1.599 ns`). Adding three boundary pipeline stages — `act_sram` URAM output
register (**`OREG`**), registered weight-gearbox outputs, and `out_sram` `OREG` + registered RMW
writeback — pushed achieved U50 clock from **`225 MHz` → `322 MHz` (`+43%`)** at zero extra DSPs
or URAMs.

### 4. Breaking global control fan-out (`PIPE_CTRL`)

A systolic array has no data broadcast, but **control signals** (`rst`, `comp_en`, `load_w`) still
touch every PE. Unlike the clock (`ap_clk`), which rides a dedicated low-skew global clock network,
a **clock-enable (`CE`)** is an ordinary logic signal routed over general-purpose fabric wires. At
`322 MHz`, Lab 10 hit a hard routing wall: a single `LUT1` inverter (`~sys_load_w_q`, which blocked
Vivado's automatic FF replication) drove `DSP48E2.CEA1` and PE registers across all `1,024` PEs
(`fo = 13,893`, `2.791 ns` wire delay = `96.1%` of the path).

```systemverilog
// Bug: single inverted control net fans out to 1,024 DSP48E2.CEA1 pins (fo=13,893 -> 322 MHz cap)
wire comp_en = !load_w;

// Fix (Lab 10b PIPE_CTRL=1): 2-level registered tree, max 16 PEs per leaf FF (-> 358+ MHz)
(* dont_touch = "true" *) logic [N_CLUST-1:0] comp_en_l1;
(* dont_touch = "true" *) logic               comp_en_l2 [N_RGRP][N];
```

Aligning edge data inputs (`in_a`, `w_in`, `in_valid`, `in_swap`) with the same 2-cycle control
pipeline keeps timing bit-identical while cutting control fan-out by `~900×`. That single change,
paired with `DOUBLE_BUF_W`, pushed Lab 10b to **`358 MHz` (`624.9 GOPS` W4A8, `602.2 GOPS` W8A8)**
— shifting the critical path entirely out of the systolic array into the `tile_q` controller.

### 5. Pushing past `400 MHz` (`MREG` inside `pe_ws`)

Lab 10b uses a 1-cycle `DSP48E2` MAC (`PREG` only, `MREG = 0`, `~1.4 ns` multiplier + ALU), which
closes cleanly up to `~360–400 MHz` on `-2` UltraScale+. Reaching `450–500+ MHz` requires enabling
the internal multiplier register (`MREG = 1`, 2-cycle MAC latency) and delaying `a_out` by 1 extra
cycle so horizontal and vertical wavefronts stay synchronized.

---

## 8. Connecting the MXU into a full NPU

An isolated MXU still pays `~50 µs` of host **XRT** dispatch overhead per projection (visible in Lab
10b's `64 × 128 × 128` attention test). Turning the MXU into a programmable LLM **NPU**
([PLAN-npu-roadmap.md](../PLAN-npu-roadmap.md)) adds three blocks around the same URAM scratchpads:

1. **VPU (Lab 11):** $C$ parallel vector lanes reading `out_sram` (`int48`), performing dequantize,
   `RMSNorm`, `SwiGLU` / `SiLU` (Lab 4), `RoPE`, residual add, `Softmax`, and dynamic `int8`
   requantization directly back into `act_sram` — eliminating host round-trips between layers.
2. **Command Sequencer (Lab 12):** fetches `256`-bit descriptors (`DMA`, `GEMM`, `VPU`, `SYNC`) from
   on-chip `cmd_sram` to execute an entire multi-layer Transformer from a single `ap_start`.
3. **Overlap via `SYNC` barriers:** while the MXU computes projection $i$ out of `act_sram` slot A,
   the DMA engine prefetches weights/activations into slot B and the VPU drains slot C — keeping the
   MXU continuously in the compute-bound regime.
