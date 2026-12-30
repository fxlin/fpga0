# NPU Roadmap: From Lab 10's Systolic Kernel to a Programmable LLM Accelerator

Architecture plan extending Labs 0–10 into a **Level-1 programmable FPGA NPU** (*Neural Processing
Unit*; Redwood / FlightLLM class in
[docs/FINDING-fpga-accelerator-design-space.md](docs/FINDING-fpga-accelerator-design-space.md)),
targeting **AMD Alveo U50** first (`akita-fpga-va`, Vitis 2022.1 + XRT) and scaling directly to
**Alveo U55C / AWS EC2 F2** (`VU47P`).

---

## 1. Starting Baseline (Verified on Real Silicon, 2026-12-29)

Labs 0–10 already proved every matrix and memory building block on physical hardware:

| Component | Lab | Measured silicon result | Resources used (Alveo U50) |
|---|---|---|---|
| **Decode GEMV (4-PC HBM2)** | [Lab 9](labs/lab9_hbm_gemv/README.md) | `52.16 GB/s` U50 (`90.6%`), `56.00 GB/s` F2 (`97.2%`), 0 mismatches | `33.5k` LUT (`3.9%`), `32` DSP (`0.5%`), `8` BRAM |
| **Prefill MXU (`N=32`, `USE_DSP=1`, Lab 10b)** | [Lab 10b](labs/lab10b_mxu/README.md) | **`358 MHz`**, **`624.9 GOPS`** W4A8 (`T=64`) / **`602.2 GOPS`** W8A8 (`T=128`), `17.1 W`, `66 °C`, 0 mismatches | **`8.3k` LUT (`0.96%`)**, `1,061` DSP (`17.8%`), `26` URAM (`4.1%`), `0` BRAM |
| **Nonlinearity ROM (`SiLU`)** | [Lab 4](labs/lab4_silu/README.md) | 1-cycle BRAM LUT, bit-exact | `1` RAMB18 |

**Available headroom on Alveo U50** after Lab 10b's `358 MHz` `USE_DSP=1` MXU: **99.0% LUTs**,
**82.2% `DSP48E2`**, **95.9% `URAM288`**, and **100% `BRAM36`**.

**What is missing to become an NPU:**
1. Every projection currently returns `int48`/`int64` to the host CPU for dequantization, norms,
   activations, requantization, and the next launch (`~55 µs` XRT overhead per op).
2. There is no on-chip instruction sequencer to run multi-op / multi-layer programs from a single
   `ap_start`.
3. Attention (`Q @ K^T → Softmax → @ V` + KV-cache) is not yet on chip.

---

## 2. Target NPU Architecture

```text
  Host (Python compiler + XRT)
    │ uploads: (1) packed W4A8 weights in HBM[0..C-1]
    │          (2) statically unrolled 256b program into cmd_sram
    │          (3) input activations into HBM I/O buffer; hits ap_start ONCE
    ▼
  ┌──────────────────────────────────────────────────────────────────────┐
  │  Sequencer (cmd_sram 64 KiB -> Fetch / Decode / Scoreboard / Sync)   │
  └───────┬──────────────────────────┬───────────────────────────┬───────┘
          │                          │                           │
          ▼                          ▼                           ▼
   ┌────────────┐           ┌────────────────┐          ┌────────────────┐
   │ DMA Engine │           │  MXU (Lab 10)  │          │  VPU (Lab 11)  │
   │ HBM <->    │◄─────────►│  N×N DSP48E2   │◄────────►│  N lanes:      │
   │ act/out/KV │           │  W4 (linear) & │          │  RMSNorm, RoPE │
   │  (512b)    │           │  W8 (Q@K, P@V) │          │  SiLU/SwiGLU,  │
   └────────────┘           └───────┬────────┘          │  Add, Softmax, │
                                    │                   │  Dequant/Req8  │
                                    ▼                   └───────┬────────┘
                      ┌─────────────────────────────────────────┴────────┐
                      │   On-Chip URAM Scratchpads (statically slotted)  │
                      │   act_sram (int8)        out_sram (int48/fp16)   │
                      └──────────────────────────────────────────────────┘
```

### Division of labor for loops and tiling

| Loop level | Who runs it? | Mechanism |
|---|---|---|
| **Inner tile loops (`mt, kt, g`)** | **Hardware engines** | Built-in FSMs inside `GEMM` (already in Lab 10), `DMA` (4 KB bursts), and `VPU` (`T × D` stream). One descriptor executes thousands–millions of cycles. |
| **Outer tiling (SRAM overflow)** | **Python compiler (static unrolling)** | When `T`, `K`, or `N_out` exceeds URAM, the compiler emits multiple descriptors with bumped HBM/SRAM slot addresses and schedules `DMA_LOAD(i+1)` overlapped with `GEMM(i)`. |
| **Layer loop & dynamic `seq_len`** | **Unrolled layers** + **runtime `seq_len` field** | 28 layers × ~40–60 ops ≈ `1,500` descriptors × `32 B` = **`48 KiB`** (`2` `URAM288`s). Dynamic KV-cache length `L` is passed as a runtime parameter (or patched before `ap_start`). |

---

## 3. Phased Implementation Plan

### Phase 0 · MXU High-Utilization Upgrade *([Lab 10b](labs/lab10b_mxu/README.md) — Done, verified on U50 silicon)*

Completed and benchmarked on Alveo U50 ([docs/FINDINGS-2026-12-29-u50-systolic-gemm.md](docs/FINDINGS-2026-12-29-u50-systolic-gemm.md#6-lab-10b-silicon-run-double-buffered-w_shadow--pipe_ctrl--runtime-w8a8-358-mhz-6249-gops);
architectural guide in [docs/08-systolic-arrays.md](docs/08-systolic-arrays.md)):

1. **2-level replicated control tree (`PIPE_CTRL=1`):** broke the `322 MHz` `fo = 13,893` `CEA1`
   net → achieved **`358 MHz`** (`733.2 GOPS` peak at `N = 32`).
2. **Wave-pipelined `w_shadow` double-buffering (`DOUBLE_BUF_W=1`) + column-skewed `load_w`:** cut
   minimum tile cadence from `T + 101` to `max(T, 66)` → **`624.9 GOPS`** W4A8 at `64 × 2048 ×
   2048` (**`2.81×`** Lab 10's `222.5 GOPS`, `85.2%` of peak including XRT dispatch) and
   **`323.0 GOPS`** at `32 × 4096 × 4096` (**`2.15×`**).
3. **Runtime `W4A8` / `W8A8` mode (`op_flags[3]`, `CAP` @ `0x70`):** widened `w_reg`/`w_shadow` to
   8 bits inside the existing `DSP48E2` array (**0 extra PE DSPs**) → **`602.2 GOPS`** W8A8 at
   `128 × 1024 × 1024` (0 mismatches), ready for Attention `Q @ K^T` and `P @ V` in Labs 11–12.

### Phase 1 · Vector Processing Unit & On-Chip Requantization *(Lab 11)*

Close the `out_sram → act_sram` loop on chip so consecutive projections never touch the host:

- **Datapath (`N = 32` parallel lanes matching URAM width):**
  - **Dequant + dynamic `int8` requant:** apply per-tensor scale (`S · sx · 2⁻¹⁵`), two-pass
    per-token `absmax` reduction → `1 / amax` LUT → `int8` clip → write directly into `act_sram`.
  - **`RMSNorm`:** `x²` accumulate → `rsqrt` BRAM LUT → multiply by learned `γ` → optional fused
    requant to `int8`.
  - **Elementwise & activations:** `SwiGLU` (Lab 4 `SiLU` BRAM LUT × `up_proj`), residual `add`,
    `RoPE` (sin/cos BRAM LUT pairwise rotation).
  - **`VPU_SOFTMAX`:** causal mask (`j > i → −∞`), `1/√d_h` scale, row `max` → `exp` BRAM LUT →
    row `sum` → reciprocal normalize → `uint8`/`int8` write into `act_sram`.
- **Estimated U50 cost:** `~10–15k` LUTs (`1.5%`), `~64–96` `DSP48E2` (`1.5%`), `~8–16` `BRAM36`.
- **Milestone:** run a complete **Transformer MLP block** (`RMSNorm → Gate/Up → SwiGLU → Down +
  Residual`) 100% inside on-chip URAM on Alveo U50, bit-exact against a Python fixed-point golden
  model.

### Phase 2 · Coarse-Grained Tensor ISA, Sequencer & Python Compiler *(Lab 12)*

Turn the MXU + VPU + DMA into a programmable NPU executing multi-layer models in a **single
`ap_start`**:

- **256-bit (32 B) descriptor format in `cmd_sram` (`2,048 × 256b = 64 KiB` = `2` `URAM288`s):**
  - `DMA_LOAD` / `DMA_STORE`: `hbm_addr`, `sram_slot`, `num_beats`, `target={ACT, OUT, KV}`
  - `GEMM`: `act_slot`, `w_hbm_addr` (or `kv_slot`), `out_slot`, `(T, k_tiles, m_tiles, g_tiles, w_beats, mode_w8)`
  - `VPU_NORM`: `in_slot`, `gamma_slot`, `out_slot`, `(T, D)`
  - `VPU_ACT`: `in0_slot`, `in1_slot`, `out_slot`, `op={SILU, SWIGLU, ADD, ROPE, REQUANT}`, `scale_imm`
  - `VPU_SOFTMAX`: `in_slot`, `out_slot`, `(T, L, causal_mask, scale_imm)`
  - `SYNC` / `HALT`: wait bitmask over `{DMA_RD, DMA_WR, MXU, VPU}` for async engine overlap
- **Sequencer RTL (~150–200 lines SV, ~500 LUTs):** fetch → decode → issue to idle engine queue →
  barrier stall on `SYNC` bitmask.
- **Python compiler (`npu_compile.py`):** lowers a PyTorch/NumPy model graph into packed HBM
  weights, static `act_sram` / `out_sram` slot assignments, and a flat descriptor binary.
- **Attention in Phase 2 (short context `L ≤ 512–1024`):** compiled directly into three existing
  instructions: `GEMM(W8): S = Q K^T` → `VPU_SOFTMAX: P = softmax(S)` → `GEMM(W8): O = P V`.
- **Milestone:** run full **`TinyLLM`** (all layers, including Attention) end-to-end on Alveo U50
  in **1 `ap_start` per step** (eliminating `55 µs × N_ops` XRT dispatch overhead), generating the
  exact Shakespeare text.

### Phase 3 · Long-Context FlashAttention & Real SLM Scaling *(Lab 13)*

Scale from `TinyLLM` to real open-weight SLMs (`Qwen3-0.6B`, `Llama-3.2-1B`) at `L = 4K–32K`:

1. **Tiled FlashAttention (`VPU_ONLINE_SOFTMAX` + `VPU_RESCALE_ACC`):** compiler loops over
   `B_k = 64–128` KV blocks so the $T \times L$ score matrix is never materialized in SRAM or
   spilled to HBM; dynamic KV-cache rows append directly into HBM (`int8` KV).
2. **Scale MXU & HBM bandwidth:**
   - **Prefill / batched decode:** build-time `N = 64` MXU (`4,096` `DSP48E2` = `69%` U50 / `45%`
     F2 → **`~2.5–3+ TOPS`** W4A8), or 2×-packed `DSP48E2`
     ([docs/FINDING-u55c-dsp-tutorial.md](docs/FINDING-u55c-dsp-tutorial.md)).
   - **Batch-1 decode & KV-cache:** widen `m_axi_w` from `1` to `4–16` HBM2 PCs (reusing Lab 9's
     multi-PC row sharding for `52–200+ GB/s` on U50 and `56–350+ GB/s` on U55C / F2).
3. **Optional dynamic control upgrade:** if PagedAttention block tables or MoE routing are needed
   later, swap the 150-line sequencer for a tiny embedded RISC-V / MicroBlaze issuing the **exact
   same** engine descriptors underneath.
- **Milestone:** end-to-end `Qwen3-0.6B` / `Llama-3.2-1B` prefill + decode on Alveo U50 (and
  U55C / AWS F2), benchmarked in tok/s, TTFT, and tok/s/W against GPU baselines.

---

## 4. Execution Status & Order

1. **~~Phase 0 (Lab 10b: `PIPE_CTRL` + `w_shadow` double-buffering + `mode_w8`)~~** — **Done**
   (`358 MHz`, `624.9 GOPS` W4A8 / `602.2 GOPS` W8A8 on U50, `0.96%` LUT).
2. **Phase 1 (Lab 11: VPU + Requant)** + **Phase 2 (Lab 12: Sequencer + `TinyLLM` end-to-end)** —
   closes the on-chip `out_sram → act_sram` loop and proves the complete programmable NPU on U50.
3. **Phase 3 (Lab 13: FlashAttention + `N = 64` / multi-PC HBM + `Qwen3-0.6B`)** — scales to
   production SLM workloads.
