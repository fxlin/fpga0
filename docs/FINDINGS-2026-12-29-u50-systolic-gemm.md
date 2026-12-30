# Lab 10 Alveo U50 Systolic GEMM Run Findings: LUT vs. `DSP48E2` & Clock-Frequency Limits (2026-12-29)

Real-silicon evaluation of Lab 10's build-time-parameterized $N \times N$ **W4A8 weight-stationary
systolic GEMM kernel** ([`labs/lab10_systolic_gemm`](../labs/lab10_systolic_gemm/README.md)) on
the local **AMD Alveo U50** (`akita-fpga-va`, `xcu50-fsvh2104-2-e`, Vitis 2022.1, platform
`xilinx_u50_gen3x16_xdma_5_202210_1`).

Both `N = 32, SRAM_DEPTH = 4096` variants (`USE_DSP = 0` LUT PEs and `USE_DSP = 1` `DSP48E2` PEs,
`1,024` PEs = `460.8 GOPS` peak @ 225 MHz) closed timing at **225 MHz** with **0 failing
endpoints** and passed all on-board tests with **0 mismatches** against
[`common/quant.py`](../common/quant.py) `gemv_w4a8_golden`.

---

## 1. Architecture & Memory Mapping

- **Compute:** $32 \times 32$ weight-stationary systolic array (`W_BITS = 4`, signed `int4 × int8 →
  24`-bit vertical `psum`), followed by `32` bottom-edge `DSP48E2` column scale multipliers
  (`psum_24b × m_16b → 41b`) and a 3-stage `48`-bit Read-Modify-Write accumulator into `out_sram`.
- **On-chip SRAM (`26` `URAM288`, `0` `BRAM36`):** `act_sram` (`4096 × 256b` = `4` URAMs, `128 KiB`)
  and `out_sram` (`4096 × 1536b` = `22` URAMs, `768 KiB`), supporting up to `T = 32, 4096 × 4096`
  or `T = 16, 8192 × 8192` in one kernel call.
- **Off-chip HBM2:** `m_axi_w → HBM[0]` streams dense beat-aligned W4A8 weights + `uint16` group
  scales (`4.125 b/w` @ `G = 128`) via Lab 9's `axi_rd_dma_512`; `m_axi_io → HBM[1]` stages `X`
  into `act_sram` and drains `out_sram` to `Y` under `op_flags` (`bit0 = LOAD_ACT`,
  `bit1 = COMPUTE`, `bit2 = STORE_OUT`). During `COMPUTE` (`0x2`), `m_axi_io` is completely idle.

---

## 2. LUT (`USE_DSP=0`) vs. `DSP48E2` (`USE_DSP=1`) on Real Silicon

| Metric | `USE_DSP=0` (LUT PEs, `SLR1`) | `USE_DSP=1` (`DSP48E2` PEs, `SLR0`) | Ratio (`LUT / DSP`) |
|---|---:|---:|---:|
| **Build wall time (`v++ -l`)** | `49m11s` (`JOBS=32`) | `52m49s` (`JOBS=16`) | — |
| **Achieved kernel / HBM clock** | `225 / 450 MHz` | `225 / 450 MHz` | `1.00×` |
| **Kernel `WNS` (`clk_kernel_00`)** | **`+0.252 ns`** (`~238.5 MHz` est.) | `+0.071 ns` (`~228.7 MHz` est.) | — |
| **Chip `WNS` (`hbm_aclk`) / `WHS`** | `+0.054 ns` / `+0.009 ns` | `+0.055 ns` / `+0.009 ns` | — |
| **Failing endpoints** | **0 / 614,980** | **0 / 631,664** | — |
| **Kernel LUTs** (`%` of 871,680) | `56,004` (`6.43%`) | **`5,413` (`0.62%`)** | **10.3×** |
| **Kernel `CARRY8`** (`%` of 108,960) | `7,068` (`6.49%`) | **`84` (`0.08%`)** | **84.1×** |
| **Kernel FFs** (`%` of 1,743,360) | `40,296` (`2.31%`) | **`14,200` (`0.81%`)** | **2.84×** |
| **Kernel `LUTRAM` / `SRL`** | `2,680` (`1,758 + 922`) | `2,640` (`1,758 + 882`) | `1.02×` |
| **Kernel `URAM288` / `BRAM36`** | **`26` (`4.06%`) / `0`** | **`26` (`4.06%`) / `0`** | `1.00×` |
| **Kernel `DSP48E2`** (`%` of 5,952) | **`36` (`0.60%`)** | `1,060` (`17.81%`) | `0.034×` |
| **SLR placement / SLL crossing** | `SLR1` (`4,460 / 23,040` = `19.4%` SLL) | `SLR0` (local to HBM) | — |
| **Board power / `Vccint` / FPGA °C** | `17.39 W` / `7.47 W` / `66 °C` | `17.58 W` / `6.71 W` / `65 °C` | — |

**SLR routing-congestion finding:** an initial unpinned `USE_DSP = 0` build packed all `57,063`
post-synth LUTs and `7,068` `CARRY8`s into **SLR0** on top of the U50 shell/HBM `axi_regslice`
corridor while leaving **SLR1** at `0.00%` congestion. Placement closed (`WNS = +0.035 ns`), but
`route_design` hit level-5 (`32×32`) West-Long congestion (`INT_X32Y96..INT_X63Y111`) and stopped
with **1 unresolved node overlap** (`INT_X75Y102`, `WW12_BEG0`) between two shell `axi_regslice`
nets. Pinning `slr=systolic_gemm_kernel_1:SLR1` eliminated the congestion completely and yielded
`+0.252 ns` kernel slack. `USE_DSP = 1` used `10.3×` fewer LUTs and `84×` fewer `CARRY8`s, so it
routed cleanly inside **SLR0** on the first try.

---

## 3. On-Board Bit-Exact Benchmarks (`u50/bench_u50.py`)

Measured on `akita-fpga-va` (`G = 128`, `4.125 b/w`, 0 mismatches in both end-to-end `0x7` and
split pure-SRAM `0x1 → 0x2 → 0x4` modes):

| Shape `(T × K × N_out)` | Packed W | Ideal single-buf | `USE_DSP=1` (`0x7`) | `USE_DSP=1` SRAM (`0x2`) | `USE_DSP=0` (`0x7`) | `USE_DSP=0` SRAM (`0x2`) | HBM2 BW |
|---|---:|---:|---:|---:|---:|---:|---:|
| `16 × 8,192 × 8,192` | `34.60 MB` | `64.7 GOPS` | `34.14 ms` (`62.9 GOPS`) | `34.27 ms` (`62.7 GOPS`) | `34.28 ms` (`62.7 GOPS`) | `34.34 ms` (`62.5 GOPS`) | `1.01 GB/s` |
| `32 × 4,096 × 4,096` | `8.65 MB` | `113.4 GOPS` | `9.90 ms` (`108.5 GOPS`) | `9.79 ms` (`109.7 GOPS`) | `9.98 ms` (`107.6 GOPS`) | `9.85 ms` (`109.1 GOPS`) | `0.88 GB/s` |
| `64 × 2,048 × 2,048` | `2.16 MB` | `182.0 GOPS` | `3.35 ms` (`160.1 GOPS`) | `3.08 ms` (`174.5 GOPS`) | `3.42 ms` (`157.2 GOPS`) | `3.27 ms` (`164.3 GOPS`) | `0.70 GB/s` |
| `128 × 1,024 × 1,024` | `0.54 MB` | `261.0 GOPS` | `1.31 ms` (`205.6 GOPS`) | `1.13 ms` (**`236.8 GOPS`**) | `1.34 ms` (`199.8 GOPS`) | `1.14 ms` (**`236.2 GOPS`**) | `0.48 GB/s` |

Single-buffered `load_w` pays `3N + 2 = 98` cycles of wavefront drain + weight shift per tile, so
efficiency tracks $T / (T + 98)$ closely (`96–97%` of theoretical single-buffered GOPS at
`T = 16..64`; `~55 µs` XRT `krnl().wait()` overhead accounts for the remaining gap at `T = 128`).
HBM2 weight traffic stays under **`1.01 GB/s`** (`7%` of 1 PC).

---

## 4. What Limits Clock Frequency (`FREQ` / `Fmax`)

### Why `225 MHz` was requested (platform ratio vs. kernel ceiling)

- `FREQ=225` was chosen to match Alveo U50's fixed **`450 MHz` HBM2 controller** at a clean 1:2
  width/clock ratio (`512b @ 225 MHz = 256b @ 450 MHz = 14.4 GB/s/PC`), matching Lab 9.
- However, `clk_kernel_00` (`ulp_ucs_aclk_kernel_00`) runs off its own MMCM and crosses into
  `hbm_aclk` (`450 MHz`) through async CDC FIFOs inside `hmss_0` (which had `+2.74–2.89 ns` CDC
  margin). The tight chip-wide `+0.054/+0.055 ns` WNS is inside the fixed 450 MHz HBM SmartConnect
  and does **not** cap `clk_kernel_00`.
- Also note: Vivado stops timing optimization once `WNS > 0` at the requested `4.444 ns` period,
  so the post-route slacks below are **lower bounds** on true `Fmax`.

### Actual kernel critical paths (neither is the PE array interior)

#### 1. `USE_DSP=1` (`WNS = +0.071 ns` @ 225 MHz → `228.7 MHz` as-routed)

Exact routed data path (`4.276 ns` = `2.677 ns` logic [62.6%] + `1.599 ns` route [37.4%]):

```text
URAM288_X0Y16 (act_sram, no OREG)      CLK -> DOUT_A[7]           1.272 ns
  └─ sign-bit fanout net (fo=70)       -> DSP48E2_X1Y18/A[7]      1.599 ns
DSP48E2_X1Y18 (PE[0,0], AREG=0,MREG=0) A_B_DATA  0.192 ns
                                       PREADD    0.076 ns
                                       MULT      0.505 ns
                                       M_DATA    0.047 ns
                                       ALU       0.585 ns  (sum)  1.405 ns
                                       -> DSP_OUTPUT (PREG)       ────────
                                       Total data path            4.276 ns
```

Three compounding choices cause this path:
1. **Unregistered `URAM288` read (`1.272 ns`):** `act_sram` has no dedicated output register
   (`OREG`), so full URAM access time sits in series with the first PE's MAC.
2. **Zero input skew on Row 0 + `fo=70` sign extension (`1.599 ns`):** Row 0 of `systolic_gemm`
   wires `in_a[7:0]` straight into `PE[0,0]` (`r == 0` has 0 skew FFs), and sign bit `DOUT_A[7]`
   fans out to `20` upper sign-extension bits of `DSP48E2.A[26:7]` plus `a_out_reg`.
3. **Single-cycle unpipelined `DSP48E2` (`1.405 ns`):** `pe_ws` computes `p_out <= p_in + a * w` in
   1 cycle (`PREG` only, `AREG = 0`, `MREG = 0`), forcing multiplier + ALU into one clock period.

**Fix to reach `350–400+ MHz`:** adding a **1-cycle output register (`OREG`) on `act_sram`** splits
`URAM288` (`1.272 ns`) from `DSP48E2` (`1.405 ns`), cutting the path from `4.28 ns` to `~2.1–2.5 ns`
without changing `pe_ws` latency. Beyond ~380 MHz, enabling `MREG` inside `pe_ws` (2-cycle PE MAC)
unlocks `450–500+ MHz` on the `DSP48E2` `PCIN → PCOUT` cascade.

#### 2. `USE_DSP=0` (`WNS = +0.252 ns` @ 225 MHz → `238.5 MHz` as-routed)

Exact routed data path (`4.108 ns` = `0.131 ns` logic [3.2%] + `3.977 ns` route [96.8%], **1 LUT6**):

```text
SLICE_X102Y335 (w_sub_idx_reg[0])      C -> Q                     0.080 ns
  └─ gearbox mux select (fo=133)       X102Y335 -> X45Y312        3.926 ns
SLICE_X45Y312  (4:1 LUT6 mux)          I4 -> O                    0.051 ns
  └─ local net (fo=1)                  -> PE[0,2]/w_reg_reg[2]/D  0.051 ns
                                       Total data path            4.108 ns
```

- `sys_w_in = w_buf_q[w_sub_idx * 128 +: 128]` is a combinational 4:1 mux spanning all `32` columns
  across SLR1 (`fo = 133`, `57` slice columns wide), and Vivado did not replicate `w_sub_idx` once
  `WNS` turned positive at `225 MHz`.
- **Fix to reach `300–350 MHz`:** (1) register `sys_w_in` after the 4:1 gearbox mux (eliminates
  the `3.93 ns` fan-out net completely), (2) add the same `OREG` on `act_sram` (which otherwise
  becomes the next path around `~300 MHz`), and (3) request `FREQ=300` or `325` so Vivado optimizes
  beyond `4.444 ns`. At `300–350 MHz`, `N = 32` peak rises to **`614–717 GOPS`** with zero extra
  DSPs or URAMs.

---

## 5. Follow-Up Silicon Run: Boundary Pipelining Pushes `USE_DSP=1` from `225 MHz` → `322 MHz` (+43.1%)

Implementing all three boundary pipeline stages in
[`systolic_gemm_core.sv`](../labs/lab10_systolic_gemm/rtl/systolic_gemm_core.sv) — `act_sram`
URAM `OREG` + CLB FF, registered `sys_w_in_q` / `sys_load_w_q` gearbox, and `out_sram` URAM `OREG`
+ registered `S3` RMW writeback (`+3` cycles/tile, verified bit-exact across `N = 4, 32, 64` in
Verilator) — and linking `USE_DSP = 1` with `FREQ=350` (`JOBS=32`, `61m12s`) pushed achieved
`DATA_CLK` to **`322 MHz`** (`659.5 GOPS` peak, auto-scaled cleanly from `350 MHz` via Vitis
`AUTO-FREQ-SCALING-04`, `WHS = +0.006 ns`, 0 hold/PW violations) for **−33 LUTs, +55 FFs, 0 extra
DSPs, and 0 extra URAMs**:

| Metric | `USE_DSP=1` @ `225 MHz` | `USE_DSP=1` pipelined @ `322 MHz` | Delta |
|---|---:|---:|---:|
| **Achieved kernel / HBM clock** | `225 / 450 MHz` | **`322 / 450 MHz`** | **+43.1%** |
| **Peak compute (`N = 32`, `1,024` PEs)** | `460.8 GOPS` | **`659.5 GOPS`** | **+43.1%** |
| **Kernel LUT / FF / `DSP48E2` / `URAM288`** | `5,413` / `14,200` / `1,060` / `26` | **`5,380` / `14,255` / `1,060` / `26`** | `-33` LUT, `+55` FF |
| **`16 × 8,192 × 8,192` (`0x7` / `0x2`)** | `34.14` / `34.27 ms` (`62.9` / `62.7 GOPS`) | **`24.64` / `24.94 ms` (`87.1` / `86.1 GOPS`)** | **1.38×** |
| **`32 × 4,096 × 4,096` (`0x7` / `0x2`)** | `9.90` / `9.79 ms` (`108.5` / `109.7 GOPS`) | **`7.28` / `7.14 ms` (`147.5` / `150.3 GOPS`)** | **1.37×** |
| **`64 × 2,048 × 2,048` (`0x7` / `0x2`)** | `3.35` / `3.08 ms` (`160.1` / `174.5 GOPS`) | **`2.55` / `2.41 ms` (`210.4` / `222.5 GOPS`)** | **1.28×** |
| **`128 × 1,024 × 1,024` (`0x7` / `0x2`)** | `1.31` / `1.13 ms` (`205.6` / `236.8 GOPS`) | **`0.986` / `0.837 ms` (`272.2` / `320.6 GOPS`)** | **1.35×** |
| **Board power / `Vccint` / FPGA °C** | `17.58 W` / `6.71 W` / `65 °C` | `17.04 W` / `5.94 W` / `68 °C` | 0 mismatches |

**5-minute thermal soak (`322 MHz`, `T = 128, K = 1024, N_out = 1024`, pure SRAM `0x2` via
`u50/bench_u50.py --soak-secs 300`):** `359,052` consecutive calls (`96.38 TOPs`) averaged
**`321.3 GOPS`** (`314–328 GOPS`, zero throttling) with **`0` post-soak mismatches**. FPGA rose
`71 → 74 °C` (`+3 °C`, `14 °C` below AMD's `88 °C` warning limit), HBM2 `66 → 69 °C`, PCB
`59/56 → 61/57 °C`, and board power `17.8 W` idle → **`19.4–19.6 W`** active (`+1.8 W` dynamic
delta).

**New `322 MHz` critical path (old `URAM288 → DSP48E2` path eliminated completely):**

```text
SLICE_X105Y88 (sys_load_w_q_reg_rep__1)  C -> Q                   0.079 ns
  └─ local net (fo=35)                   -> LUT1 inverter         0.047 ns
SLICE_X105Y88 (LUT1: ~sys_load_w_q)      I0 -> O                  0.036 ns
  └─ global CE broadcast (fo=13,893!)    -> DSP48E2_X3Y41/CEA1    2.791 ns
                                         Total data path          2.953 ns (96.1% route!)
```

Vivado stopped replicating `sys_load_w_q` at the `LUT1` inverter, leaving one **`fo = 13,893`**
net driving `DSP48E2.CEA1` across all `1,024` PEs (`2.791 ns` wire delay = `96.1%` of the path).
Registering a replicated active-low `compute_en_col[0..N-1]` (`!w_load_fire`, `32` FFs with
`(* dont_touch = "true" *)`) eliminates that fanout wall and exposes the `~380–400+ MHz` intrinsic
DSP ceiling.

---

## 6. Lab 10b Silicon Run: Double-Buffered `w_shadow` + `PIPE_CTRL` + Runtime `W8A8` (`358 MHz`, `624.9 GOPS`)

Rolling out **Lab 10b** ([`labs/lab10b_mxu`](../labs/lab10b_mxu/README.md):
[`pe_ws.sv`](../labs/lab10b_mxu/rtl/pe_ws.sv),
[`systolic_gemm.sv`](../labs/lab10b_mxu/rtl/systolic_gemm.sv), and
[`systolic_gemm_core.sv`](../labs/lab10b_mxu/rtl/systolic_gemm_core.sv)) tackled all three
Phase-0 MXU items in one pass:

1. **Replicated 2-level control tree (`PIPE_CTRL=1`):** fans out `rst`, `comp_en`, and `load_w`
   through `(* dont_touch = "true" *)` cluster + per-column leaf registers (max `16` PEs/leaf FF),
   eliminating the `322 MHz` `fo = 13,893` `CEA1` bottleneck completely.
2. **Wave-pipelined weight double-buffering (`DOUBLE_BUF_W=1`):** each PE holds a background
   `w_shadow` shift register loaded concurrently with compute, plus a zero-mux diagonal pre-swap
   pulse (`if (comp_en && swap_in) w_reg <= w_shadow`, asserted on token `T - 1` of the outgoing
   tile so `w_reg` feeds `DSP48E2` with zero combinational mux). Skewing `(load_w, w_in[c])` by `c`
   cycles along the top edge matches the diagonal `r + c` swap wave, keeping `swap_cooldown = N + 1`
   safe for every `(r, c)` and dropping minimum tile cadence from `T + 3N + 5` (`T + 101`) to
   `max(T, 2N + 2)` (`max(T, 66)` at `N = 32` → `95.4%` PE utilization in simulation at `T = 64`).
3. **Runtime `W4A8` / `W8A8` mode (`op_flags[3]`, `SUPPORT_W8 = USE_DSP`, `CAP` @ `0x70`):**
   widens `w_reg`/`w_shadow` to `8` bits inside the existing `27×18` `DSP48E2` array (**0 extra PE
   DSPs**), bypassing group-scale beats (`scale = 1`) for Attention `Q @ K^T` and `P @ V`.

Linked on `akita-fpga-va` with `N=32 SRAM_DEPTH=4096 USE_DSP=1 FREQ=400 JOBS=32` (`92m12s`), Vitis
auto-scaled `DATA_CLK` cleanly to **`358 MHz`** (`733.2 GOPS` peak; `WNS = −0.289 ns` @ `2.500 ns`,
`WHS = +0.009 ns`, `WPWS = 0.000 ns`, 0 hold/PW violations) for **`+2,958` LUTs (`0.96%` total)**,
**`+5,486` FFs (`1.13%`)**, **`+1` `DSP48E2` (`1,061`)**, and **`0` extra URAMs (`26`)**:

| Metric / Shape `(T × K × N_out)` | Mode | Lab 10 (`322 MHz`, single-buf) | **Lab 10b (`358 MHz`, double-buf)** | Speedup (`0x2`) |
|---|---|---:|---:|---:|
| **Achieved kernel / HBM clock** | — | `322 / 450 MHz` | **`358 / 450 MHz`** | **+11.2%** |
| **Peak compute (`N = 32`, `1,024` PEs)** | — | `659.5 GOPS` | **`733.2 GOPS`** | **+11.2%** |
| **Kernel LUT / FF / `DSP48E2` / `URAM288`** | — | `5,380` / `14,255` / `1,060` / `26` | **`8,338` / `19,741` / `1,061` / `26`** | `+0.34%` LUT |
| **`16 × 8,192 × 8,192` (`0x7` / `0x2`)** | W4A8 | `24.64` / `24.94 ms` (`87.1` / `86.1 GOPS`) | **`12.68` / `12.55 ms` (`169.4` / `171.1 GOPS`)** | **1.99×** |
| **`32 × 4,096 × 4,096` (`0x7` / `0x2`)** | W4A8 | `7.28` / `7.14 ms` (`147.5` / `150.3 GOPS`) | **`3.43` / `3.32 ms` (`313.0` / `323.0 GOPS`)** | **2.15×** |
| **`64 × 2,048 × 2,048` (`0x7` / `0x2`)** | W4A8 | `2.55` / `2.41 ms` (`210.4` / `222.5 GOPS`) | **`1.01` / `0.859 ms` (`530.8` / `624.9 GOPS`)** | **2.81×** |
| **`128 × 1,024 × 1,024` (`0x7` / `0x2`)** | W4A8 | `0.986` / `0.837 ms` (`272.2` / `320.6 GOPS`) | **`0.571` / `0.439 ms` (`469.7` / `610.8 GOPS`)** | **1.91×** |
| **`64 × 128 × 128` (`0x7` / `0x2`)** | **W8A8** | N/A | **`0.058` / `0.049 ms` (`36.4` / `42.8 GOPS`)** | New (XRT-bound) |
| **`64 × 1,024 × 1,024` (`0x7` / `0x2`)** | **W8A8** | N/A | **`0.326` / `0.258 ms` (`412.2` / `520.8 GOPS`)** | New (`4.07 GB/s`) |
| **`128 × 1,024 × 1,024` (`0x7` / `0x2`)** | **W8A8** | N/A | **`0.578` / `0.446 ms` (`464.5` / `602.2 GOPS`)** | New (`2.35 GB/s`) |

All 7 W4A8 and W8A8 shapes verified with **0 mismatches** in both end-to-end (`0x7`) and split
SRAM (`0x1 → 0x2 → 0x4`) modes (`66 °C` FPGA, `61 °C` HBM2, `17.1 W` board). At `64 × 2,048 ×
2,048`, wall-clock SRAM compute reaches **`624.9 GOPS` (`85.2%` of the `733.2 GOPS` theoretical
peak including XRT dispatch overhead)** at only `2.52 GB/s` HBM2 bandwidth.

**New `358 MHz` critical path (systolic array itself is no longer limiting):** `num_tokens_q[3] →
6 LUTs → st_entry_lo_q[310]/CE` (`2.581 ns` data path inside the `tile_q` control latch, not the
`DSP48E2` grid). Pipelining the `st_last_tok` comparator would push past `380–400 MHz`, though the
next major system gain is moving to Lab 11's VPU and Lab 12's sequencer to remove the `~50 µs`
per-op XRT dispatch floor.

---

## 7. Summary of Next Optimization Levers

| Optimization | Status | Measured / expected impact (`N = 32` on U50) |
|---|---|---|
| ~~Add `act_sram` `OREG` + register `sys_w_in` + `out_sram` `OREG`/`S3`~~ | **Done** | **Measured `225 → 322 MHz` (`1.35–1.38×`, `320.6 GOPS` @ `T=128`)** |
| ~~Lab 10b: `PIPE_CTRL` + double-buffered `w_shadow` + runtime `W8A8`~~ | **Done** | **Measured `322 → 358 MHz`, `624.9 GOPS` W4A8 (`2.81×` @ `T=64`) & `602.2 GOPS` W8A8 (`0.96%` LUT)** |
| Scale `N = 32 → N = 64` (`USE_DSP=1`, split across SLR0+SLR1) | Future (Lab 13) | **`4×`** peak compute (`4,096` PEs = `~2.5–2.9 TOPS`) |
