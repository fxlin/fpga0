# Lab 20b · Single-Chip Multi-TOPS MXU (`2×` DSP Packing, `MREG` `Fmax`, Multi-CU & Hybrid LUT)

**Goal:** push [Lab 20](../lab20_mxu/README.md)'s double-buffered `32 × 32` MXU (`358 MHz`,
`624.9 GOPS` W4A8 using `17.8%` DSP and `0.96%` LUT on Alveo U50) toward the single-chip compute
limit of **AMD Alveo U50** (`5,952` `DSP48E2`, `872k` LUTs, `2` SLRs, `75 W` TDP) by stacking
four orthogonal hardware levers:

1. **Zero-pre-adder `2×` `DSP48E2` weight packing (`PACK_W2 = 1`):** packs two 4-bit weights per
   27-bit DSP input by pure wire concatenation (bypassing the `DSP48E2` `D + A` pre-adder),
   turning a `32 × 32` DSP grid (`1,024` PE DSPs) into a logical **`32 × 64` W4A8 array
   (`2,048` MACs/cycle)** with **`0` extra PE DSPs** and a `67`-cycle minimum tile interval at `N = 32`.
2. **2-cycle `DSP48E2` `MREG` + control-path pipelining (`PIPE_MREG = 1`):** splits multiplier and
   ALU inside every PE (`+1` cycle total latency, `0` extra skew FFs) and removes high-fanout
   control paths in `systolic_gemm_core` and `axi_rd_dma_512` to target **`420–450 MHz`**.
3. **SLR-balanced multi-CU replication (`NUM_CU = 4`):** stamps `4` independent **Compute Units
   (CUs)** — separate physical instances of the compiled `.xo` kernel in one `.xclbin`, each with
   its own AXI-Lite control registers and HBM2 ports — placed `2` in `SLR0` and `2` in `SLR1`
   (`4,372` DSPs = `73.5%` U50, `8` dedicated HBM2 PCs) with **zero SLR crossings inside any
   systolic array**.
4. **Optional hybrid DSP + LUT CUs (`NUM_LUT_CU = 2|4`):** links LUT-only `USE_DSP = 0` W4A8 CUs
   on `SLR1` alongside the packed DSP CUs to harvest idle LUT fabric.

---

## Architecture Upgrades over Lab 20

### 1. Zero-pre-adder `2×` `DSP48E2` weight packing (`PACK_W2 = 1`)

Each `DSP48E2` has a `27 × 18` signed multiplier and a `48`-bit vertical `PCOUT → PCIN`
accumulator. Lab 20 placed one `int4 × int8` MAC per slice, leaving `>80%` of the multiplier bits
idle.

Packing **two output weights** $(w_1, w_0)$ (instead of two activations) into port `A` with one
shared `int8` activation $a$ on port `B` gives a `2N + 3 = 67` cycle minimum tile interval
and `256`-bit `act_sram` width:

$$(w_1 \cdot 2^{18} + w_0) \times a = (w_1 a) \cdot 2^{18} + (w_0 a)$$

**Why "zero-pre-adder" (vs. standard WP486 activation packing):** you cannot simply concatenate
two signed values when the lower lane $w_0 < 0$ ($s = w_0[3] = 1$), because sign-extending $w_0$
into bits `[17:0]` has unsigned value $2^{18} + w_0$ — leaking a `+1` into bit `18` and turning
the upper lane into $w_1 + 1$. Standard `2×` activation packing (AMD WP486) has streaming inputs
that change every cycle, so it must route $D = a_1 \cdot 2^{18}$ and $A = \text{sign\_ext}(a_0)$
through the `DSP48E2`'s **27-bit pre-adder (`D + A`)** every cycle (adding critical-path delay or
an extra `ADREG` pipeline stage).

Because our array is **weight-stationary**, $(w_1, w_0)$ only change once per tile on `swap_in`.
Using the two's-complement identity

$$w_1 \cdot 2^{18} + w_0 = (w_1 - s) \cdot 2^{18} + \text{unsigned}(\{\{14\{s\}\}, w_0[3:0]\})$$

`pe_ws.sv` pre-subtracts the borrow once on `swap_in` ($w_{1,\text{adj}} = w_1 - w_0[3] \in
[-9, +7]$, off the MAC path), so every compute cycle forms the 27-bit `DSP48E2` port `A` via
**pure wire concatenation** (`{{4{w_hi_reg[4]}}, w_hi_reg[4:0], {14{w_lo_reg[3]}}, w_lo_reg[3:0]}`)
— **bypassing the `DSP48E2` pre-adder completely (`D + A` unused, `0` extra pipeline stages)**.
Over `N ≤ 64` rows, $|\sum w_0 a| \le 64 \times 8 \times 128 = 65,536 < 2^{17}$, so the lower sum
never overflows bit `18` inside the `36`-bit vertical `PCOUT → PCIN` cascade. A single
sign-borrow fix runs **once at the bottom of each column** (`systolic_gemm.sv`):

```systemverilog
s0 = $signed(deskew_y[c][17:0]);
s1 = $signed(deskew_y[c][35:18]) + (deskew_y[c][17] ? 18'sd1 : 18'sd0);
```

- **Byte layout stays natural:** byte `c` of the standard sequential W4 nibble stream is already
  `{w[2c+1], w[2c]}` — the exact `(w1, w0)` pair for DSP column `c`.
- **Runtime `W8A8` (`op_flags[3] = 1`) still works in the same PE:** on `swap_in`, `mode_w8 = 1`
  skips the `w0[3]` borrow adjustment and maps `{w_hi[3:0], w_lo[3:0]}` onto port `A[7:0]`,
  producing `N` unpacked `int8` outputs per cycle on the lower `N` lanes of `out_sram`.

### 2. `MREG = 1`, `BCOUT`/`PCOUT` shape-conflict fix & `450 MHz` control cleanup

- **`PIPE_MREG = 1` (`pe_ws.sv`) — why splitting multiplier and ALU raises `Fmax` at `+1` cycle
  and `0` extra skew FFs:**
  - *Pipelining the `DSP48E2` (`MREG = 0` vs. `1`):* every `DSP48E2` physically contains a hard
    internal pipeline register (`MREG`) between its 27×18 multiplier and 48-bit ALU (`PREG`),
    controlled by a static bitstream config bit. In Lab 20 (`PIPE_MREG = 0`), writing
    `p_reg <= p_in + (w * a)` had no flip-flop between `*` and `+`, so Vivado bypassed `MREG`
    (`MREG = 0`) and forced both stages into one clock period ($T_{\text{clk}} \ge t_{\text{mult}} +
    t_{\text{ALU}}$). Adding `m_reg <= w_packed_a * a_in` (`PIPE_MREG = 1`) lets Vivado infer
    `MREG = 1` and absorb `m_reg` into the hard DSP register (**0 extra fabric FFs**). On every
    cycle, the multiplier processes token `t + 1` while the ALU simultaneously accumulates token
    `t` from `m_reg` — keeping `1 MAC/cycle` per PE while cutting the critical path to
    $T_{\text{clk}} \ge \max(t_{\text{mult}}, t_{\text{ALU}})$.
  - *Why only `+1` cycle total latency (not `+N`) and `0` extra skew FFs:* adding a register on
    the vertical `p_in → p_out` cascade would add `+N` cycles and double the input skew FFs.
    Instead, `m_reg` sits on the **side (product) input** to the adder, so `p_in → p_reg → p_out`
    stays a 1-cycle vertical hop per row:

    ```text
              p_in (from row r-1, arrives cycle r+c+1)
                │
                ▼
    a_in ──► [ MULT ] ──► [ m_reg ] ──► ( + ) ──► [ p_reg ] ──► p_out (cycle r+c+2)
             cycle r+c    latched       cycle     latched
                          @ r+c→r+c+1   r+c+1     @ r+c+1→r+c+2
    ```

    Every row shifts by the exact same `+1` cycle: `a_in` still arrives at `PE[r][c]` on cycle
    `r + c`, latches `m_reg` on `r + c → r + c + 1`, and meets `p_in` from `PE[r-1][c]` on cycle
    `r + c + 1`. Existing `r`-cycle input skew, `(N - 1 - c)`-cycle output deskew, and diagonal
    `swap_in` (which latches `old_w * a_in` into `m_reg` on the same clock edge that `w_reg <=
    w_shadow` swaps) require **zero changes**; total latency grows by just `+1` (`LAT = 2N` vs.
    `2N - 1`).
- **Vivado 2D DSP shape-conflict trap (`Shape Builder 18-119`):** without `(* keep = "true" *)`
  on the horizontal `a_out_ff` hop register, Vivado tries to absorb horizontal `a_out` into
  vertical `DSP48E2.BCOUT → BCIN`, colliding with vertical `PCOUT → PCIN` and splitting every
  upper PE into 2 DSPs (`2,048` vs. `1,024`). Keeping `a_out_ff` in fabric FFs restores an exact
  **`1,024 / 1,024`** PE `DSP48E2` mapping (`1,093` total DSPs including `64` bottom-edge scale
  multipliers, `0` critical warnings).
- **Control-path pipelining (`systolic_gemm_core.sv` & `axi_rd_dma_512.sv`):**
  1. Pre-computed `num_tokens_m1_q`, `k_tiles_m1_q`, `m_tiles_m1_q`, `total_tiles_m1_q`.
  2. Registered `S_COMP_PREP` and `S_STORE_PREP` states + replicated per-bank `sf_latch_en_q`
     eliminating Lab 20's `358 MHz` `num_tokens_q → st_entry_lo_q/CE` and `w_dma_start → DSP RSTP`
     paths.
  3. 5-stage RMW output pipeline (`S0` registers `out_raddr` directly into `URAM288.ADDR_A`).
  4. 2-stage AR burst-length prep in `rtl/axi_rd_dma_512.sv` (cuts AR control depth from 11 LUTs
     to 3).

### 3. Multi-CU SLR floorplanning & hybrid DSP + LUT (`u50/`)

- **What a CU (Compute Unit) is and why `4 × (32 × 64)` beats `1 × (64 × 64)` on U50:** in
  Vitis/XRT, a `.xo` kernel is the compiled RTL blueprint (`systolic_gemm_kernel`), and a **CU**
  is one physical hardware instance of it stamped into the `.xclbin` via `nk=<kernel>:<N>` with
  its own AXI-Lite control interface and HBM2 ports. Alveo U50 provides **`2,976` DSPs per SLR**
  across `SLR0` and `SLR1`. One packed `32 × 64` CU uses **`1,093` DSPs (`36.7%` of one SLR)**,
  **`19.1k` LUTs (`2.19%` chip)**, and **`47` URAMs (`7.34%` chip)** — so **`2` CUs per SLR (`4`
  total = `4,372` DSPs, `73.5%` U50)** fit with **zero SLR crossings** inside any systolic array.
  The four-CU image achieved `362 MHz`. With weights available, the loader can swap every
  `67` cycles at `N = 32`. Scale reads overlap the cooldown.
- `u50/build_u50_xclbin.sh` maps each CU to its own `HBM[2k]` (weights) and `HBM[2k+1]` (I/O) PC
  and optionally packages a second LUT-only `.xo` (`systolic_gemm_lut`, `USE_DSP = 0`, pinned to
  `SLR1` to avoid `SLR0`'s HBM shell corridor).
- `u50/bench_u50.py` shards `N_out` proportionally (`2N` lanes per packed DSP CU, `N` lanes per
  LUT CU) so every CU finishes in lockstep under concurrent `pyxrt` dispatch.

## Code map

| File | Role |
|---|---|
| [`rtl/pe_ws.sv`](rtl/pe_ws.sv) | Weight-stationary PE with `PACK_W2` zero-adder `2×` weight packing, `PIPE_MREG`, and `(* keep *)` `a_out_ff` |
| [`rtl/systolic_gemm.sv`](rtl/systolic_gemm.sv) | $N \times N$ array with `2N` packed W4A8 column-bottom unpack (`+ raw[17]`) and runtime `W8A8` |
| [`rtl/axi_rd_dma_512.sv`](rtl/axi_rd_dma_512.sv) | 2-stage AR-pipelined 512-bit HBM read DMA (`450+ MHz` ready) |
| [`rtl/systolic_gemm_core.sv`](rtl/systolic_gemm_core.sv) | High-`Fmax` core (`M_LANES = 2N`, pre-computed `-1` bounds, `S0` `out_raddr`, `S_COMP_PREP`/`S_STORE_PREP`, `CAP[3:0]`) |
| [`rtl/systolic_gemm_u50_top.sv`](rtl/systolic_gemm_u50_top.sv) | Flat-port Vitis AXI4/AXI4-Lite wrapper |
| [`pack_gemm.py`](pack_gemm.py) | `PACK_W2`-aware W4A8 + W8A8 512b HBM packer + worst-case signed-borrow corner generator |
| [`tb/tb_systolic.sv`](tb/tb_systolic.sv), [`tb/tb_systolic_kernel.sv`](tb/tb_systolic_kernel.sv), [`test_mxu_scale.py`](test_mxu_scale.py) | Self-checking SV & cocotb suites (`pytest labs/lab20b_mxu_scale`) |
| [`u50/build_u50_xclbin.sh`](u50/build_u50_xclbin.sh), [`u50/bench_u50.py`](u50/bench_u50.py) | Multi-CU (`NUM_CU=1|2|4`) & hybrid (`NUM_LUT_CU=0|2|4`) U50 `.xclbin` builder and concurrent `pyxrt` benchmark |

---

## How to run

```bash
# 1. Unit & cocotb regressions (Verilator 5.054, -Wall 0 warnings)
./run_sim.sh                                                      # N=4 packed + MREG
GENERICS="N=8,PACK_W2=1,PIPE_MREG=1" ./run_sim.sh                 # N=8 packed + MREG
pytest labs/lab20b_mxu_scale                                      # cocotb N=4,8 packed + W8A8

# 2. Full kernel simulation (W4A8 packed + W8A8 + signed-borrow corners)
./run_kernel_sim.sh                                               # N=32, USE_DSP=1, PACK_W2=1, PIPE_MREG=1
LARGE=1 N=32 SRAM_DEPTH=4096 ./run_kernel_sim.sh                  # T=64 1024x2048 (1,952.9/2,048 MACs/cyc)
N=32 USE_DSP=0 PACK_W2=0 ./run_kernel_sim.sh                      # LUT hybrid CU variant
N=64 USE_DSP=1 PACK_W2=1 ./run_kernel_sim.sh                      # N=64 -> 64x128 (8,192 MACs/cyc)

# 3. Build & benchmark on Alveo U50 (akita-fpga-va, Vitis 2022.1 + XRT)
NUM_CU=1 FREQ=450 JOBS=16 ./u50/build_u50_xclbin.sh               # Stage 1: 1x packed CU
NUM_CU=4 FREQ=420 JOBS=16 ./u50/build_u50_xclbin.sh               # Stage 2: 4x packed CUs (SLR0+SLR1)
NUM_CU=4 NUM_LUT_CU=2 FREQ=360 JOBS=16 ./u50/build_u50_xclbin.sh  # Stage 3: Hybrid 4x DSP + 2x LUT

source /opt/xilinx/xrt/setup.sh
python3 u50/bench_u50.py \
    --xclbin /data00/scratch/ido/u50_lab20b_N32_p1_cu1_f450/systolic_gemm_kernel.xclbin \
    --num-cu 1 --T 64 --K 2048 --N_out 4096 --iters 20
python3 u50/bench_u50.py \
    --xclbin /data00/scratch/ido/u50_lab20b_N32_p1_cu4_f420/systolic_gemm_kernel.xclbin \
    --num-cu 4 --T 64 --K 2048 --N_out 16384 --iters 20
```

## Results

### Kernel simulation (Verilator 5.054, `-Wall` 0 warnings, 0 mismatches across `N = 4..64`, W4A8 + W8A8 + signed-borrow corners)

```text
N= 4 (  16 PE DSPs ->  32 W4 MACs/cyc): T= 16 K=  64 N_out=  32  comp_cyc=  1064  eff=  30.8/  32 MACs/cyc  mismatches=0
N= 8 (  64 PE DSPs -> 128 W4 MACs/cyc): T= 24 K=  64 N_out=  64  comp_cyc=   819  eff= 120.0/ 128 MACs/cyc  mismatches=0
N=16 ( 256 PE DSPs -> 512 W4 MACs/cyc): T= 40 K=  64 N_out= 128  comp_cyc=   715  eff= 458.3/ 512 MACs/cyc  mismatches=0
N=32 (1024 PE DSPs ->2048 W4 MACs/cyc): T= 64 K=1024 N_out=2048  comp_cyc= 68728  eff=1952.9/2048 MACs/cyc  mismatches=0 (95.4% peak!)
N=64 (4096 PE DSPs ->8192 W4 MACs/cyc): T=136 K= 128 N_out= 384  comp_cyc=  1038  eff=6440.0/8192 MACs/cyc  mismatches=0
```

### Vivado 2022.1 post-synth resource check (`xcu50-fsvh2104-2-e`, `N = 32, PACK_W2 = 1, PIPE_MREG = 1`)

- **`DSP48E2`:** **`1,093` (`18.36%`)** — exact `1,024 / 1,024` PE `DSP48E2`s (`MREG = 1`,
  `PREG = 1`, `0` critical warnings) + `64` column-scale DSPs + `5` control DSPs.
- **Logic & SRAM:** `19,102` LUTs (`2.19%`), `42,081` FFs (`2.41%`), `201` `CARRY8` (`0.18%`),
  `47` `URAM288` (`7.34%`), `0` `BRAM36`.

### Real Alveo U50 silicon (`akita-fpga-va`, Vitis 2022.1 + XRT, 2026-12-30)

Full build, timing, and thermal-soak analysis in
[docs/FINDINGS-2026-12-30-u50-lab20b-multi-tops.md](../../docs/FINDINGS-2026-12-30-u50-lab20b-multi-tops.md):

| Build | `DATA_CLK` / `hbm_aclk` | Peak W4A8 | Routed Kernel Resources (`%` U50 user budget) | Best W4A8 (`0x2` / `0x7`) | Best W8A8 (`0x2`) | Thermals / Power |
|---|---|---:|---|---:|---:|---|
| **Lab 20** (`1×` CU, `32×32`) | `358 / 450 MHz` | `0.733 TOPS` | `8.3k` LUT (`1.1%`), `26` URAM (`4.1%`), `1,061` DSP (`17.8%`) | `0.625` / `0.531 TOPS` | `0.602 TOPS` | `66 °C` / `17.1 W` |
| **Lab 20b `1×` CU** (`32×64`) | **`409 / 450 MHz`** | **`1.675 TOPS`** | `21.4k` LUT (`2.9%`), `47` URAM (`7.4%`), **`1,093` DSP (`18.4%`)** | **`1.457` / `1.119 TOPS`** | **`0.675 TOPS`** | `63 °C` / `19.4 W` |
| **Lab 20b `4×` CU** (`4× 32×64`) | **`362 / 446 MHz`** | **`5.931 TOPS`** | `79.3k` LUT (`11.1%`), `188` URAM (`29.6%`), **`4,372` DSP (`73.5%`)** | **`4.990` / `3.822 TOPS`** | **`2.255 TOPS`** | `78 °C` / `50.4 W` |
| **Lab 20b Hybrid** (`4d + 2l`) | **`311 / 427 MHz`** | **`6.369 TOPS`** | `189.0k` LUT (`27.0%`), `240` URAM (`37.7%`), **`4,446` DSP (`74.8%`)** | **`5.200` / `4.238 TOPS`** | — | `76 °C` / `54.9 W` |

#### Stage 20b-1 (`1×` packed CU @ `409 MHz`, `WNS = −0.218 ns` @ `450 MHz` in `hmss_0`, `WHS = +0.007 ns`, `0` mismatches)

| Shape `(T × K × N_out)` | Mode | Lab 20 (`358 MHz`, `0x2`) | **Lab 20b `1×` CU (`409 MHz`, `0x7` / `0x2`)** | Speedup (`0x2`) |
|---|---|---:|---:|---:|
| `16 × 8,192 × 8,192` | W4A8 | `171.1 GOPS` | **`377.2` / `386.8 GOPS`** (`6.23 GB/s`) | **2.26×** |
| `32 × 4,096 × 4,096` | W4A8 | `323.0 GOPS` | **`675.8` / `715.9 GOPS`** (`5.77 GB/s`) | **2.22×** |
| `64 × 2,048 × 2,048` | W4A8 | `624.9 GOPS` | **`1.014` / `1.330 TOPS`** (`5.36 GB/s`) | **2.13×** |
| `64 × 2,048 × 4,096` | W4A8 | — | **`1.087` / `1.391 TOPS`** (`5.61 GB/s`) | **2.23×** vs. Lab 20 peak |
| `68 × 1,920 × 3,840` | W4A8 | — | **`1.119` / `1.457 TOPS`** (`87.0%` peak incl. XRT) | **2.33×** vs. Lab 20 peak |
| `128 × 1,024 × 1,024` | **W8A8** | `602.2 GOPS` | **`521.7` / `675.2 GOPS`** (`2.64 GB/s`) | **1.12×** |

#### Stage 20b-2 (`4×` packed CUs across `SLR0 + SLR1` @ `362 MHz`, `WHS = +0.005 ns`, `0` mismatches)

| Shape `(T × K × N_out)` | Mode | End-to-end (`0x7`) | **Compute (`0x2`)** | HBM2 BW (`0x2`) | vs. Lab 20 (`0x2`) |
|---|---|---:|---:|---:|---:|
| `16 × 8,192 × 8,192` | W4A8 | `1.718 ms` (`1.250 TOPS`) | **`1.666 ms` (`1.289 TOPS`)** | `20.77 GB/s` | **7.53×** |
| `32 × 4,096 × 8,192` | W4A8 | `0.984 ms` (`2.183 TOPS`) | **`0.900 ms` (`2.385 TOPS`)** | `19.22 GB/s` | **7.38×** |
| `64 × 2,048 × 8,192` | W4A8 | `0.645 ms` (`3.327 TOPS`) | **`0.496 ms` (`4.331 TOPS`)** | `17.45 GB/s` | **6.93×** |
| `64 × 2,048 × 16,384` | W4A8 | `1.126 ms` (`3.816 TOPS`) | **`0.892 ms` (`4.814 TOPS`)** | `19.39 GB/s` | **7.70×** |
| `68 × 1,920 × 15,360` | W4A8 | `1.049 ms` (`3.822 TOPS`) | **`0.804 ms` (`4.990 TOPS`)** | `18.92 GB/s` | **7.99×** |
| `128 × 1,024 × 4,096` | **W8A8** | `0.628 ms` (`1.710 TOPS`) | **`0.476 ms` (`2.255 TOPS`)** | `8.81 GB/s` | **3.75×** |

- **60-second continuous soak (`68 × 1,920 × 15,360`, `0x2`):** `71,400` calls (`286.4 TOPs`),
  sustained **`4.773 TOPS`**, `fpga 66 → 78 °C` (`10 °C` below `88 °C` warning), `hbm 61 → 73 °C`,
  **`49.0–50.4 W` board power (`~95–99 GOPS/W`)**, `0` post-soak mismatches.
- **Follow-up with the same image.** At `68 × 1,920 × 15,360`, `--reuse-runs` averaged
  **5.442 TOPS** for compute and **4.131 TOPS** for the full command across two 100-call
  runs with zero mismatches. Compute still streams weights from HBM. The device took
  ~677 µs and the reused launches averaged ~737 µs including dispatch and waits.
  See the [revision plan and counter measurements](../../docs/FINDINGS-2026-12-30-u50-lab20b-revision.md)
  for the matched comparison, smaller-batch experiments and 20b-3 targets.

#### Stage 20b-3 (Hybrid `4×` packed DSP + `2×` LUT CUs on `SLR1` @ `311 MHz`, `12` HBM2 PCs, `0` mismatches)

| Shape `(T × K × N_out)` | End-to-end (`0x7`) | **Compute (`0x2`)** | HBM2 BW (`0x2`) | vs. Lab 20 (`0x2`) |
|---|---:|---:|---:|---:|
| `16 × 8,192 × 10,240` | `2.028 ms` (`1.323 TOPS`) | **`1.965 ms` (`1.366 TOPS`)** | `22.01 GB/s` | **7.98×** |
| `32 × 4,096 × 10,240` | `1.125 ms` (`2.387 TOPS`) | **`1.055 ms` (`2.544 TOPS`)** | `20.50 GB/s` | **7.88×** |
| `64 × 2,048 × 20,480` | `1.288 ms` (`4.170 TOPS`) | **`1.102 ms` (`4.871 TOPS`)** | `19.62 GB/s` | **7.79×** |
| `68 × 1,920 × 19,200` | `1.183 ms` (`4.238 TOPS`) | **`0.964 ms` (`5.200 TOPS`)** | `19.71 GB/s` | **8.32×** |

- **60-second soak (`68 × 1,920 × 19,200`, `0x2`):** `59,076` calls (`296.2 TOPs`), sustained
  **`4.936 TOPS`**, `fpga 62 → 76 °C` (`12 °C` below warning), `hbm 57 → 71 °C`, `53.0–54.9 W`
  (`~90–95 GOPS/W`), `0` post-soak mismatches.
- **Hybrid tradeoff on a single clock:** adding `2` LUT CUs (`+25%` MACs/cycle, `+117k` LUTs on
  `SLR1`) lowered the shared `DATA_CLK` by `−14.1%` (`362 → 311 MHz`), yielding **`+4.2%` higher
  wall-clock TOPS (`4.990 → 5.200 TOPS`)** at `+4.5 W`. Putting LUT CUs on an independent slower
  clock (`ap_clk_2`) would preserve `362 MHz` on the DSP CUs for `~6.8+ TOPS` peak.
