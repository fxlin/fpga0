# Lab 10b · High-Utilization Double-Buffered W4A8/W8A8 MXU

**Goal:** upgrade [Lab 10](../lab10_systolic_gemm/README.md)'s single-buffered systolic GEMM kernel
(`322 MHz`, `321 GOPS` on Alveo U50) into a production-grade **MXU** (*Matrix Multiply Unit*, the
core 2D systolic block of our [NPU roadmap](../../PLAN-npu-roadmap.md)) achieving **`358 MHz`**,
**`624.9 GOPS` W4A8** (`2.81×` speedup at `T = 64`), and runtime **`W8A8` Attention**
(**`602.2 GOPS`**) with **`0` extra PE DSPs** and `<1%` of U50 LUTs. Architectural deep dive:
[docs/08-systolic-arrays.md](../../docs/08-systolic-arrays.md).

## What changed from Lab 10

Lab 10's `322 MHz` `USE_DSP=1` kernel left two bottlenecks on the table — plus one missing NPU
capability — documented in
[docs/FINDINGS-2026-12-29-u50-systolic-gemm.md](../../docs/FINDINGS-2026-12-29-u50-systolic-gemm.md):

1. **Single-buffered weight-tile bubble (`T + 3N + 5 = T + 101` cycles/tile):** draining the wavefront
   and shifting `N` new weight rows stalled compute for `101` cycles per weight tile, capping
   `T = 64` at `38.8%` PE utilization (`222.5 GOPS`).
2. **High-fanout clock-enable net (`fo = 13,893`):** unlike `ap_clk` (which rides a dedicated,
   low-skew global clock tree), a clock-enable (`CE`) is an ordinary logic signal over general
   programmable routing. In Lab 10, a single combinational `LUT1` inverter (`~sys_load_w_q`, which
   blocked Vivado's automatic flip-flop replication) drove `DSP48E2.CEA1` and PE registers across
   all `1,024` PEs — incurring `2.791 ns` of wire delay (`96.1%` of the `322 MHz` critical path).
3. **W4A8-only weights:** Transformer linear layers use `W4A8`, but Attention (`Q @ K^T` and
   `P @ V`) multiplies two `int8` activation matrices (`W8A8`, `scale = 1`).

Lab 10b resolves all three in one pass while keeping Lab 10's `INFO` register (`0x6C`) untouched:

![Lab 10b Double-Buffered W4A8/W8A8 MXU Architecture](mxu_arch.svg)

### 1. Wave-pipelined `w_shadow` double-buffering (`DOUBLE_BUF_W = 1`)

- **Zero-mux diagonal pre-swap in `pe_ws`:** each PE holds two weight registers: `w_shadow` (shifts
  vertically on `load_w` concurrently with compute) and active `w_reg` (feeds `DSP48E2` directly
  with zero combinational mux). A 1-bit `swap_in` pulse travels diagonally in lockstep with
  activations (`r`-cycle row skew + `c`-cycle horizontal hop). Pulsing `in_swap` on token `T - 1`
  of the outgoing tile executes `w_reg <= w_shadow` on the same clock edge that finishes token
  `T - 1`, so token `0` of the new tile immediately sees the new weight with **zero bubble**.
- **Column-skewed `(load_w, w_in[c])` cuts minimum tile cadence from `3N` to `2N + 2`:** because
  `swap_in` arrives at `PE[r][c]` on cycle `t_swap + r + c`, delaying column `c`'s `load_w` and
  `w_in[c]` by `c` cycles (`SRLC32E` shift registers along the top edge) lets column `c` start
  loading the next tile's `w_shadow` after a fixed `swap_cooldown = N + 1` cycles — guaranteeing
  every `(r, c)` swaps before its `w_shadow` shifts. Minimum tile cadence drops from `T + 101` to
  `max(T, 2N + 2)` = **`max(T, 66)` at `N = 32`** (`95.4%` utilization in simulation at `T = 64`,
  `100%` steady-state for `T ≥ 66`).
- **Decoupled core FSMs (`systolic_gemm_core`):** splits control into a background **Weight
  Prefetcher** (`WL_SCALE → WL_LOAD → WL_READY`), an **Activation Streamer** (`ST_WAIT_SWAP →
  ST_RUN → ST_DRAIN`) with a zero-bubble `swap_fast_fire` path, and a 4-entry `tile_q` metadata
  FIFO decoupling top-edge launches from bottom-edge scale/RMW drain.

### 2. Replicated 2-level control tree (`PIPE_CTRL = 1`)

- `rst`, `comp_en` (now decoupled from `load_w`), and per-column `load_w` distribute through a
  2-stage `(* dont_touch = "true" *)` tree (`N_CLUST = 8` L1 cluster registers → `N_RGRP × N` L2
  leaf registers, max `16` PEs/leaf FF), eliminating the `fo = 13,893` `CEA1` net and pushing
  Alveo U50 `DATA_CLK` from `322 MHz` → **`358 MHz`**.

### 3. Runtime `W4A8` / `W8A8` mode (`op_flags[3]`, `CAP` @ `0x70`)

- Setting `SUPPORT_W8 = USE_DSP` widens `w_reg` and `w_shadow` from 4 to 8 bits inside the
  existing `27×18` `DSP48E2` PEs (**0 extra PE DSPs**).
- `op_flags[3] = 0` runs `W4A8` (4-bit sign-extended weights + per-group `uint16` scales, bit-exact
  with [`common/quant.py`](../../common/quant.py)); `op_flags[3] = 1` runs unscaled `W8A8` (`8.0
  b/w`, `scale = 1`) for Attention `Q @ K^T` and `P @ V`. Read-only `CAP` @ `0x70` advertises
  `bit0 = DOUBLE_BUF_W`, `bit1 = SUPPORT_W8`.
- **Why keep `W4A8` at 1 MAC/`DSP48E2` (same peak GOPS as `W8A8`)?** Each `pe_ws` currently maps
  one MAC per `DSP48E2` (2× `DSP48E2` packing is deferred to Lab 13), so compute-bound prefill
  (`T ≥ 64`) hits the same `733.2 GOPS` ceiling in both modes (`611–625` vs. `602 GOPS` measured).
  `W4A8` still cuts HBM2 weight footprint and memory-bound decode bandwidth in half (`4.125` vs.
  `8.0 b/w` — fitting `7B–8B` models into U50's 8 GiB HBM2 instead of `~3B–4B`), preserves
  bit-exact continuity with Labs 3–10, and unlocks `2×` TOPS once 2× DSP packing is added in
  Lab 13. For prefill-only workloads on small models (`≤ 3B`), `W8A8` alone delivers the same
  compute throughput with simpler quantization.

## Code map

| File | Role |
|---|---|
| [`rtl/pe_ws.sv`](rtl/pe_ws.sv) | Weight-stationary PE with `DOUBLE_BUF_W` (`w_shadow` + `swap_in`/`swap_out`) and `USE_DSP` |
| [`rtl/systolic_gemm.sv`](rtl/systolic_gemm.sv) | $N \times N$ array with `PIPE_CTRL` 2-level tree, diagonal `swap_skew`, and column-skewed `(load_w, w_in)` |
| [`rtl/systolic_gemm_core.sv`](rtl/systolic_gemm_core.sv) | Double-buffered prefetcher/streamer/`tile_q` core + runtime `W4A8`/`W8A8` (`op_flags[3]`, `CAP` @ `0x70`) |
| [`rtl/systolic_gemm_u50_top.sv`](rtl/systolic_gemm_u50_top.sv) | Flat-port Vitis AXI4/AXI4-Lite top (`s_axi_control`, `m_axi_w`, `m_axi_io`) |
| [`pack_gemm.py`](pack_gemm.py) | Packs `W4A8` (`common/quant.py`) and `W8A8` 512b HBM streams + golden outputs (`t1_corner`, `dbuf_fast`, `attn_w8a8`) |
| [`tb/tb_systolic_kernel.sv`](tb/tb_systolic_kernel.sv) | Self-checking kernel TB verifying `CAP`, `T = 1` corner, double-buffered fast-path, and `W8A8` mode |
| [`tb/tb_systolic.sv`](tb/tb_systolic.sv), [`test_mxu.py`](test_mxu.py) | Standalone tile-engine SV TB and cocotb runner (`pytest labs/lab10b_mxu`) |
| [`u50/build_u50_xclbin.sh`](u50/build_u50_xclbin.sh), [`u50/bench_u50.py`](u50/bench_u50.py) | Alveo U50 `.xclbin` builder (default `USE_DSP=1`, `FREQ=400`) and `pyxrt` W4A8 / `--w8` benchmark |
| [`mxu_arch.svg`](mxu_arch.svg) | Lab 10b kernel architecture diagram (HBM2, URAM scratchpads, double-buffered MXU, scale/RMW) |

---

## How to run

```bash
# 1. Unit & cocotb regressions
./run_sim.sh                                                  # N=4 standalone array
GENERICS="N=8" ./run_sim.sh                                   # N=8 standalone array
pytest labs/lab10b_mxu                                        # cocotb suite (from repo root)

# 2. Full double-buffered W4A8 + W8A8 kernel simulation (N in {4, 8, 16, 32, 64}, USE_DSP in {0, 1})
SIM=verilator ./run_kernel_sim.sh                             # default N=32, USE_DSP=1 (W4A8 + W8A8)
N=32 USE_DSP=1 SRAM_DEPTH=4096 LARGE=1 SIM=verilator ./run_kernel_sim.sh  # T=64 1024x1024 (95.4% util)
N=64 USE_DSP=1 SIM=verilator ./run_kernel_sim.sh              # N=64 (4,096 PEs, W4A8 + W8A8)

# 3. Build & benchmark on Alveo U50 (akita-fpga-va, Vitis 2022.1 + XRT)
N=32 SRAM_DEPTH=4096 USE_DSP=1 FREQ=400 ./u50/build_u50_xclbin.sh
source /opt/xilinx/xrt/setup.sh
python3 u50/bench_u50.py \
    --xclbin /data00/scratch/ido/u50_systolic_N32_dsp1_10b/systolic_gemm_kernel.xclbin \
    --T 64 --K 2048 --N_out 2048 --iters 20
python3 u50/bench_u50.py --w8 \
    --xclbin /data00/scratch/ido/u50_systolic_N32_dsp1_10b/systolic_gemm_kernel.xclbin \
    --T 128 --K 1024 --N_out 1024 --iters 30
```

## Results

### Kernel simulation (Verilator 5.054, `-Wall` 0 RTL warnings, 0 mismatches across `N = 4..64`, `USE_DSP = 0|1`)

```text
N= 4 (  16 PEs, G= 32): T= 16 K=  64 N_out=  16  comp_cyc=  1061  eff=  15.4/  16 MACs/cyc  mismatches=0 (W4A8 + W8A8)
N= 8 (  64 PEs, G= 32): T= 24 K=  64 N_out=  32  comp_cyc=   817  eff=  60.2/  64 MACs/cyc  mismatches=0 (W4A8 + W8A8)
N=16 ( 256 PEs, G= 32): T= 40 K=  64 N_out=  64  comp_cyc=   713  eff= 229.8/ 256 MACs/cyc  mismatches=0 (W4A8 + W8A8)
N=32 (1024 PEs, G=128): T= 64 K=1024 N_out=1024  comp_cyc= 68726  eff= 976.5/1024 MACs/cyc  mismatches=0 (95.4% peak!)
N=64 (4096 PEs, G= 64): T=136 K= 128 N_out= 192  comp_cyc=  1034  eff=3232.4/4096 MACs/cyc  mismatches=0 (W4A8 + W8A8)
```

### Real Alveo U50 silicon (`akita-fpga-va`, `N = 32, USE_DSP = 1, FREQ = 400`, Vitis 2022.1 + XRT, 2026-12-30)

Full timing and critical-path analysis in
[docs/FINDINGS-2026-12-29-u50-systolic-gemm.md](../../docs/FINDINGS-2026-12-29-u50-systolic-gemm.md#6-lab-10b-silicon-run-double-buffered-w_shadow--pipe_ctrl--runtime-w8a8-358-mhz-6249-gops):

- **Clock & timing:** Vitis auto-scaled cleanly to **`DATA_CLK = 358 MHz`** (`733.2 GOPS` peak;
  `WNS = −0.289 ns` @ `2.500 ns`, `WHS = +0.009 ns`, `WPWS = 0.000 ns`, 0 hold/PW violations).
- **Kernel resources:** **`8,338` LUTs (`0.96%`)**, **`19,741` FFs (`1.13%`)**, **`98` `CARRY8`**,
  **`1,061` `DSP48E2` (`17.83%`, +1 DSP over Lab 10)**, **`26` `URAM288` (`4.06%`)**, **`0` `BRAM36`**.
- **Thermals:** `66 °C` FPGA, `61 °C` HBM2, `17.1 W` board power.

| Shape `(T × K × N_out)` | Mode | Lab 10 (`322 MHz`, `0x2`) | **Lab 10b (`358 MHz`, `0x7` / `0x2`)** | Speedup (`0x2`) | Errs |
|---|---|---:|---:|---:|---:|
| `16 × 8,192 × 8,192` | W4A8 | `24.94 ms` (`86.1 GOPS`) | **`12.68` / `12.55 ms` (`169.4` / `171.1 GOPS`)** | **1.99×** | **0** |
| `32 × 4,096 × 4,096` | W4A8 | `7.14 ms` (`150.3 GOPS`) | **`3.43` / `3.32 ms` (`313.0` / `323.0 GOPS`)** | **2.15×** | **0** |
| `64 × 2,048 × 2,048` | W4A8 | `2.41 ms` (`222.5 GOPS`) | **`1.01` / `0.859 ms` (`530.8` / `624.9 GOPS`)** | **2.81×** | **0** |
| `128 × 1,024 × 1,024` | W4A8 | `0.837 ms` (`320.6 GOPS`) | **`0.571` / `0.439 ms` (`469.7` / `610.8 GOPS`)** | **1.91×** | **0** |
| `64 × 128 × 128` | **W8A8** | N/A | **`0.058` / `0.049 ms` (`36.4` / `42.8 GOPS`)** | New (XRT-bound) | **0** |
| `64 × 1,024 × 1,024` | **W8A8** | N/A | **`0.326` / `0.258 ms` (`412.2` / `520.8 GOPS`)** | New (`4.07 GB/s`) | **0** |
| `128 × 1,024 × 1,024` | **W8A8** | N/A | **`0.578` / `0.446 ms` (`464.5` / `602.2 GOPS`)** | New (`2.35 GB/s`) | **0** |

At `64 × 2,048 × 2,048`, wall-clock SRAM compute reaches **`624.9 GOPS` (`85.2%` of theoretical
peak including XRT dispatch)** while consuming only `2.52 GB/s` of HBM2 bandwidth.
