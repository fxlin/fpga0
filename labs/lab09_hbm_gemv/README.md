# Lab 09 · Scaling BS=1 GEMV to real LLM dimensions and multi-PC HBM2

**Goal:** scale Lab 3/7's W4A8 GEMV engine beyond tiny-LLM dimensions (`K ≤ 256`, 1 HBM channel,
padded 8 bits/weight) to real batch-1 LLM projections (`K, N` = 4,096–16,384+, `G = 128`) using
**dense 512-bit interleaved-scale packing**, an **`R = 8` row-parallel BRAM bank per channel**, and
**multi-PC row sharding across `C = 4` independent 512-bit HBM2 channels** (`512` MACs/cycle,
**measured up to 52.16 GB/s on Alveo U50 @ 225 MHz and 56.00 GB/s on AWS EC2 F2 @ 250 MHz** —
**90.6%** and **97.2%** of the 4-PC 57.6 GB/s HBM2 datasheet peak, 0 mismatches).

## What changes from Lab 7/8's 1× and 4× kernels

Lab 7 and Lab 8 introduced a 1× 128-bit baseline (`16` lanes) and a 4× row-parallel native 512-bit
variant (`64` lanes, 1 HBM channel, `K ≤ 256`). Three bottlenecks remain before the engine can run
Llama-scale layers at high HBM utilization:

| Dimension | Lab 7/8 (1×) | Lab 7/8 (4×) | **Lab 9 (`lab09_hbm_gemv`)** |
|---|---|---|---|
| **Weight packing** | 80b in 128b (**8.0 b/w**) | 4 × 80b in 512b (**8.0 b/w**) | **Dense 512b + interleaved scale beat (4.125 b/w @ G=128)** |
| **Parallelism per PC** | `1 × 16 = 16` lanes | `4 × 16 = 64` lanes | **`8 (rows) × 16 (P) = 128` lanes** (`gemv_row_bank`) fxl: each beat  512bits , 128 weights, need  128 MAC lanes.  |
| **HBM weight channels (`C`)** | 1 PC (128b) | 1 PC (512b) | **`C = 4` parallel 512b PCs** (128x4 = 512 MAC lanes; scales to `C = 32`) |
| **Activation buffer (`act_mem`)** | `16 × 128b` LUT RAM (`K ≤ 256`) | 4 × LUT RAM (`K ≤ 256`) | **`512 × 128b` BRAM** (`2 × RAMB36E2`/PC, **`K ≤ 8,192`**) |
| **Beat counters** | 8-bit (`kb ≤ 255`) | 8-bit (`kb ≤ 255`) | **16-bit** (`K` up to `1M`, verified at `K = 8,192`) |
| **Measured HBM2 BW (Alveo U50)** | ~2.5 GB/s payload | — | **`52.16 GB/s`** across 4 PCs @ 225 MHz (**90.6%** of 57.6 GB/s; `229,376×8,192`) |
| **Measured HBM2 BW (AWS F2)** | ~2.5 GB/s payload | — | **`56.00 GB/s`** across 4 PCs @ 250 MHz (**97.2%** of 57.6 GB/s; `458,752×8,192`) |

fxl: one "gemv_row_bank" instance ---> 128 AMC lanes. consuming 128 weights per cycle
## Overall design

Each of the `C = 4` HBM2 weight channels owns a disjoint slice of `N / C` output rows (**row
sharding**), so channels never exchange partial sums across the chip:

```text
  Host (XRT / AXI4-Lite s_axi_control)
    │
    ▼
  m_axi_io (512b, HBM[4]) ──► act unpacker (4×128b/beat) ── broadcast act_we to all C=4 BRAMs
                          ◄── round-robin 512b y writer (8 × int64 rows/beat, 16-beat bursts)
                               ▲          ▲          ▲          ▲
                            [y_fifo]   [y_fifo]   [y_fifo]   [y_fifo]
                               ▲          ▲          ▲          ▲
  HBM[0] (512b) ─► rd_dma ─► bank 0    bank 1    bank 2    bank 3   ◄─ rd_dma ◄─ HBM[3] (512b)
                            (8×P=16)  (8×P=16)  (8×P=16)  (8×P=16)
                            128 MACs  128 MACs  128 MACs  128 MACs   = 512 MACs/cycle total
```

### 1. Dense 512-bit interleaved-scale layout (`4.125 bits/weight`)

In Lab 7's 1× and 4× formats, a 16-bit group scale rides on every weight beat and leaves 48 bits of
padding per 16-weight row (`8.0 bits/weight`). Lab 9 packs weights densely at `4 bits/weight` and
interleaves one 512-bit scale beat ahead of every chunk of `S_GROUPS = 4` scale groups (`4 groups ×
8 rows × 16 bits = 512 bits`):
fxl: note below: beat 0 is for scales for the upcoming 8rows, 4 groups...

![512-bit interleaved scale and weight HBM stream layout](hbm_512b_layout.svg)

At `G = 128`, 33 beats carry `32 × 128 = 4,096` weights (`33 × 512 / 4,096 = 4.125 bits/weight`)
with **zero extra AXI ports for scales** and **97.0% (`32/33`) compute utilization**. If `K / G` is
not a multiple of 4 (e.g., `K = 256, G = 128`), the final chunk carries only the remaining groups
and `in_rlast` resets the parser to expect a scale beat at the next row tile.

### 2. Why `8 × (P=16)` per PC beats one `P = 128` adder tree

fxl: each beat, 512bits (128) weights consumed, needing 128 individual macs. on each weight row, that's 128/8=16 macs. they add up via adder tree, of which sum added to the row' psum. 

fxl: weight row: mental model is, each weight row's width is K (input vector's dim). each weight row --> one output element (aka a "row") 


Consuming one 512-bit HBM beat per cycle requires `128` parallel `int4 × int8` MACs. Lab 5 showed
that widening a single combinational adder tree to `P = 64` drops `Fmax` to 252 MHz due to tree
depth and CLB routing spread. `gemv_row_bank.sv` instead fans one shared 128-bit BRAM read
(`s1_x`) across **`R = 8` independent `P = 16` pipelines**:

- Every row splits Lab 3's 4-level balanced LUT adder tree into two 2-level registered stages
  (`16 → 4` and `4 → 1`, `(* use_dsp = "no" *)`, `REG_PROD = 1`, `1 DSP48E2` for `S4`–`S5` scale
  multiply & 48-bit accumulation) to close 250 MHz on multi-SLR VU47P alongside 450 MHz HBM2.
- `act_mem` stays 128 bits wide (`512 × 128b = 2 × RAMB36E2` per PC, supporting `K ≤ 8,192`)
  instead of widening to 1,024 bits (`16 × RAMB36E2`/PC).
- When a row tile completes, all `R = 8` sign-extended `int64` results pack naturally into **one
  exact 512-bit AXI4 write beat** (`8 × 64b = 512b`).

### 3. Reusable 512-bit AXI4 Read DMA and round-robin output drain

- **[`rtl/axi_rd_dma_512.sv`](rtl/axi_rd_dma_512.sv):** factored out once and instantiated `C + 1`
  times (`C` weight channels + 1 activation loader). Issues strictly full-width, 64-byte-aligned
  `INCR` bursts (`ARSIZE = 6`, `ARADDR[5:0] == 0`, `SUPPORTS_NARROW_BURST=0` safe) clamped to 4 KB
  boundaries (`MAX_BURST = 64` beats = 4,096 B), with credit-based reservation (`FIFO_DEPTH = 128`,
  keeping two full 4 KB bursts in flight per HBM PC).
- **Round-robin `y` writeback (`m_axi_io`):** each channel buffers completed 512-bit result beats
  in a 64-entry output FIFO (`512` rows). The shared writer drains up to 16 beats per channel
  round-robin so no channel's FIFO ever fills and backpressures HBM weight reads even at
  `N = 4,096` (`128` output beats per channel).
- **Scaling further (`C = 16..32` on U55C / AWS F2):** replicating `axi_rd_dma_512 + gemv_row_bank`
  to 32 HBM2 PCs yields `4,096` lanes (`~168k LUTs` = ~13% of VU47P, `256 DSP48E2` = 2.8%,
  `64 RAMB36E2` = 3.2% for `K ≤ 8,192`), saturating all 32 PCs (460 GB/s peak). On UltraScale+
  (U55C / F2), all 32 HBM ports emerge in SLR0, so `C ≥ 16` requires floorplanning and AXI register
  slices across SLR boundaries ([docs/05-hbm.md](../../docs/05-hbm.md#2-how-user-logic-reaches-hbm-u55cf2-vs-alveo-v80)).

## Code map

| File | Role |
|---|---|
| [`rtl/gemv_row_bank.sv`](rtl/gemv_row_bank.sv) | Single-PC 128-lane bank (`R=8 × P=16`), dense 512b scale parser, `2×RAMB36` `act_mem` (`K ≤ 8,192`) |
| [`rtl/axi_rd_dma_512.sv`](rtl/axi_rd_dma_512.sv) | Reusable 512-bit 4 KB-safe credit-based AXI4 read DMA (`FIFO_DEPTH=128`, `MAX_BURST=64`) |
| [`rtl/gemv_hbm_core.sv`](rtl/gemv_hbm_core.sv) | Parameterized `C`-channel HBM GEMV core: `s_axi_control`, broadcast `act` loader, round-robin `y` writer |
| [`rtl/gemv_hbm_u50_top.sv`](rtl/gemv_hbm_u50_top.sv) | Flat-port Vitis top wrapper (`C = 4`: `m_axi_w0..w3` + `m_axi_io` + `s_axi_control`) |
| [`pack_weights.py`](pack_weights.py) | Packs `(N, K)` W4A8 matrices into `C` dense 512b interleaved-scale HBM streams + golden vectors |
| [`tb/tb_hbm_gemv.sv`](tb/tb_hbm_gemv.sv) | SV testbench with 4 pipelined 512b HBM BFMs + strict `AxSIZE==6` / 64 B / 4 KB assertions |
| [`u50/gemv_hbm_kernel.v`](u50/gemv_hbm_kernel.v), [`u50/kernel.xml`](u50/kernel.xml) | Verilog-2001 top wrapper + Vitis `ap_ctrl_hs` RTL kernel descriptor (`m_axi_io`, `m_axi_w0..w3`) |
| [`u50/package_u50_xo.tcl`](u50/package_u50_xo.tcl), [`u50/u50_hbm.cfg`](u50/u50_hbm.cfg) | Vivado 2022.1 `package_xo` + strict 1-to-1 `HBM[0..4]` connectivity config for Alveo U50 |
| [`u50/build_u50_xclbin.sh`](u50/build_u50_xclbin.sh), [`u50/bench_u50.py`](u50/bench_u50.py) | Alveo U50 `.xclbin` build script and `pyxrt` multi-PC bandwidth benchmark |
| [`f2/gemv_hbm_f2_wrapper.sv`](f2/gemv_hbm_f2_wrapper.sv) | AWS F2 `xdma_shell` wrapper: OCL BAR0 split (`ID="LLM9"` @ `0x1100`), bridgeless 512b `m_axi_io`, 4 weight ports |
| [`f2/apply_to_cl.py`](f2/apply_to_cl.py) | Patches AWS `cl_dram_hbm_dma` to 5 HBM2 ports (`PC15` I/O + `PC14..PC11` weights), SLR0/SLR1 register slices, and `Y1..Y3` SLR0 floorplan |
| [`f2/cl_lab9_hbm_smoke_test.sv`](f2/cl_lab9_hbm_smoke_test.sv), [`f2/bench_f2.py`](f2/bench_f2.py) | AWS HDK 5-PC HBM2+XDMA Shell-BFM smoke test and real `f2.6xlarge` OCL+XDMA sweep runner |

---

## How to run

```bash
# 1. Simulate (default suite up to K=4096, ~0.05 s in Verilator)
SIM=verilator ./run_sim.sh

# 2. Full 4096 x 4096 Llama-3-8B projection (16.78M weights, ~0.7 s in Verilator)
LARGE=1 SIM=verilator ./run_sim.sh

# 3. Vivado OOC synth + P&R (single-PC 128-lane bank or full 4-PC 512-lane top)
./run_impl.sh                          # TOP=gemv_row_bank (1 PC, 128 lanes)
TOP=gemv_hbm_u50_top ./run_impl.sh     # full 4-PC 512-lane AXI4 kernel

# 4. Build & benchmark on real Alveo U50 (akita-fpga-va, Vitis 2022.1 + XRT)
./u50/build_u50_xclbin.sh
source /opt/xilinx/xrt/setup.sh
python3 u50/bench_u50.py --xclbin /data00/scratch/ido/u50_hbm_gemv/gemv_hbm_kernel.xclbin --N 4096 --K 4096 --G 128
python3 u50/bench_u50.py --xclbin /data00/scratch/ido/u50_hbm_gemv/gemv_hbm_kernel.xclbin --N 1024 --K 8192 --tile 224 --G 128 --iters 10  # 969 MB large-N sweep

# 5. Patch AWS F2 cl_dram_hbm_dma, verify in HDK xsim, build VU47P DCP, and run on f2.6xlarge
cd "$AWS_FPGA_REPO_DIR" && source hdk_setup.sh
export CL_DIR="$AWS_FPGA_REPO_DIR/hdk/cl/examples/cl_dram_hbm_dma"
python3 ~/fpga0/labs/lab09_hbm_gemv/f2/apply_to_cl.py "$CL_DIR"
cd "$CL_DIR/verif/scripts" && make cl_lab9_hbm_smoke_test
cd "$CL_DIR/build/scripts" && ./aws_build_dcp_from_cl.py -c cl_dram_hbm_dma -m xdma_shell -r AggressiveExplore --no-encrypt
# After S3 upload + aws ec2 create-fpga-image, on f2.6xlarge:
sudo fpga-load-local-image -S 0 -I agfi-03816399797120efc
sudo "$AWS_FPGA_REPO_DIR/developer_resources/runtime_ami_builder/scripts/install_xdma_driver.sh" -d 0xf001
sudo -E env PATH=$PATH python3 labs/lab09_hbm_gemv/f2/bench_f2.py --sweep
```

## Results

Verified bit-exact against `common/quant.py` (`gemv_w4a8_golden`) under Verilator 5.054 (`-Wall`
lint-clean, 0 warnings, 0 AXI4 protocol errors, 12-cycle simulated HBM read latency):

```text
INFO=0x04081020 (C=4 R=8 P=16 MAX_K=8192)
case 0: N=  32 K= 256 G=128  cycles=    79  eff_MACs/cyc=103.7/512  HBM_BW@250MHz= 13.8 GB/s
case 1: N=  32 K= 128 G= 32  cycles=    61  eff_MACs/cyc= 67.1/512  HBM_BW@250MHz=  9.4 GB/s
case 2: N= 128 K= 512 G=128  cycles=   226  eff_MACs/cyc=290.0/512  HBM_BW@250MHz= 37.4 GB/s
case 3: N= 256 K=4096 G=128  cycles=  2502  eff_MACs/cyc=419.1/512  HBM_BW@250MHz= 54.0 GB/s
case 4: N=4096 K=4096 G=128  cycles= 34214  eff_MACs/cyc=490.4/512  HBM_BW@250MHz= 63.2 GB/s
TEST PASSED
```

On the `4096 × 4096` projection (`16.78M` weights = `8.65 MB` packed at `4.125 b/w`), all 4
channels sustain **98.8%** of peak beat rate (`33,792` beats/ch in `34,214` total cycles including
activation load and 32 KiB output writeback) and **490.4 / 512 MACs/cycle** (`98.8%` of the
`32/33 × 512 = 496.5` interleaved-scale ceiling), demanding `63.2 GB/s` @ 250 MHz (saturating 4
HBM2 PCs' `57.6 GB/s` peak at 225–250 MHz).

### Real Alveo U50 silicon (`akita-fpga-va`, Vitis 2022.1 + XRT, 225 MHz, 2026-12-28)

- **Packaging & link:** `package_u50_xo.tcl` `23 s` (`25,051` cells, 0 black boxes, `26.8 KB` `.xo`);
  `v++ -l` (`HBM[0..4]`, `-j 32`) **`50m57s`** (`32.5 MB` `.xclbin`).
- **Timing closure (225 MHz requested → 225 MHz achieved; HBM2 @ 450 MHz):**
  **`WNS = +0.055 ns`**, `TNS = 0.000 ns` (**0 failing endpoints** of 602,954), **`WHS = +0.009 ns`**,
  `WPWS = 0.000 ns`.
- **Kernel-only resource usage (`ulp_gemv_hbm_kernel_1_0`):**
  - **LUTs:** `33,524` (**3.85%** of U50's 871,680 — `26,356` logic + `7,168` LUTRAM for 512b FIFOs)
  - **FFs:** `16,944` (**0.97%** of 1,743,360)
  - **BRAM36:** `8` (**0.60%** of 1,344 — exact `4 PCs × 2 RAMB36E2` for `K ≤ 8,192` `act_mem`; `0` URAM)
  - **DSP48E2:** `32` (**0.54%** of 5,952 — exact `4 PCs × 8 rows`)
- **On-board bit-exact benchmarks (`u50/bench_u50.py`, weights resident in `HBM[0..3]`, 0 mismatches across every shape):**

| Shape (`N × K`, `G = 128`) | Packed HBM read | Avg `krnl().wait()` | Effective BW (incl. XRT launch) | % of 4-PC peak (`57.6 GB/s`) | Mismatches |
|---|---:|---:|---:|---:|---:|
| `256 × 4,096` (`1.05M` w) | 0.54 MB | 0.080 ms | 6.77 GB/s *(~55 µs launch bound)* | 11.8% | **0** |
| `4,096 × 4,096` (`16.8M` w) | 8.65 MB | 0.216 ms | 40.08 GB/s | 69.6% | **0** |
| `8,192 × 4,096` (`33.6M` w) | 17.30 MB | 0.412 ms | 41.95 GB/s | 72.8% | **0** |
| `4,096 × 8,192` (`33.6M` w) | 17.30 MB | 0.401 ms | 43.14 GB/s | 74.9% | **0** |
| `16,384 × 8,192` (`134M` w) | 69.21 MB | 1.496 ms | 46.25 GB/s | 80.3% | **0** |
| `32,768 × 8,192` (`268M` w) | 138.41 MB | 2.895 ms | 47.80 GB/s | 83.0% | **0** |
| `65,536 × 8,192` (`537M` w) | 276.82 MB | 5.492 ms | 50.40 GB/s | 87.5% | **0** |
| `131,072 × 8,192` (`1.07B` w) | 553.65 MB | 10.702 ms | 51.73 GB/s | 89.8% | **0** |
| **`229,376 × 8,192` (`1.88B` w)** | **968.88 MB** | **18.574 ms** | **52.16 GB/s** | **90.6%** | **0** |

As `N` grows and amortizes XRT's ~55 µs launch/wait overhead, sustained HBM2 bandwidth climbs to
**52.16 GB/s** (**13.04 GB/s per PC**, **90.6%** of the 4-PC 57.6 GB/s datasheet peak — right at
the HBM2 DRAM refresh + row-open ceiling) and **~20×** Lab 7's 1× U50 kernel while using `<4%` of
U50 LUTs. Board thermals (`xbutil examine -r thermal`): **FPGA 55 °C / HBM 50 °C** on short runs,
**FPGA 64 °C / HBM 59 °C** under sustained large-`N` streaming.

### Real AWS EC2 F2 silicon (`f2.6xlarge`, VU47P, Vivado 2025.2, 250 MHz, 2026-12-29)

- **Multi-PC HBM2 wiring:** `apply_to_cl.py` expands `cl_hbm_axi4.sv` from 1 to **5 active HBM2
  ports** (`NUM_OF_HBM_PORTS = 5`): Port 0 (`AXI_15` / `PC15` @ `0x11_E000_0000`) stays on
  `cl_axi_sc_2x2` for host XDMA + kernel `m_axi_io` (`act`/`y`), while Ports 1–4 (`AXI_14..AXI_11`
  / `PC14..PC11` @ `0x11_C000_0000..0x11_6000_0000`, **512 MiB/PC = 2 GiB** total) each get a
  dedicated `axi_register_slice` → `cl_axi_sc_1x1_wrapper` (`250 MHz 512b AXI4 → 450 MHz 256b
  AXI3`) → `cl_axi3_256b_reg_slice` feeding `m_axi_w0..w3`.
- **Verification & build:**
  - AWS HDK 2-stack HBM2 + XDMA Shell-BFM (`cl_lab9_hbm_smoke_test` on `akita-fpga-va`, Vivado
    2025.2 `xsim`): `16m24s`, `ID=0x4c4c4d39`, `INFO=0x04081020`, `PERF=363` cycles, **all 32 rows
    bit-exact across all 5 HBM2 PCs, 0 protocol errors**.
  - VU47P DCP build (`r8a.4xlarge`, `xdma_shell`, `A1/B2/C0/H2`, `--no-encrypt`): **`54m44s`**
    (`105.3 MiB` `.Developer_CL.tar`). Closing 250/450 MHz on the 3-SLR VU47P required three
    textbook timing fixes: (1) splitting `gemv_row_bank`'s 4-level adder tree into two 2-level
    stages, (2) registering both SLR0↔SLR1 crossings (`U_LAB9_OCL_SLR0_REG` and back-to-back
    `U_LAB9_IO_SLR0_REG` → `U_LAB9_IO_SLR_REG`), and (3) pinning Lab 9 into upper SLR0
    (`pblock_CL_LAB9_SLR0` in `Y1..Y3`) so `Y0` stays dedicated to the five 450 MHz HBM2 converters.
  - **Post-route timing (0 failing endpoints):** `clk_main_a0` (250 MHz) **`WNS = +0.038 ns`**,
    `clk_out1_cl_hbm_mmcm` (450 MHz) **`WNS = +0.005 ns`**, `**async_default**` `+0.006 ns`,
    **`WHS = +0.000 ns`**, `TNS = THS = 0.000`.
  - **Full CL cell usage (incl. 5-port HBM2 + stock DDR4):** `128,865` LUT1–6, `156,410` FF,
    `135` RAMB36E2, `10` RAMB18E2, **`32` DSP48E2** (+ `3` DSP48E1 in DDR4 MicroBlaze).
  - **AFI / AGFI (`us-west-2`):** **`afi-0352de4d7f40a3384`** / **`agfi-03816399797120efc`**
    (AFI backend generation **`22m51s`**, `f2.6xlarge` load **`31.187 s`**, `0x1d0f:0xf001`, Shell
    `0x10052623`).
- **On-board bit-exact benchmarks (`f2/bench_f2.py --sweep`, 0 mismatches and 0 AXI/protocol errors
  across all 10 shapes, `Vccint` power `8 W` avg / `10 W` max):**

| Shape (`N × K`, `G = 128`) | Packed HBM read | F2 HW `PERF` cyc | F2 HW ms | **F2 HW GB/s** | % of 4-PC (`57.6`) | F2 Wall ms | **F2 Wall GB/s** | U50 Wall GB/s (225 MHz) | Errs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `256 × 4,096` (`1.05M` w) | 0.54 MB | 3,210 | 0.013 | 42.10 | 73.1% | 0.018 | 30.83 | 6.77 | **0** |
| `4,096 × 4,096` (`16.8M` w) | 8.65 MB | 39,455 | 0.158 | **54.81** | 95.2% | 0.163 | **53.16** | 40.08 | **0** |
| `8,192 × 4,096` (`33.6M` w) | 17.30 MB | 78,118 | 0.312 | 55.37 | 96.1% | 0.317 | 54.53 | 41.95 | **0** |
| `4,096 × 8,192` (`33.6M` w) | 17.30 MB | 78,579 | 0.314 | 55.04 | 95.6% | 0.319 | 54.21 | 43.14 | **0** |
| `16,384 × 8,192` (`134M` w) | 69.21 MB | 310,352 | 1.241 | 55.75 | 96.8% | 1.246 | 55.54 | 46.25 | **0** |
| `32,768 × 8,192` (`268M` w) | 138.41 MB | 619,307 | 2.477 | 55.87 | 97.0% | 2.482 | 55.77 | 47.80 | **0** |
| `65,536 × 8,192` (`537M` w) | 276.82 MB | 1,237,082 | 4.948 | 55.94 | 97.1% | 4.953 | 55.89 | 50.40 | **0** |
| `131,072 × 8,192` (`1.07B` w) | 553.65 MB | 2,472,901 | 9.892 | 55.97 | 97.2% | 9.897 | 55.94 | 51.73 | **0** |
| `229,376 × 8,192` (`1.88B` w) | 968.88 MB | 4,326,372 | 17.305 | **55.99** | **97.2%** | 17.311 | **55.97** | 52.16 | **0** |
| **`458,752 × 8,192` (`3.76B` w)** | **1,937.77 MB** | **8,650,802** | **34.603** | **56.00** | **97.2%** | **34.609** | **55.99** | *(>256 MiB/PC)* | **0** |

**U50 vs. AWS F2 takeaways:**
- **Sustained HBM2 efficiency:** F2's 250 MHz core clock gives `64 GB/s` of AXI4 read capacity
  across 4 PCs — exceeding the `57.6 GB/s` physical HBM2 DRAM ceiling (`4 × 256b @ 450 MHz`), so
  the kernel hits **`56.00 GB/s`** (**`14.00 GB/s` per PC**, **`97.2%`** of the physical HBM2
  ceiling, **`108.6 GMAC/s`** / **`217.2 GOPS`** at **`8–10 W` `Vccint`**). On U50 at 225 MHz,
  core clock (`57.6 GB/s`) exactly equals HBM2 peak, so any HBM refresh bubble lowers sustained
  throughput to `52.16 GB/s` (`90.6%`).
- **Low-latency small/medium GEMV:** Direct OCL BAR0 polling adds only **`5–6 µs`** of host
  overhead (`Wall ms - HW ms`) versus XRT's `~55 µs` `krnl().wait()` overhead on U50, making a
  Llama-3-8B `4,096 × 4,096` projection **1.33× faster** wall-to-wall (`0.163 ms` / `53.16 GB/s`
  on F2 vs. `0.216 ms` / `40.08 GB/s` on U50).
- **2× per-PC capacity:** VU47P's 16 GiB HBM2 provides **512 MiB per PC** (2× U50's 256 MiB/PC),
  allowing `458,752 × 8,192` (**3.76 billion** int4 weights = `1.94 GB`, `462 MiB/PC`) to stream
  locally across 4 PCs with zero cross-stack lateral hops.
