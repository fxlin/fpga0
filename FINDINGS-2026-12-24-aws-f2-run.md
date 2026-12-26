# AWS EC2 F2 & Local Alveo U50 Real-Hardware Run Findings (2026-12-24)

End-to-end real-hardware execution across four distinct FPGA builds in AWS `projectx` (`228586924482`,
`us-west-2`, FPGA Developer AMI Ubuntu 1.19.4 / Vivado 2025.2, **`ami-0e0fdace04718c523`**) and the
local AMD Alveo U50 on `akita-fpga-va` (Vitis 2022.1, `xilinx_u50_gen3x16_xdma_5_202210_1`).

All temporary EC2 instances have been terminated (`describe-instances` returned `[]`).

See also the consolidated guide and cost/complexity analysis in
[`docs/FINDING-f2-vs-u50-comparison.md`](docs/FINDING-f2-vs-u50-comparison.md).

---

## 1. Summary of All 4 Real-Hardware Runs

| Design | Target | Shell / Memory / Host | AFI / AGFI (or `.xclbin`) | Load Time | Result |
|---|---|---|---|---:|---|
| **`cl_labs_0_4`** (Labs 0/1/2/4 workbench) | AWS `f2.6xlarge` (VU47P, `us-west-2c`) | `small_shell`, OCL BAR0, BRAM ROM | `afi-099cc680d0e5d33d2` / `agfi-0b7f90b2ffb3eb6cd` | **6.386 s** | **ALL LABS 0/1/2/4 PASSED**, `clk_main_a0 = 250.00 MHz` |
| **`cl_llm`** (Lab 9 Tiny LLM) | AWS `f2.6xlarge` (VU47P, `us-west-2c`) | `small_shell`, OCL BAR0, on-chip BRAM | `afi-07660c25047c9812d` / `agfi-01fa4923685e667cd` | **6.405 s** | **603/603 GEMV, 0 mismatches**, exact Shakespeare, `7.67 ms/tok` |
| **`cl_llm_hbm`** (Lab 8 HLS Tiny LLM) | AWS `f2.6xlarge` (VU47P, `us-west-2b`) | `xdma_shell`, **16 GiB HBM2 + XDMA** (`0x1d0f:0xf001`) | `afi-0ca21aca75fb2f4b5` / `agfi-02a56e2a548e5a798` | **28.193 s** | **603/603 GEMV, 0 mismatches**, exact Shakespeare, `2.156 ms/tok` pure |
| **`u50_vitis_llm`** (Lab 8 HLS Tiny LLM) | Local Alveo U50 (VU35P, `akita-fpga-va`) | Vitis/XRT, **8 GiB HBM2 + XDMA** (`pyxrt`) | `llm_gemv_kernel.xclbin` (30 MiB) | — | **603/603 GEMV, 0 mismatches**, exact Shakespeare, `1.689 ms/tok` pure |

Exact text produced on all three LLM hardware runs:
`'ROMEO:\nWhy, then the pardon the strangled and the strains,\nAnd then'`

### Extra detail: `cl_labs_0_4` (`f2.6xlarge`)
- Lab 0 (`counter`): `count32=50,026,681`, `wrap8=195,416`, `dt=0.2001 s`, measured **`clk_main_a0 = 250.00 MHz`**
- Lab 1 (`mac_int8`): 133 MAC ops, 0 mismatches
- Lab 2 (`dot_stream`): 26 vectors incl. backpressure stalls, 0 mismatches
- Lab 4 (`silu_lut` + 16-lane `silu_bank`): single 256/256, 16-lane bank 256/256, 0 mismatches

### Extra detail: Lab 9 Exercise 1 PCIe microbenchmark (`bench_pcie.py`, `N=100,000`)
- `peek(ID)`: **2.025 µs** (`493.7 kops/s`)
- `poke(W_D0)`: **0.997 µs** (`1002.7 kops/s`)
- Read/write ratio: **2.03×**
- Predicted token latency: **~7.55 ms/tok** (within 1.6% of measured `7.67 ms/tok`)

---

## 2. Three-Way Apples-to-Apples Real-Hardware Execution Comparison

All three run the exact same TinyLLM workload (`"ROMEO:\n"` + 60 new tokens = 67 tokens, **603 GEMV calls**,
54.0 KiB int4 weights / 67.5 KiB wire format, 6,916 beats/token). Both `cl_llm_hbm` and `u50_vitis_llm`
run the **exact same 33 generated Lab 8 Vitis HLS Verilog files**.

| Metric | F2 Lab 9 `cl_llm` (SV, BRAM+OCL) | F2 Lab 8 `cl_llm_hbm` (HLS, HBM2+XDMA) | U50 Lab 8 `u50_vitis_llm` (HLS, HBM2+XRT) |
|---|---:|---:|---:|
| Clock | **250 MHz** | **250 MHz** | 200 MHz |
| Post-route WNS | `+0.683 ns` | `+0.018 ns` | `+0.055 ns` |
| Weight memory | On-chip BRAM (`19 RAMB36`) | 16 GiB HBM2 (`0x10_0000_0000`) | 8 GiB HBM2 |
| Weight load time | `20 ms` (6,916 OCL beats) | `0.18 ms` cold / `0.08 ms` warm (128 KiB) | `0.11 ms` (128 KiB) |
| Engine HW time / token | `6,979 cyc` = **`27.9 µs`** | `82,461 cyc` = **`329.8 µs`** | *(not exposed via XRT)* |
| Kernel wait / token (pure) | — | **`0.480 ms`** (`53.3 µs/call`) | `0.618 ms` (`68.7 µs/call`) |
| Kernel wait / token (verified) | — | **`0.470 ms`** (`52.2 µs/call`) | `0.726 ms` (`80.7 µs/call`) |
| H2D act / token (pure) | (included in OCL) | `0.319 ms` (`os.pwrite` XDMA) | **`0.157 ms`** (`bo.sync` XRT) |
| D2H / C2H out / token (pure) | (included in OCL) | `0.439 ms` (`os.pread` XDMA) | **`0.176 ms`** (`bo.sync` XRT) |
| H2D act / token (verified) | — | `0.267 ms` | `0.160 ms` |
| D2H / C2H out / token (verified) | — | `0.477 ms` | `0.176 ms` |
| **Total wall / token (pure)** | — | `2.156 ms/tok` | **`1.689 ms/tok`** |
| **Total wall / token (verified)** | `7.67 ms/tok` | `2.434 ms/tok` | **`2.066 ms/tok`** |
| Mismatches (603 calls) | **0** | **0** (`dbg=0x00000000`) | **0** |

**Key hardware insight:**
- On **kernel compute**, F2 (`cl_llm_hbm` @ 250 MHz, `0.480 ms/tok` = `53.3 µs/call`) **beats** the U50
  (`0.618 ms/tok` = `68.7 µs/call`) by **1.29×**, matching the `250 / 200 = 1.25×` clock ratio plus
  lower OCL poll overhead vs XRT launch.
- On **host-to-device small DMA**, XRT's pinned `bo.sync` (`0.157 + 0.176 = 0.333 ms/tok`) beats raw
  Python `os.pwrite`/`os.pread` on `/dev/xdma0_*` (`0.319 + 0.439 = 0.758 ms/tok`) by **0.425 ms/tok**,
  which is the entire reason U50's wall time (`1.689 ms`) edges out F2 (`2.156 ms`).
- Meanwhile, Lab 9's tiny hand-written RTL kernel takes only `27.9 µs/tok` on-chip, but paying
  thousands of single-word PCIe BAR0 `peek`/`poke` calls inflates wall time to **`7.67 ms/tok`** —
  **3.56× slower** than streaming activations/outputs through XDMA + HBM2.

### Implementation & Integration Complexity (`u50_vitis_llm` vs `cl_llm_hbm` vs `cl_llm`)

| Dimension | U50 Lab 8 `u50_vitis_llm` | F2 Lab 8 `cl_llm_hbm` | F2 Lab 9 `cl_llm` |
|---|---:|---:|---:|
| **Compute kernel** | `107 LOC` C++ HLS (`llm_gemv_kernel.cpp`) | Same `107 LOC` C++ HLS *(33 exported `.v`/`.vh` files)* | `221 LOC` SV (`gemv_w4a8.sv`) |
| **Shell / AXI glue RTL** | **`0 LOC`** *(Vitis `v++ -l` auto-wires HBM2, SmartConnect, width conv, AXI-Lite from 4 `--connectivity.sp` lines)* | **`619 LOC` SV** (`llm_hls_f2_wrapper.sv`: full-width 64B-aligned 128→512b AXI4 read-bursting + write-coalescing bridge, OCL mux, ID/PERF/DBG CSRs) | `292 LOC` SV (`llm_accel_axil.sv` `258` + `cl_llm_hookup.svh` `34`) |
| **Build / CL integration glue** | **`34 LOC`** shell (`build_u50_xclbin.sh`) | `265 LOC` (`apply_to_cl.py` `255` patching `cl_dram_hbm_dma.sv`, `.vh`, `top.xsim.f`, `encrypt.tcl` + `run_sim.sh` `10`) | `83 LOC` (`apply_to_cl.py`) |
| **Extra verification / TBs** | **`0 LOC`** *(HLS C-sim + `v++` platform checks)* | **`377 LOC` SV** (`tb_hls_f2_wrapper.sv` `277` w/ strict 64B assertions + `cl_llm_hbm_smoke_test.sv` `100` HBM2+XDMA BFM test) | `60 LOC` SV (`cl_llm_smoke_test.sv`) |
| **Host runtime code** | **`154 LOC`** Python (`run_on_u50.py` via `pyxrt`; no `sudo`, no register map, no driver build) | `253 LOC` Python (`run_on_f2_hbm.py` `207` + `f2_bar.py` `46`; manual OCL `ap_ctrl_chain` + raw `/dev/xdma0_*` `pwrite`/`pread` at `0x10_0000_0000`; needs `sudo` + `xdma.ko` for `0xf001`) | `212 LOC` Python (`accel_driver.py` `106` + `f2_bar.py` `46` + `run_on_f2.py` `60`; `sudo` BAR0, no XDMA) |
| **Total hand-written LOC** *(excl. `common/`, `lab5_tinyllm/`)* | **`295 LOC`** *(3 files, **0 SV**)* | **`1,514 LOC`** wrapper/CL/TB/host (+ `107` shared HLS = **`1,621 LOC`**, **5.1–5.5×** U50) | `868 LOC` *(excl. optional 67-LOC `bench_pcie.py`)* |
| **Bring-up shakedown bugs** | **0** *(first-try pass)* | **3 HDK/shell bugs** (`top.xsim.f` & decl order, `cl_axi_sc_2x2` `SUPPORTS_NARROW_BURST=0` silent corruption, `encrypt.tcl` file list) + `create_afi.py` SCP hang + `xdma.ko` build | **0 RTL bugs** (`create_afi.py` SCP bypass only) |

**Takeaway:** Vitis on Alveo U50 eliminates all shell/HBM/DMA glue automatically (~**5.1–5.5× less code**,
zero SystemVerilog, zero `sudo`). On AWS F2, the extra ~1.2k LOC of SV bridge + CL patcher + XDMA
plumbing is a **one-time upfront cost**: future C++ HLS kernels with the same AXI4/AXI-Lite
signature can drop straight into `llm_hls_f2_wrapper.sv` and reuse it.

---

## 3. End-to-End Stage-by-Stage Compilation Time Comparison

| Stage | U50 `u50_vitis_llm` (akita, Vitis 2022.1, 2 SLRs) | F2 `small_shell` `cl_llm` / `cl_labs_0_4` (`r8a.4xlarge`) | F2 `xdma_shell` `cl_llm_hbm` (`r8a.4xlarge`, 3 SLRs) |
|---|---:|---:|---:|
| HLS C++ → Verilog (`v++ -c`) | **37 s** (449 KiB `.xo`, est. 411 MHz, II=1) | — (hand-written SV) | **37 s** *(reused exact akita `.xo` RTL!)* |
| HDK setup / encrypt / read | *(included in link)* | ~10 s | **6 s** (`19:08:40→19:08:46`) |
| Synthesis (`synth_design`) | **5m07s** *(114 IP jobs; BD/gen ~1m07s)* | ~33 s | **6m00s** (`19:08:46→19:14:46`) + 14 s DCP |
| Shell link (`link_design`) | **10m23s** *(cumulative `v++` task 2)* | ~1 min | **3m51s** (`19:15:00→19:18:51`, 1m17s link + 2m34s DCP/rpt) |
| Logic opt (`opt_design`) | **2m00s** | ~2 min | **2m34s** (`19:18:51→19:21:25`, 1m43s opt + 51 s DCP/rpt) |
| Placement (`place_design`) | **13m05s** | ~5 min *(incl. `phys_opt`)* | **11m06s** (`19:21:25→19:32:31`, `SSI_SpreadLogic_high`) |
| Physical opt (`phys_opt_design`) | *(within place/route)* | *(included above)* | **4m21s** (`19:32:31→19:36:52`, `AggressiveExplore`) |
| Routing (`route_design`) | **13m36s** (`13:26:22→13:39:58`) | ~1 min *(incl. tar)* | **5m18s** (`19:36:52→19:42:10`, `AggressiveExplore` + tar) |
| Bitstream + `.xclbin` (or `.tar`) | **~6m02s** (`13:39:58→13:46:00`) | *(tar above: `10.8–11.0 MiB`)* | *(tar above: `79.4 MiB`)* |
| **Total Vivado/Vitis build** | **46m21s (2,781 s)** | **`9m42s` (582 s) / `10m00s` (600 s)** | **`33m30s` (2,010 s)** *(+37 s HLS)* |
| AWS AFI backend (`create-fpga-image`) | **0 (none)** | **`13m06s` / `13m10s`** (parallel!) | **`19m28s` (1,168 s)** (`19:54:31→20:13:59`) |
| **Grand total end-to-end** | **`46m21s`** | **`22m48s` / `23m10s`** | **`53m35s`** *(+~11 s S3 upload)* |

Artifact sizes & F2 resource summary:
- **`cl_llm` (`small_shell`)**: `11.0 MiB` tarball, `WNS=+0.683 ns`, 19 `RAMB36E2`, 1 `DSP48E2`, 0 `.VIOLATED`
- **`cl_labs_0_4` (`small_shell`)**: `10.8 MiB` tarball, `WNS=+0.711 ns`, 9 `RAMB18E2`, 0 DSP, 0 `.VIOLATED`
- **`cl_llm_hbm` (`xdma_shell`)**: `79.4 MiB` (`83,240,960 bytes`) tarball, `WNS=+0.018 ns`, `TNS=0.000`, `WHS=+0.006 ns`, `THS=0.000`, `clk_out1_cl_hbm_mmcm` `+0.048 ns` @ 450 MHz, 86,773 LUT1–6, 117,822 FF, 135 `RAMB36E2`, 10 `RAMB18E2`, 20 `DSP48E2` (+ 3 `DSP48E1` in DDR4 MicroBlaze), 1 `HBM_TWO_STACK_INTF`, 0 URAM, 0 `.VIOLATED`
- **`u50_vitis_llm` (Alveo U50)**: `30 MiB` `.xclbin`, `WNS=+0.055 ns` (0 failing of 460,321 endpoints), `WHS=+0.009 ns`; card thermals post-run: FPGA `64–65 °C`, HBM `59–60 °C`

Note: AWS `cl_dram_hbm_dma` includes the **unused 64 GiB DDR4 controller + MicroBlaze** alongside
the 16 GiB HBM2 stacks. Disabling `DDR_PRESENT` for an HBM-only CL would trim DCP build time further.

---

## 4. `akita-fpga-va` vs AWS `r8a.4xlarge` — AWS HDK Shell-BFM `xsim` Latency

Vivado 2025.2 on `akita-fpga-va` lacks a `xcvu47p` Synth/Impl license (`Common 17-345`), **but `xsim`
needs no VU47P license** and runs the full unmodified `aws-fpga` (`-b f2`) Shell-BFM testbenches at
**1.0×–1.15×** the wall time of `r8a.4xlarge` for **$0**.

| Step / Testbench | `akita-fpga-va` ($0) | AWS `r8a.4xlarge` ($1.08/hr) | Ratio | Verified Output |
|---|---:|---:|---:|---|
| `git clone --depth 1 -b f2` | **1 s** | ~2 s | — | `/data00/scratch/ido/aws-fpga` |
| `source ./hdk_setup.sh` (IP/HLx + `git-lfs`) | **58 s** | ~45 s | — | Vivado 2025.2 HDK ready |
| `cl_llm_smoke_test` (cold, IP simlibs + OCL BFM) | **81 s** | ~80 s | ~1.0× | `ID=0x4c4c4d31`, `row0=0x40`, **PASSED** |
| `cl_labs_0_4_smoke_test` (warm, OCL BFM) | **20 s** | ~19 s | ~1.0× | Labs 0/1/2/4 + `silu_rom.hex`, **PASSED** |
| `cl_llm_smoke_test` (warm, OCL BFM) | **20 s** | — | — | `ID=0x4c4c4d31`, `row0=0x40`, **PASSED** |
| Combined cold `cl_llm` + warm `cl_labs_0_4` | **1m41s (101 s)** | **1m43s (103 s)** | **~1.0×** | Both **PASSED** |
| `cl_llm_hbm_smoke_test` (warm, 2-stack HBM2 + XDMA BFM) | **16m04s (964 s)** | **14m00s (840 s)** | **1.15×** | `ID=0x4c4c4d38`, `PERF=202`, `y[0]=64`, **PASSED** |

All future pre-build F2 simulation (including HBM2 + XDMA Shell-BFM protocol validation) should run
on `akita-fpga-va`, reserving AWS EC2 strictly for the final VU47P DCP build + AFI submission +
`f2.6xlarge` hardware run.

---

## 5. Shakedown Bugs Caught & Fixed

1. **`projectx` SCP `p-1215y8cr` hangs `create_afi.py`:** AWS's helper script probes EC2 regions blocked
   by SCP. **Fix:** Bypass `create_afi.py`; run `aws s3 cp` + `aws ec2 create-fpga-image --region us-west-2` directly.
2. **`silu_rom.hex` in AWS HDK v2.4 (`cl_labs_0_4`):** `generate_sim_file_list.py` feeds every file in
   `design/` to `xvlog` (syntax error on `.hex`), and `encrypt.tcl` skips `.hex` and uses `${src_post_enc_dir}`.
   **Fix:** Keep `silu_rom.hex` out of `design/`; copy to `build/scripts/`, `verif/scripts/`, and the
   `xsim` run dir; patch `encrypt.tcl` and add `read_mem` to `synth_cl_labs_0_4.tcl`.
3. **`cl_axi_sc_2x2` `SUPPORTS_NARROW_BURST=0` (`cl_llm_hbm`):** First HDK `xsim` run returned
   `y[0]=0x07d9768c` instead of `64`. **Fix:** Rewrote `extras/f2_hls_hbm_llm/rtl/llm_hls_f2_wrapper.sv`
   to emit strictly full-width 64B-aligned bursting reads (`ARSIZE=6`) and byte-masked coalescing
   writes (`AWSIZE=6`, `AWLEN=0`). Verified 603/603 in Verilator and `y[0]=64` in HDK `xsim`.
4. **`cl_dram_hbm_dma` `encrypt.tcl` explicit file list:** First DCP synth failed (`Synth 8-5809`)
   because `encrypt.tcl` omitted `llm_gemv_kernel*.{v,vh}` and `llm_hls_f2_wrapper.sv`. **Fix:** Patched
   `extras/f2_hls_hbm_llm/cl/apply_to_cl.py` to inject a `foreach` copy into `${src_post_enc_dir}`.
5. **Concurrent `hdk_setup.sh` / `make` race on `xsim_complib/xsim.ini`:** Run `hdk_setup.sh` once and
   cold `xsim` tests sequentially.
6. **SSH idle disconnect during 33m30s DCP build:** `task-499` dropped SSH mid-place, while Vivado kept
   running cleanly. Always pass `-o ServerAliveInterval=30 -o ServerAliveCountMax=60`.
7. **`aws_clkgen_deassert_resets` on `cl_llm_hbm`:** Exported in `libfpga_mgmt.so`; returns `29`
   (`FPGA_ERR_CLKGEN_NOT_FOUND`, harmless) and `HBM_STAT_REG` (`0x0300`) immediately reads `0x6` (ready).

---

## 6. Estimated AWS Spend & Teardown Verification

Approximate on-demand EC2 compute cost in `us-west-2` (public list prices ~`$1.08/hr` for
`r8a.4xlarge`, ~`$2.00/hr` for `f2.6xlarge` — verify in AWS Billing):
- `r8a.4xlarge` session 1 (`i-06b2b162555aa98b8`, `cl_llm` + `cl_labs_0_4` sims + parallel DCPs): ~25 min ≈ **~$0.45**
- `f2.6xlarge` session 1 (`i-099c9f0d017058e6b`, `cl_labs_0_4` + `cl_llm` + `bench_pcie.py`): ~4 min ≈ **~$0.13**
- `r8a.4xlarge` session 2 (`i-000f9f2b794590479`, `cl_llm_hbm` xsim + 33m30s DCP build + wait): ~89 min ≈ **~$1.60**
- `f2.6xlarge` session 2 (`i-00dc7d8e8712cc02b`, `cl_llm_hbm` XDMA driver + 2 runs): ~6 min ≈ **~$0.20**
- **Total estimated AWS spend (all 4 tracks):** **~$2.38** *(plus negligible S3 storage for ~101 MiB of tarballs)*.

Teardown check (`aws ec2 describe-instances --profile projectx --region us-west-2 --filters Name=instance-state-name,Values=pending,running,stopping,stopped`): **`[]`** (zero active instances).
