# Finding · AWS EC2 F2 vs Local AMD Alveo U50 — Full Comparison

Measured head-to-head comparison between **AWS EC2 F2** (`f2.6xlarge`, AMD Virtex UltraScale+
VU47P, 3 SLRs, 16 GiB HBM2, `projectx` `us-west-2`, AMI 1.19.4 / Vivado 2025.2) and a local
**AMD Alveo U50** (`akita-fpga-va`, VU35P, 2 SLRs, 8 GiB HBM2, Vitis 2022.1), captured on
**2026-12-24** using the exact same TinyLLM workload (`"ROMEO:\n"` + 60 new tokens = 67 tokens,
**603 GEMV calls**, 54.0 KiB int4 weights / 67.5 KiB on the wire, 6,916 beats/token).

For raw logs, exact timestamps, and teardown checks see
[`FINDINGS-2026-12-24-aws-f2-run.md`](FINDINGS-2026-12-24-aws-f2-run.md).

---

## Conclusion: Advice to Developers

1. **Run a hybrid workflow — offload everything pre-build to `akita-fpga-va`, use AWS only for the
   final VU47P DCP and short `f2.6xlarge` runs.**
   Verilator (~1 s), Vitis HLS `v++ -c` (37 s), KU5P/U50 OOC (~2 min), and even the full 2-stack
   HBM2 + XDMA AWS HDK `xsim` (`16m04s` vs `14m00s` on AWS) all run on `akita-fpga-va` at **$0**
   with no VU47P license. Always arm `sudo shutdown -h +60` on every EC2 launch, pass SSH keepalives
   (`-o ServerAliveInterval=30 -o ServerAliveCountMax=60`), and terminate immediately after DCP
   upload or hardware runs.

2. **Use our local Alveo U50 for iteration velocity; use AWS F2 for capacity and burst scale
   (not cost savings).**
   Our entire 4-track bring-up cost only **~$2.38** on AWS — a `$4,000` U50 takes **`325–1,923`
   active dev days** to break even. The U50's real advantage is **developer speed**: **5.1× less
   glue code** (`295` vs `1,514` LOC), zero SystemVerilog wrapper code, zero AFI wait, and zero
   cloud/driver ops. Reach for AWS F2 when we need 16 GiB HBM2 / 3-SLR VU47P silicon, parallel
   multi-node Vivado builds, or cloud-reproducible runs.

3. **Default to C++ Vitis HLS for compute kernels, and reuse our F2 shell wrapper.**
   Don't re-pay the ~1.2k-LOC F2 shell integration cost. Keep compute in portable C++ HLS and drop
   new kernels straight into [`labs/lab08_aws_f2/`](../labs/lab08_aws_f2/README.md)
   (`llm_hls_f2_wrapper.sv`, already fixed for `cl_axi_sc_2x2` `SUPPORTS_NARROW_BURST=0`). Reserve
   hand-written SystemVerilog for cycle-critical or custom streaming datapaths.

4. **Split control plane and data plane — use BAR0 only for CSRs, never to move tensors word by word.**
   BAR0 (the AWS Shell's OCL / AXI4-Lite MMIO window) handles one 32-bit word (4 bytes) per PCIe
   transaction with no bursting: measured `poke` = **`0.997 µs`** (~4 MB/s) and `peek` =
   **`2.025 µs`** (~2 MB/s). Pushing activations and reading results word by word in Lab 9 took
   **4,991 transactions/token**, inflating `27.9 µs` of compute to **`7.67 ms/tok`** (**275×**
   overhead — 99.6% spent moving data). Keep BAR0 strictly for control (base addresses, shapes,
   `ap_start`, status) and move all weights, activations, and outputs in bulk bursts over **DMA
   (XDMA / XRT) + HBM2** (GB/s class), which immediately cut wall time **3.6–4.5×** (`2.156 ms/tok`
   F2, `1.689 ms/tok` U50). The next big speedup is fusing multi-layer execution on-chip so host
   dispatch happens once per token instead of 9× per token — and using pinned/batched DMA instead of
   per-call Python `os.pwrite`/`os.pread`.

5. **Trim F2 build turnaround, and skip buying a commercial VU47P license.**
   Strip the unused 64 GiB DDR4 controller (`SH_DDR`) from HBM-only CLs, add
   `read_checkpoint -incremental` for kernel-only tweaks, and bypass `create_afi.py` (use
   `aws s3 cp` + `aws ec2 create-fpga-image --region us-west-2` under `projectx` SCP). Only put a
   VU47P license on `akita-fpga-va` if free academic AMD XUP floating licenses are available — a
   `~$3.6k–$4.6k` commercial license takes **~6,000+ AWS builds** (`~$0.60`/build on `r8a.4xlarge`)
   to pay back.

---

## 1. Real-Hardware Runs Summary

All four FPGA builds ran end-to-end on real silicon with **zero mismatches**:

| Design | Platform | Shell / Memory / Host | Image ID (or `.xclbin`) | Load Time | Result |
|---|---|---|---|---:|---|
| **`cl_labs_0_4`** ([`extras/f2_labs_workbench/`](../extras/f2_labs_workbench/README.md)) | AWS `f2.6xlarge` (`us-west-2c`) | `small_shell`, OCL BAR0, BRAM ROM | `afi-099cc680d0e5d33d2` / `agfi-0b7f90b2ffb3eb6cd` | **6.386 s** | **ALL LABS 0/1/2/4 PASSED**, `clk_main_a0 = 250.00 MHz` |
| **`cl_llm`** ([`extras/f2_axil_bram/`](../extras/f2_axil_bram/README.md)) | AWS `f2.6xlarge` (`us-west-2c`) | `small_shell`, OCL BAR0, on-chip BRAM | `afi-07660c25047c9812d` / `agfi-01fa4923685e667cd` | **6.405 s** | **603/603 GEMV, 0 mismatches**, wall `7.67 ms/tok` |
| **`cl_llm_hbm`** ([`labs/lab08_aws_f2/`](../labs/lab08_aws_f2/README.md)) | AWS `f2.6xlarge` (`us-west-2b`) | `xdma_shell`, **16 GiB HBM2 + XDMA** (`0x1d0f:0xf001`) | `afi-0ca21aca75fb2f4b5` / `agfi-02a56e2a548e5a798` | **28.193 s** | **603/603 GEMV, 0 mismatches**, wall `2.156 ms/tok` pure |
| **`u50_vitis_llm`** ([`labs/lab07_axi_kernel/u50/`](../labs/lab07_axi_kernel/u50/README.md)) | Local Alveo U50 (`akita-fpga-va`) | Vitis/XRT, **8 GiB HBM2 + XDMA** (`pyxrt`) | `gemv_w4a8_kernel.xclbin` (30 MiB) | — | **603/603 GEMV, 0 mismatches**, wall `1.689 ms/tok` pure |

Exact generated text on all three LLM hardware runs:
`'ROMEO:\nWhy, then the pardon the strangled and the strains,\nAnd then'`

---

## 2. Three-Way Apples-to-Apples Execution Comparison

`cl_llm_hbm` (AWS F2) and `u50_vitis_llm` (Alveo U50) execute the **exact same 33 generated
Lab 8 Vitis HLS Verilog files** (`gemv_w4a8_kernel`). `cl_llm` (Lab 9) executes the hand-written
SystemVerilog engine (`gemv_w4a8.sv`) with weights in on-chip BRAM over PCIe BAR0.

| Metric | F2 Lab 9 `cl_llm` (SV, BRAM+OCL) | F2 Lab 8 `cl_llm_hbm` (HLS, HBM2+XDMA) | U50 Lab 8 `u50_vitis_llm` (HLS, HBM2+XRT) |
|---|---:|---:|---:|
| Clock | **250 MHz** | **250 MHz** | 200 MHz |
| Post-route WNS | `+0.683 ns` | `+0.018 ns` | `+0.055 ns` |
| Weight memory | On-chip BRAM (`19 RAMB36`) | 16 GiB HBM2 (`0x10_0000_0000`) | 8 GiB HBM2 |
| Weight upload | `20 ms` (6,916 OCL beats) | `0.18 ms` cold / `0.08 ms` warm (128 KiB) | `0.11 ms` (128 KiB) |
| Engine HW time / token | `6,979 cyc` = **`27.9 µs`** | `82,461 cyc` = **`329.8 µs`** | *(not exposed by XRT)* |
| Kernel wait / token (pure) | — | **`0.480 ms`** (`53.3 µs/call`) | `0.618 ms` (`68.7 µs/call`) |
| Kernel wait / token (verified) | — | **`0.470 ms`** (`52.2 µs/call`) | `0.726 ms` (`80.7 µs/call`) |
| H2D act / token (pure) | *(incl. in OCL BAR0)* | `0.319 ms` (`os.pwrite` XDMA) | **`0.157 ms`** (`bo.sync` XRT) |
| D2H / C2H out / token (pure) | *(incl. in OCL BAR0)* | `0.439 ms` (`os.pread` XDMA) | **`0.176 ms`** (`bo.sync` XRT) |
| H2D + D2H/C2H total (pure) | — | `0.758 ms/tok` | **`0.333 ms/tok`** |
| **Wall time / token (pure)** | — | `2.156 ms/tok` | **`1.689 ms/tok`** |
| **Wall time / token (verified)** | `7.67 ms/tok` | `2.434 ms/tok` | **`2.066 ms/tok`** |
| Mismatches (603 calls) | **0** | **0** (`dbg=0x00000000`) | **0** |

### Why each number lands where it does
- **Kernel compute:** F2 (`cl_llm_hbm` @ 250 MHz, `0.480 ms/tok` = `53.3 µs/call`) beats U50
  (`0.618 ms/tok` = `68.7 µs/call`) by **1.29×**, closely matching the `250 / 200 = 1.25×` clock
  ratio plus lower raw OCL poll overhead vs XRT launch.
- **Small-DMA overhead:** XRT's pinned `bo.sync` (`0.157 + 0.176 = 0.333 ms/tok`) beats raw Python
  `os.pwrite`/`os.pread` on `/dev/xdma0_*` (`0.319 + 0.439 = 0.758 ms/tok`) by **`0.425 ms/tok`**,
  which fully accounts for U50's lower wall time (`1.689 ms` vs `2.156 ms`).
- **Coprocessor boundary (`bench_pcie.py`, `N=100,000` on `f2.6xlarge`):**
  - `peek(ID)`: **`2.025 µs/call`** (`493.7 kops/s`)
  - `poke(W_D0)`: **`0.997 µs/call`** (`1002.7 kops/s`), read/write ratio **2.03×**
  - Predicted Lab 9 wall time (4,991 txns/tok): **`~7.55 ms/tok`** (within 1.6% of measured `7.67 ms/tok`).
  - Even though Lab 9's BRAM engine computes a token in just `27.9 µs`, per-word BAR0 polling
    inflates wall time **275×** to `7.67 ms/tok` (**3.56× slower** than `cl_llm_hbm`'s XDMA+HBM2 path).

---

## 3. Implementation & Integration Complexity

| Dimension | U50 Lab 8 `u50_vitis_llm` | F2 Lab 8 `cl_llm_hbm` | F2 Lab 9 `cl_llm` |
|---|---:|---:|---:|
| **Compute kernel** | `107 LOC` C++ HLS (`gemv_w4a8_kernel.cpp`) | Same `107 LOC` C++ HLS *(33 exported `.v`/`.vh` files)* | `221 LOC` SV (`gemv_w4a8.sv`) |
| **Shell / AXI glue RTL** | **`0 LOC`** *(Vitis `v++ -l` auto-wires HBM2, SmartConnect, width conv, AXI-Lite from 4 `--connectivity.sp` lines)* | **`619 LOC` SV** (`llm_hls_f2_wrapper.sv`: full-width 64B-aligned 128→512b AXI4 read-bursting + write-coalescing bridge, OCL mux, ID/PERF/DBG CSRs) | `292 LOC` SV (`llm_accel_axil.sv` `258` + `cl_llm_hookup.svh` `34`) |
| **Build / CL integration glue** | **`34 LOC`** shell (`build_u50_xclbin.sh`) | `265 LOC` (`apply_to_cl.py` `255` patching `cl_dram_hbm_dma.sv`, `.vh`, `top.xsim.f`, `encrypt.tcl` + `run_sim.sh` `10`) | `83 LOC` (`apply_to_cl.py`) |
| **Extra verification / TBs** | **`0 LOC`** *(HLS C-sim + `v++` platform checks)* | **`377 LOC` SV** (`tb_hls_f2_wrapper.sv` `277` w/ strict 64B assertions + `cl_llm_hbm_smoke_test.sv` `100` HBM2+XDMA BFM test) | `60 LOC` SV (`cl_llm_smoke_test.sv`) |
| **Host runtime code** | **`154 LOC`** Python (`run_on_u50.py` via `pyxrt`; no `sudo`, no register map, no driver build) | `253 LOC` Python (`run_on_f2_hbm.py` `207` + `f2_bar.py` `46`; manual OCL `ap_ctrl_chain` + raw `/dev/xdma0_*` `pwrite`/`pread` at `0x10_0000_0000`; needs `sudo` + `xdma.ko` for `0xf001`) | `212 LOC` Python (`accel_driver.py` `106` + `f2_bar.py` `46` + `run_on_f2.py` `60`; `sudo` BAR0, no XDMA) |
| **Total hand-written LOC** *(excl. `common/`, `lab5_gemv_coprocessor/`)* | **`295 LOC`** *(3 files, **0 SV**)* | **`1,514 LOC`** wrapper/CL/TB/host (+ `107` shared HLS = **`1,621 LOC`**, **5.1–5.5×** U50) | `868 LOC` *(excl. optional 67-LOC `bench_pcie.py`)* |
| **Bring-up shakedown bugs** | **0** *(first-try pass)* | **3 HDK/shell bugs** (`top.xsim.f` & decl order, `cl_axi_sc_2x2` `SUPPORTS_NARROW_BURST=0`, `encrypt.tcl` file list) + `create_afi.py` SCP hang + `xdma.ko` build | **0 RTL bugs** (`create_afi.py` SCP bypass only) |

**Takeaway:** Vitis on U50 automates all HBM/SmartConnect/DMA plumbing (~**5.1–5.5× less code**,
zero SystemVerilog, zero `sudo`). On F2, the extra ~1.2k LOC of SV bridge, CL patcher, and XDMA
plumbing is a **one-time upfront cost**: new C++ HLS kernels sharing the same AXI4/AXI-Lite
signature can drop straight into `llm_hls_f2_wrapper.sv` and reuse it.

---

## 4. End-to-End Stage-by-Stage Compilation Time

| Stage | U50 `u50_vitis_llm` (akita, Vitis 2022.1, 2 SLRs) | F2 `small_shell` `cl_llm` / `cl_labs_0_4` (`r8a.4xlarge`) | F2 `xdma_shell` `cl_llm_hbm` (`r8a.4xlarge`, 3 SLRs) |
|---|---:|---:|---:|
| HLS C++ → Verilog (`v++ -c`) | **37 s** (449 KiB `.xo`, est. 411 MHz, II=1) | — *(hand-written SV)* | **37 s** *(reused exact akita `.xo` RTL)* |
| HDK setup / encrypt / read | *(incl. in link)* | ~10 s | **6 s** (`19:08:40→19:08:46`) |
| Synthesis (`synth_design`) | **5m07s** *(114 IP jobs; BD/gen ~1m07s)* | ~33 s | **6m00s** (`19:08:46→19:14:46`) + 14 s DCP |
| Shell link (`link_design`) | **10m23s** *(cumulative `v++` task 2)* | ~1 min | **3m51s** (`19:15:00→19:18:51`) |
| Logic opt (`opt_design`) | **2m00s** | ~2 min | **2m34s** (`19:18:51→19:21:25`) |
| Placement (`place_design`) | **13m05s** | ~5 min *(incl. `phys_opt`)* | **11m06s** (`19:21:25→19:32:31`, `SSI_SpreadLogic_high`) |
| Physical opt (`phys_opt_design`) | *(within place/route)* | *(incl. above)* | **4m21s** (`19:32:31→19:36:52`, `AggressiveExplore`) |
| Routing (`route_design`) | **13m36s** (`13:26:22→13:39:58`) | ~1 min *(incl. tar)* | **5m18s** (`19:36:52→19:42:10`, `AggressiveExplore` + tar) |
| Bitstream + `.xclbin` (or `.tar`) | **~6m02s** (`13:39:58→13:46:00`) | *(tar: `10.8–11.0 MiB`)* | *(tar: `79.4 MiB`)* |
| **Total Vivado/Vitis build** | **46m21s (2,781 s)** | **`9m42s` (582 s) / `10m00s` (600 s)** | **`33m30s` (2,010 s)** *(+37 s HLS)* |
| AWS AFI backend (`create-fpga-image`) | **0 (none)** | **`13m06s` / `13m10s`** *(parallel)* | **`19m28s` (1,168 s)** (`19:54:31→20:13:59`) |
| **Grand total end-to-end** | **`46m21s`** | **`22m48s` / `23m10s`** | **`53m35s`** *(+~11 s S3 upload)* |

### Key toolchain & architecture notes
- **Vivado vs Vitis:** **Vivado** is the RTL-to-bitstream engine (`xsim`, synth, P&R, timing closure).
  **Vitis** sits on top: `v++ -c` (Vitis HLS: C++ → Verilog `.xo`), `v++ -l` (auto-links kernels to
  the Alveo shell and invokes Vivado internally to build `.xclbin`), and **XRT** (`pyxrt` / C++ host
  runtime). AWS F2 has no official Vitis `v++ -l` platform yet, so we used Vitis HLS only for the
  37 s C++→Verilog step and reused those raw Verilog files inside AWS's Vivado HDK (`cl_llm_hbm`).
- **DCP vs AFI:** On U50, Vitis produces the final `.xclbin` in one shot. On F2, your Vivado build
  outputs a **DCP** (Design Checkpoint tarball, `.Developer_CL.tar`), which AWS's backend then
  stitches into its locked shell, checks, signs, and encrypts into an **AFI** (`afi-...` / `agfi-...`).
  In `us-west-2`, AFI wait was **13m06s–13m10s** for `small_shell` (`11 MiB`) and **19m28s** for
  `xdma_shell` (`79.4 MiB`) — faster than the ~25 min observed in `us-east-1` on 2026-12-12.
- **SLRs (Super Logic Regions):** Large AMD UltraScale+ FPGAs stack multiple dies on a silicon
  interposer: KU5P = **1 SLR**, Alveo U50 (VU35P) = **2 SLRs**, AWS F2 (VU47P) = **3 SLRs**.
  Cross-SLR routing over interposer SLL wires forces `SSI_SpreadLogic_high` + `AggressiveExplore`
  and explains much of the longer placement/routing time on HBM-enabled shells.
- **Faster future F2 builds:**
  1. Disable unused 64 GiB DDR4 (`SH_DDR` + MicroBlaze calibration core) in an HBM-only CL.
  2. Enable Vivado **incremental synthesis & implementation** (`read_checkpoint -incremental prev.post_route.dcp`)
     when tweaking only the ~2k-LUT kernel inside the 86k-LUT shell (typically **2–5×** faster P&R;
     note the AWS AFI step is never incremental).
  3. Vivado caps P&R multithreading at **8 threads**, so extra CPU cores beyond ~8–16 vCPUs give
     diminishing returns.

---

## 5. Local CPU Offload (`akita-fpga-va`) & Simulation vs Real Silicon

Vivado 2025.2 on `akita-fpga-va` has `xcvu47p` device files installed, **but no VU47P synth/impl
license** (`ERROR: [Common 17-345]`). However, **`xsim` requires no VU47P license** and runs the
full unmodified `aws-fpga` (`-b f2`) Shell-BFM testbenches locally for **$0**:

| Step / Testbench | `akita-fpga-va` ($0) | AWS `r8a.4xlarge` ($1.08/hr) | Ratio | Verified Output |
|---|---:|---:|---:|---|
| `git clone --depth 1 -b f2` | **1 s** | ~2 s | — | `/data00/scratch/ido/aws-fpga` |
| `source ./hdk_setup.sh` (IP/HLx + `git-lfs`) | **58 s** | ~45 s | — | Vivado 2025.2 HDK ready |
| `cl_llm_smoke_test` (cold, IP simlibs + OCL BFM) | **81 s** | ~80 s | ~1.0× | `ID=0x4c4c4d31`, `row0=0x40`, **PASSED** |
| `cl_labs_0_4_smoke_test` (warm, OCL BFM) | **20 s** | ~19 s | ~1.0× | Labs 0/1/2/4 + `silu_rom.hex`, **PASSED** |
| `cl_llm_smoke_test` (warm, OCL BFM) | **20 s** | — | — | `ID=0x4c4c4d31`, `row0=0x40`, **PASSED** |
| Combined cold `cl_llm` + warm `cl_labs_0_4` | **1m41s (101 s)** | **1m43s (103 s)** | **~1.0×** | Both **PASSED** |
| `cl_llm_hbm_smoke_test` (warm, 2-stack HBM2 + XDMA BFM) | **16m04s (964 s)** | **14m00s (840 s)** | **1.15×** | `ID=0x4c4c4d38`, `PERF=202`, `y[0]=64`, **PASSED** |

- **What stays license-blocked on `akita-fpga-va`:** only the `xcvu47p` Vivado DCP build
  (`33m30s` for `xdma_shell`, `~10 min` for `small_shell`) and AWS's AFI backend (`13–19 min`).
  A commercial Vivado Enterprise license (~$3.6k–$4.6k) takes ~5,000+ builds to break even vs
  AWS's bundled license (`~$0.60`/build on `r8a.4xlarge` on-demand, less on Spot). A free academic
  AMD XUP floating license would unlock local VU47P DCP builds if available.

### What CPU simulation vs Vivado P&R vs real silicon can answer

| Question | CPU Sim (`Verilator` / `xsim` + BFM) | CPU Vivado P&R | Real FPGA Silicon |
|---|:---:|:---:|:---:|
| Bit-exact math & protocol bugs (`SUPPORTS_NARROW_BURST=0`, AXI) | **Yes** | — | Yes |
| Reset, `X`-state, BRAM/ROM init (`silu_rom.hex`), cycle counts | **Yes** | — | Yes |
| Area (LUT/FF/BRAM/DSP) & Fmax / static timing closure | — | **Yes** | — |
| Real PCIe/XDMA/XRT host latency (`peek=2.025 µs`, `poke=0.997 µs`) | — | — | **Only silicon** |
| OS/driver bring-up (`xdma.ko`, AFI load, `libfpga_mgmt`, XRT) | — | — | **Only silicon** |
| Full LLM token generation at real scale (not 1-row microbench) | Toy models only (Verilator)* | — | **Only silicon** |
| Real PLL clock (`250.00 MHz`), HBM calibration, thermals (`64–65 °C`) | — | — | **Only silicon** |

*\*Full 2-stack HBM2 `xsim` took **16 minutes** to simulate a single 64-byte row; real silicon runs
all 603 GEMV calls in ~0.1–0.15 s.*

---

## 6. Cost & Break-Even: AWS F2 vs Local $4,000 Alveo U50

Approximate public on-demand pricing in `us-west-2` (verify in AWS Billing):
`r8a.4xlarge` ≈ **`$1.08/hr`** (build host, VU47P license included),
`f2.6xlarge` ≈ **`$1.98–$2.00/hr`** (FPGA run host). Spot cuts builder cost further.

| Usage Pattern | Builder (`r8a.4xlarge`) | Runtime (`f2.6xlarge`) | Est. Daily Spend | Break-Even vs $4,000 U50 |
|---|---:|---:|---:|---:|
| **Light dev** (2 × 30 min builds + 30 min run) | 1.0 hr (`$1.08`) | 0.5 hr (`$1.00`) | **~$2.08/day** | ~1,923 dev days |
| **Typical active dev** (4 × 30 min builds + 2 hr run) | 2.0 hr (`$2.16`) | 2.0 hr (`$4.00`) | **~$6.16/day** | ~649 dev days |
| **Heavy bring-up** (4 hr builds + 4 hr run) | 4.0 hr (`$4.32`) | 4.0 hr (`$8.00`) | **~$12.32/day** | ~325 dev days |
| **All-day dedicated** (6 hr builds + 8 hr run) | 6.0 hr (`$6.48`) | 8.0 hr (`$16.00`) | **~$22.48/day** | ~178 dev days |

- **Actual total spend for this entire 4-track session (2026-12-24):** **~$2.38** (25 min + 89 min
  `r8a.4xlarge`, 4 min + 6 min `f2.6xlarge`, plus negligible S3 storage for ~101 MiB of tarballs).
- **Do you still need a local U50 if you have AWS F2?**
  - **U50 wins** for fast iteration (zero AFI wait, zero cloud ops, 5× simpler Vitis/XRT flow, no
    risk of forgetting a `$2/hr` instance running).
  - **AWS F2 wins** for **larger silicon** (VU47P 3 SLRs / 16 GiB HBM2 vs U50 2 SLRs / 8 GiB HBM2),
    **burst parallelism** (spin up N builders or multiple FPGAs on demand), and **reproducible
    cloud environments**.
  - **Best hybrid workflow:** keep `akita-fpga-va` (+ U50 if already owned) for HLS compilation,
    Verilator, KU5P OOC checks, and full AWS HDK `xsim` Shell-BFM tests at **$0**; burst to AWS EC2
    only for the final VU47P DCP build, AFI signing, and `f2.6xlarge` hardware runs.

---

## 7. Shakedown Bugs Caught & Fixed (2026-12-24)

1. **`projectx` SCP `p-1215y8cr` hung `create_afi.py`** — bypassed with direct `aws s3 cp` +
   `aws ec2 create-fpga-image --region us-west-2`.
2. **`silu_rom.hex` in AWS HDK v2.4 (`cl_labs_0_4`)** — kept out of `design/` (so `xvlog` ignores it),
   copied to `build/scripts/`, `verif/scripts/`, and `xsim` run dir; patched `encrypt.tcl`
   (`${src_post_enc_dir}`) and added `read_mem` to `synth_cl_labs_0_4.tcl`.
3. **`cl_axi_sc_2x2` `SUPPORTS_NARROW_BURST=0` (`cl_llm_hbm`)** — first HDK `xsim` returned
   `y[0]=0x07d9768c`; rewrote `llm_hls_f2_wrapper.sv` to emit strictly full-width 64B-aligned
   bursting reads (`ARSIZE=6`) and coalescing byte-masked writes (`AWSIZE=6`, `AWLEN=0`).
4. **`cl_dram_hbm_dma` `encrypt.tcl` explicit file list** — injected `foreach` copy for
   `gemv_w4a8_kernel*.{v,vh}` and `llm_hls_f2_wrapper.sv` before `chmod +w`.
5. **Concurrent `hdk_setup.sh` / `make` race on `xsim_complib/xsim.ini`** — source once, run cold
   sims sequentially.
6. **SSH idle disconnect during 33m30s DCP build** — always pass
   `-o ServerAliveInterval=30 -o ServerAliveCountMax=60`.
7. **`aws_clkgen_deassert_resets` on `cl_llm_hbm`** — exported in `libfpga_mgmt.so`; returns `29`
   (`FPGA_ERR_CLKGEN_NOT_FOUND`, harmless) while `HBM_STAT_REG` (`0x0300`) reads `0x6` (ready).
