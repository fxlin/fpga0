# AWS EC2 F2 `N = 64, USE_DSP = 1` Systolic MXU Run Findings (2026-12-30)

Real-silicon evaluation of our parameterized $64 \times 64$ **double-buffered `W4A8`/`W8A8`
weight-stationary systolic MXU** ([`labs/lab20_mxu`](../labs/lab20_mxu/README.md), evolved from
[Lab 10](../labs/lab10_systolic_gemm/README.md)) on **AWS EC2 F2** (`f2.6xlarge`, Virtex
UltraScale+ `xcvu47p-fsvh2892-2-e`, `xdma_shell`, `us-west-2`, Vivado 2025.2, FPGA Developer AMI
1.19.4 `ami-0e0fdace04718c523`).

- **AFI / AGFI (`us-west-2`):** **`afi-092ee0678a7015dc0`** / **`agfi-0c611ff1328992c4d`**
  (Shell `0x10052623`, `0x1d0f:0xf001`, AFI build `35m04s`, `f2.6xlarge` load **`32.769 s`**).
- **Headline silicon result:** **0 mismatches** and **0 AXI/protocol errors** across all **13**
  W4A8 and W8A8 shapes in both end-to-end (`0x7`) and split pure-SRAM (`0x1 → 0x2 → 0x4`) modes,
  reaching **`2,040.0 GOPS` (`2.040 TOPS`) HW / `1,981.2 GOPS` wall (`99.6%` of the `2,048.0 GOPS`
  peak @ 250 MHz)** in W4A8 and **`2,039.8 GOPS` HW / `1,982.7 GOPS` wall (`99.6%`)** in W8A8 at
  **`10 W` avg / `12 W` max `Vccint`** (~`204 GOPS/W` on `Vccint`).

---

## 1. Architecture & Multi-SLR Floorplanning on VU47P

- **Compute & on-chip SRAM:** `N = 64, USE_DSP = 1, SRAM_DEPTH = 4096, DOUBLE_BUF_W = 1,
  PIPE_CTRL = 1, SUPPORT_W8 = 1` (`ID = 0x4C4C_4D41` `"LLMA"`, `INFO = 0x4004_010C`, `CAP = 0x3`).
  - `4,096` `DSP48E2` PEs + `64` bottom-edge scale `DSP48E2`s + `4` address/count DSPs = **`4,164`
    `DSP48E2` (`46.14%` of VU47P's 9,024)**.
  - `act_sram` (`4096 × 512b` = `256 KiB` = `8` `URAM288`) + `out_sram` (`4096 × 3072b` = `1.5 MiB`
    = `43` `URAM288`) = **`51` `URAM288` (`5.31%`), `0` `BRAM36`**.
- **2-port HBM2 `xdma_shell` integration ([`labs/lab20_mxu/f2/apply_to_cl.py`](../labs/lab20_mxu/f2/apply_to_cl.py)):**
  - Port 0 (`AXI_15` / `PC15` @ `0x11_E000_0000`): stock `cl_axi_sc_2x2` serving host XDMA +
    kernel `m_axi_io` (`act`/`y` staging) through SLR1 register slice `U_LAB10_IO_SLR_REG`.
  - Port 1 (`AXI_14` / `PC14` @ `0x11_C000_0000`, 512 MiB): 1 dedicated `250 MHz 512b AXI4 →
    450 MHz 256b AXI3` converter (`cl_axi_sc_1x1_wrapper` + `cl_axi3_256b_reg_slice`) fed from
    SLR1 through `U_LAB10_W_SLR_REG` → `CL_HBM/u_w_reg_250`.
- **Critical 3-SLR floorplanning lesson (`pblock_CL_LAB10` vs. `pblock_CL_HBM_Y0`):**
  1. Each VU47P SLR is `96` DSP sites tall (`4 × 24`), so an intact `64`-PE vertical `DSP48E2`
     column consumes one full physical DSP column (`64 + 64 > 96`). With `~24–30` physical DSP
     columns per SLR, `64` columns must span all **3 SLRs**.
  2. An intermediate attempt that restricted `U_LAB10_SYS_F2` to `pblock_CL_LAB10` (excluding
     `X6..X7` of SLR2 and `Y0` of SLR0) cut the available full-height DSP columns below 64, forcing
     Vivado to split vertical `p_out → p_in` cascades across SLR boundaries (`g_row[55] →
     g_row[56]`, `WNS = −1.053 ns`, `TNS = −6,423 ns`).
  3. Leaving `U_LAB10_SYS_F2` **unpinned inside `pblock_CL`** (all 3 SLRs open) while pinning only
     `CL_HBM` tightly to `SLR0 Y0` (`pblock_CL_HBM_Y0` in `CLOCKREGION_X0Y0:CLOCKREGION_X7Y0`)
     resolved both bottlenecks simultaneously: every `64`-PE vertical cascade stayed intact inside
     a single SLR, and `CL_HBM`'s 450 MHz `AXI3` register slices stayed right next to the HBM2 pins
     (flipping `clk_out1_cl_hbm_mmcm` from `−0.068 ns` to **`+0.024 ns`**).

---

## 2. Build Timing & Post-Route Resource Utilization (`xcvu47p-fsvh2892-2-e`)

- **Pre-build HDK `xsim` (`akita-fpga-va`, Vivado 2025.2, $0):** `cl_lab10_systolic_smoke_test`
  passed first try (`20m33s`, `ID=0x4c4c4d41`, `INFO=0x4004010c`, all 512 outputs bit-exact across
  both `0x7` and split `0x1 → 0x2 → 0x4` modes, 0 protocol errors).
- **VU47P DCP build (`r8a.4xlarge`, `xdma_shell`, `A1/B2/C0/H2`, `--no-encrypt`):**
  - Synthesis (`SynthCL`): `~16 min` (`138 MiB` `post_synth.dcp`).
  - Implementation (`ImplCL`: `link`, `opt`, `place`, `phys_opt`, `route`): **`1h25m38s`**
    (`223.1 MiB` `2026_12_30-152931.Developer_CL.tar`).
- **Post-route timing (0 setup / 0 hold failing endpoints across 966,783 paths):**
  - `clk_main_a0` (`250 MHz`, 868,200 endpoints): **`WNS = +0.004 ns`**, `TNS = 0.000 ns`,
    **`WHS = +0.007 ns`**, `THS = 0.000 ns`, `WPWS = +1.300 ns`.
  - `clk_out1_cl_hbm_mmcm` (`450 MHz`, 22,282 endpoints): **`WNS = +0.024 ns`**, `TNS = 0.000 ns`,
    **`WHS = +0.014 ns`**, `WPWS = +0.001 ns`.
  - `**async_default**` (`clk_out1_cl_hbm_mmcm`): **`+0.125 ns`**.

| Resource | Kernel (`U_LAB10_SYS_F2`) | `%` of VU47P | Full CL (`cl_dram_hbm_dma`) | SLR0 / SLR1 / SLR2 (chip total) |
|---|---:|---:|---:|---|
| **CLB LUTs** | **`14,123`** *(8,188 logic + 1,758 LUTRAM + 4,177 SRL)* | **1.08%** | `86,904` | `16,452` / `34,940` / `38,434` (`3.7%` / `8.1%` / `8.9%`) |
| **CLB FFs** | **`58,004`** | **2.22%** | `177,002` | `36,089` / `81,838` / `69,402` (`4.1%` / `9.5%` / `8.0%`) |
| **`URAM288`** | **`51`** *(8 `act_sram` + 43 `out_sram`)* | **5.31%** | `51` | `0` / **`51` (`15.9%`)** / `0` |
| **`BRAM36` / `BRAM18`** | **`0` / `0`** | **0.00%** | `127` / `10` | `27` / `55` / `45` (`RAMB36`) |
| **`DSP48E2`** | **`4,164`** *(4,096 PE + 64 scale + 4 ctrl)* | **46.14%** | `4,167` | **`1,088` (`37.8%`)** / **`1,604` (`52.2%`)** / **`1,475` (`48.0%`)** |
| **SLL crossings** | — | — | `7,965` total | `SLR0↔SLR1`: `3,219` (`14.0%`); `SLR1↔SLR2`: `4,746` (`20.6%`) |

### AWS F2 Shell & `cl_dram_hbm_dma` Infrastructure Overhead

On AWS F2, platform overhead has **two separate layers**:

1. **Locked AWS Static Shell (`SH`, outside `pblock_CL`):** enforced by DFX floorplan
   (`xdma_shell_level_1_fp_cl.xdc` / `small_shell_level_1_fp_cl.xdc`). AWS's HDK User Guide reports
   **~20%** of VU47P resources reserved by **`xdma_shell`** (`~80%` usable for CL) and **~12%** by
   **`small_shell`** (`~88%` usable for CL). Even though the Shell's PCIe/XDMA logic uses ~0 DSPs
   itself, its carved-out clock regions (`X6..X7` in SLR1/SLR2 + `X6..X7 Y2..Y3` in SLR0) remove
   those ~20% of DSPs, BRAMs, and URAMs from `pblock_CL`.
2. **CL-side shell/memory glue inside `pblock_CL` (`cl_dram_hbm_dma` + boundary shims, exact post-route
   numbers from `lab10_util_hier.rpt`):**

| Resource (VU47P total) | Locked `xdma_shell` (`SH`, floorplan) | Boundary shims (`SL`/`RL`/`*_SHIM`) | `cl_dram_hbm_dma` infra (`DMA`/`HBM`/`DDR`/`OCL`) | Lab 20 `N=64` MXU + 3 reg slices | Net free for CL |
|---|---:|---:|---:|---:|---:|
| **CLB LUTs** (`1,303,680`) | `~20%` (`~261k`) | `0.22%` (`2,922`) | **`5.52%`** (`71,877`)* | `1.15%` (`15,027`) | `~73%` (`~953k`) |
| **CLB FFs** (`2,607,360`) | `~20%` (`~521k`) | `0.40%` (`10,327`) | **`4.43%`** (`115,358`) | `2.37%` (`61,644`) | `~73%` (`~1.90M`) |
| **`BRAM36` tiles** (`2,016`) | `~20%` (`~403`) | `0.00%` (`0`) | **`6.55%`** (`132`)* | `0.00%` (`0`) | `~73%` (`~1,481`) |
| **`URAM288`** (`960`) | `~20%` (`~192`) | `0.00%` (`0`) | **`0.00%`** (`0`) | `5.31%` (`51`) | `~75%` (`~717`) |
| **`DSP48E2`** (`9,024`) | `~20%` (`~1,805`) | `0.00%` (`0`) | **`0.03%`** (`3` in `SH_DDR`) | `46.14%` (`4,164`) | `~34%` (`~3,052`) |

*\*Breakdown of `cl_dram_hbm_dma` infra: `CL_DMA_PCIS_SLV` (`31,330` LUT, `81` BRAM), unused `SH_DDR` (`23,677` LUT, `26.5` BRAM, `3` DSP), unused `CL_PCIM_MSTR` (`9,375` LUT, `20` BRAM), `CL_HBM` 2-port (`6,774` LUT, `4` BRAM). Setting `DDR_PRESENT=0` and stripping `CL_PCIM_MSTR` recovers `~33k` LUTs (`2.5%`), `46.5` BRAMs, and all `3` DSPs.*

---

## 3. Real `f2.6xlarge` Bit-Exact Measurements (`bench_f2.py --sweep`, No Thermal Soak)

Measured on `f2.6xlarge` (`i-08448ac1bf80949e5`, `agfi-0c611ff1328992c4d`, `250 MHz`, `G = 128` for
W4A8; `0/0` mismatches in both `0x7` end-to-end and split `0x1 → 0x2 → 0x4` modes across every
shape; `Vccint` power **`10 W` avg / `12 W` max**; **0** shell/AXI/DMA errors):

| Mode | Shape `(T × K × N_out)` | Packed W | `0x7` HW / Wall ms | `0x7` HW / Wall GOPS | `0x2` HW / Wall ms | **`0x2` HW / Wall GOPS** | `%` Peak (`2,048`) | W HBM2 BW | U50 `N=32` `0x2` Wall | Err |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| W4A8 | `16 × 8,192 × 8,192` | `34.60 MB` | `8.821` / `8.830` | `243.4` / `243.2` | `8.586` / `8.594` | **`250.1` / `249.9`** | `12.2%` | `4.03 GB/s` | `171.1 GOPS` (`1.46×`) | **0/0** |
| W4A8 | `32 × 4,096 × 4,096` | `8.65 MB` | `2.383` / `2.391` | `450.7` / `449.2` | `2.147` / `2.155` | **`500.1` / `498.3`** | `24.4%` | `4.03 GB/s` | `323.0 GOPS` (`1.54×`) | **0/0** |
| W4A8 | `64 × 2,048 × 2,048` | `2.16 MB` | `0.773` / `0.780` | `694.6` / `687.9` | `0.537` / `0.545` | **`999.1` / `986.0`** | `48.8%` | `4.02 GB/s` | `624.9 GOPS` (`1.58×`) | **0/0** |
| W4A8 | `128 × 1,024 × 1,024` | `0.54 MB` | `0.371` / `0.378` | `724.1` / `709.4` | `0.135` / `0.142` | **`1,986.1` / `1,884.9`** | `97.0%` | `4.00 GB/s` | `610.8 GOPS` (`3.09×`) | **0/0** |
| W4A8 | `32 × 8,192 × 8,192` | `34.60 MB` | `9.057` / `9.066` | `474.2` / `473.7` | `8.586` / `8.594` | **`500.2` / `499.8`** | `24.4%` | `4.03 GB/s` | *(>SRAM)* | **0/0** |
| W4A8 | `64 × 4,096 × 4,096` | `8.65 MB` | `2.618` / `2.626` | `820.2` / `817.7` | `2.147` / `2.155` | **`1,000.2` / `996.7`** | `48.8%` | `4.03 GB/s` | *(>SRAM)* | **0/0** |
| W4A8 | `128 × 2,048 × 2,048` | `2.16 MB` | `1.009` / `1.017` | `1,064.5` / `1,056.2` | `0.538` / `0.545` | **`1,997.3` / `1,969.9`** | `97.5%` | `4.02 GB/s` | *(>SRAM)* | **0/0** |
| **W4A8** | **`256 × 1,024 × 1,024`** | `0.54 MB` | `0.734` / `0.742` | `731.1` / `723.6` | **`0.263` / `0.271`** | **`2,040.0` / `1,981.2`** | **`99.6%`** | `2.05 GB/s` | *(>SRAM)* | **0/0** |
| W4A8 | `512 × 512 × 512` | `0.14 MB` | `0.603` / `0.611` | `445.0` / `439.4` | `0.132` / `0.139` | **`2,032.1` / `1,925.1`** | `99.2%` | `1.02 GB/s` | *(>SRAM)* | **0/0** |
| W8A8 | `64 × 1,024 × 1,024` | `1.05 MB` | `0.253` / `0.260` | `531.1` / `515.6` | `0.135` / `0.143` | **`994.7` / `940.9`** | `48.6%` | `7.77 GB/s` | `520.8 GOPS` (`1.81×`) | **0/0** |
| W8A8 | `128 × 1,024 × 1,024` | `1.05 MB` | `0.371` / `0.378` | `724.0` / `709.4` | `0.135` / `0.143` | **`1,985.7` / `1,877.8`** | `97.0%` | `7.76 GB/s` | `602.2 GOPS` (`3.12×`) | **0/0** |
| W8A8 | `128 × 2,048 × 2,048` | `4.19 MB` | `1.009` / `1.017` | `1,064.4` / `1,055.7` | `0.538` / `0.545` | **`1,997.2` / `1,969.6`** | `97.5%` | `7.80 GB/s` | *(>SRAM)* | **0/0** |
| **W8A8** | **`256 × 1,024 × 1,024`** | `1.05 MB` | `0.734` / `0.742` | `731.2` / `723.5` | **`0.263` / `0.271`** | **`2,039.8` / `1,982.7`** | **`99.6%`** | `3.98 GB/s` | *(>SRAM)* | **0/0** |

### Key silicon takeaways

- **Exact textbook match to double-buffered `max(T, 2N + 2) = max(T, 130)` cadence:** for
  `T ≤ 128`, every tile runs in `130` cycles (`T = 16 → 250.1`, `T = 32 → 500.1`, `T = 64 →
  999.1`, `T = 128 → 1,986–1,997 GOPS` — within `1%` of `2,048 × T / 130`). Once `T ≥ 130`
  (`T = 256`), the cooldown disappears completely and hardware sustains **`2,040.0 GOPS` (`99.6%`
  of the `2,048.0 GOPS` theoretical ceiling)** in both W4A8 and W8A8.
- **Single-PC HBM2 never stalls even in `W8A8`:** peak weight read rate at `T = 128` in `W8A8` is
  `7.80 GB/s` (`54%` of 1 HBM2 PC's `14.4 GB/s` peak), so W8A8 matches W4A8 cycle-for-cycle
  (`1,997.2` vs. `1,997.3 GOPS` at `128 × 2,048 × 2,048`, `2,039.8` vs. `2,040.0 GOPS` at
  `256 × 1,024 × 1,024`).
- **Low-overhead OCL BAR0 launch (`~7–8 µs` vs. `~55 µs` XRT on U50):** even on a `135 µs`
  `128 × 1,024 × 1,024` GEMM, host wall-clock throughput stays at **`1,884.9 GOPS` (`92.0%` of
  peak)** — **`3.09×` faster** than U50 `N = 32` @ 358 MHz (`610.8 GOPS`) despite F2's `250 MHz`
  clock being `0.70×` lower.
- **End-to-end (`0x7`) highlights why on-chip activation residency matters:** at `T = 256, 1024 ×
  1024`, pure SRAM compute (`0x2`) finishes in `0.263 ms` (`2.04 TOPS`), whereas staging `X` +
  `int64` `Y` over 1 HBM2 PC (`0x7`) adds `0.471 ms` (`0.734 ms` total, `731 GOPS`). Keeping
  intermediate activations on chip across fused VPU + MXU layers (Lab 21/22) captures the full
  `2.0 TOPS` end-to-end.
- **Teardown verified:** both `fpga-dev` (`r8a.4xlarge`) and `fpga-run` (`f2.6xlarge`, `2m51s`
  total active time) were terminated immediately; `describe-instances` confirmed zero remaining
  `fpga-*` instances.

### F2 (`N = 64 @ 250 MHz`) vs. Alveo U50 (`N = 32 @ 358 MHz`) Speedup Breakdown

Peak hardware compute ratio is $4\times \text{PEs} \times (250 / 358) = \mathbf{2.79\times}$
(`2,048.0` vs. `733.2 GOPS`), while the double-buffered minimum tile cadence `max(T, 2N + 2)`
doubles from `66` cycles (`N = 32`) to `130` cycles (`N = 64`):

| Regime (`0x2` SRAM) | Shapes | Predicted HW ratio | Measured wall speedup | Explanation |
|---|---|---:|---:|---|
| Cooldown-bound (`T ≤ 64`) | `16×8192²`, `32×4096²`, `64×2048²`, `W8 64×1024²` | **`1.42×`** *(2.79 × 66/130)* | **`1.46×` – `1.81×`** | Exact `1.42×` HW ratio + U50's `~55 µs` XRT overhead vs. F2's `~8 µs` OCL poll |
| Saturated (`T = 128`) | `128×1024²` (W4A8 & W8A8) | **`2.75×`** *(2.79 × 128/130)* | **`3.09×` – `3.12×`** | Full `2.75×` HW scaling + ~12% wall advantage from OCL vs. XRT on short (`135 µs`) calls |
| Peak (`T = 256`) | `256×1024²` (W4A8 & W8A8) | **`2.79×`** | **`2.78×` HW** (`3.17×` wall) | Hits `2,040.0 GOPS` HW (`99.6%` of `2,048 GOPS` ceiling) |
