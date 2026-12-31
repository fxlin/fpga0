# 07 · AWS EC2 F2 basics: shell architecture, AFIs, and cloud vs. local FPGAs

Read before [Lab 8](../labs/lab08_aws_f2/README.md). Builds on [04-axi.md](04-axi.md),
[05-hbm.md](05-hbm.md), and [06-fpga-timing.md](06-fpga-timing.md). For step-by-step account, IAM,
quota, and instance setup, see [PLAYBOOK-aws-setup.md](PLAYBOOK-aws-setup.md).

Building for a cloud FPGA differs fundamentally from plugging an Alveo card into a local server.
On AWS EC2 F2, you never touch PCIe pins, never flash a raw `.bit` file, and currently cannot use
Vitis `v++ -l` to auto-generate a platform shell for silicon. 

Instead, you compile **Custom Logic (CL)** against a fixed **AWS Shell** using Vivado and AWS's **HDK** (*Hardware Development Kit*),
then submit a routed checkpoint for AWS to package into an **AFI** (*Amazon FPGA Image*).

## 1. AWS F2 hardware and the two-instance workflow

Each F2 FPGA slot houses an **AMD Virtex UltraScale+ VU47P** (`xcvu47p-fsvh2892-2-e`) — the same
3-**SLR** (*Super Logic Region*) silicon die used on the local AMD Alveo U55C:

| Resource | Per VU47P FPGA (F2 slot) | Notes |
|---|---|---|
| **Programmable fabric** | ~1.30M LUTs, ~2.61M FFs | Split across 3 SLRs (`SLR0`–`SLR2`) on a silicon interposer |
| **DSP slices** | 9,024 `DSP48E2` | 27×18 signed MAC hard blocks |
| **On-chip SRAM** | 2,016 `RAMB36` (~9 MB) + 960 `URAM` (~34.5 MB) | ~43.5 MB total on-chip SRAM |
| **HBM2** | **16 GiB** (2 stacks, 32 pseudo-channels) | 460 GB/s aggregate peak; all 32 AXI3 ports land in `SLR0` ([05-hbm.md](05-hbm.md)) |
| **DDR4** | **64 GiB** (1 × 64 GiB DIMM channel) | High capacity, ~19 GB/s; optional in the CL |
| **Host interconnect** | PCIe Gen4 ×16 | Exposed through the AWS Shell as AXI4 / AXI4-Lite buses |

Instance sizes scale by FPGA count: `f2.6xlarge` (1 FPGA, 24 vCPU, 256 GiB host RAM, ~$1.98/h
on-demand in `us-west-2`), `f2.12xlarge` (2 FPGAs), and `f2.48xlarge` (8 FPGAs).

**Never run Vivado builds on an `f2.*` instance.** F2 development splits across two roles:

```text
  Build host (CPU-only EC2, e.g. r6i.2xlarge / r8a.4xlarge, ~$0.50–$1.08/h)
   └─ FPGA Developer AMI (Vivado 2025.2 + bundled VU47P license)
   └─ HDK simulation + Vivado synth/P&R ──► routed DCP (design chkpt) tarball (.Developer_CL.tar)
                                                  │  aws s3 cp + create-fpga-image
                                                  ▼
                                           AWS AFI Backend (~13–20 min, $0 extra)
                                                  │  signs & encrypts into agfi-...
                                                  ▼
  Runtime host (f2.6xlarge, ~$1.98/h — launch only for silicon runs, terminate immediately)
   └─ fpga-load-local-image -S 0 -I agfi-... ──► live VU47P silicon + Python/C host app
```

The FPGA Developer AMI bundles a **VU47P Vivado license** at no separate license fee (a standalone
commercial Vivado Enterprise license for VU47P costs ~$3.6k–$4.6k).

## 2. Shell, Custom Logic (CL), and the AFI boundary

A multi-tenant cloud cannot let user RTL drive physical PCIe transceivers, reset host links, or
read arbitrary host physical memory. AWS enforces hardware isolation by splitting every VU47P into
two regions separated by a **Dynamic Function eXchange (DFX)** partial-reconfiguration boundary:

```text
 ┌────────────────────────────────── VU47P FPGA ───────────────────────────────────┐
 │                                                                                 │
 │  AWS Shell (fixed, locked, signed by AWS)        Custom Logic / CL (yours)      │
 │  ┌──────────────────────────────────────┐        ┌───────────────────────────┐  │
 │  │ PCIe Gen4 ×16 hard IP + BARs         │        │                           │  │
 │  │ XDMA bulk DMA engine (xdma_shell)    │        │  cl_dram_hbm_dma / your   │  │
 │  │ Clocks (clk_main_a0 @ 250 MHz)       │═ DFX ═►│  accelerator + AXI bridge │  │
 │  │ Resets, power/thermal monitor,       │ ports  │  + HBM2 / DDR4 wrapper    │  │
 │  │ management PF & security firewall    │        │                           │  │
 │  └──────────────────────────────────────┘        └───────────────────────────┘  │
 └─────────────────────────────────────────────────────────────────────────────────┘
```

- **The Shell (AWS-managed):** owns the PCIe endpoint, BAR address decoding, optional XDMA engine,
  primary clocks (`clk_main_a0`, default 250 MHz under recipe `A1`), resets, and management plane.
  You never see Shell source code; Vivado links your CL against a locked Shell checkpoint.
- **The Custom Logic (CL, yours):** your RTL (plus IP such as the HBM2 controller and AXI
  SmartConnect) instantiated inside a fixed top-level port wrapper defined by AWS's `cl_ports.vh`.
  Unused Shell ports are explicitly tied off.
- **DCP → AFI / AGFI:** your Vivado build stops at a routed **DCP** (*Design Checkpoint*) tarball
  (`.Developer_CL.tar`). Calling `aws ec2 create-fpga-image` uploads that DCP to S3; AWS's backend
  stitches it into the real Shell, runs design-rule and security checks (rejecting negative timing
  slack or illegal primitives), encrypts the final partial bitstream, and returns two IDs:
  - **`afi-...`** (*FPGA Image ID*): regional control-plane ID for status queries (`describe-fpga-images`).
  - **`agfi-...`** (*Global FPGA Image ID*): the ID passed to `fpga-load-local-image -S 0 -I agfi-...`
    to program slot 0 on a live `f2.6xlarge` in seconds without dropping the PCIe link.

### Shell modes: `small_shell` vs. `xdma_shell`

AWS F2 ships two primary Shell configurations selected via `--mode` in `aws_build_dcp_from_cl.py`:

| Shell mode | PCIe data path | Typical DCP build (`r8a.4xlarge`) | AFI creation | AFI load time | Use case |
|---|---|---:|---:|---:|---|
| **`small_shell`** | Control registers + raw PCIe AXI4 without Shell XDMA | ~10 min | ~13 min | ~6 s | Minimal Shell footprint, custom DMA engines, or register-only bring-up |
| **`xdma_shell`** | Control registers + hardened **XDMA** bulk DMA (`/dev/xdma0_*`) | ~33 min *(with HBM2 + DDR4)* | ~19 min | ~28 s | Standard accelerator deployment: host DMAs tensors directly into card HBM2/DDR4 |

## 3. Shell interfaces (`cl_ports.vh`) and control vs. data plane

Each F2 slot exposes two PCIe physical functions — **AppPF** (*Application Physical Function*,
for your accelerator) and **MgmtPF** (*Management Physical Function*, for shell/debug tools) —
each mapped through PCIe **BARs** (*Base Address Registers*, physical address windows visible to
the host CPU). Inside the FPGA, the Shell translates those PCIe paths into standardized AXI buses
in `cl_ports.vh`. Four buses matter for accelerators:

| Shell bus | Name origin & meaning | Protocol & width | PCIe mapping | Direction | Role |
|---|---|---|---|---|---|
| **OCL** | *OpenCL* (legacy AWS F1 name for the kernel control bus) | AXI4-Lite, 32-bit | **BAR0** (AppPF) | Host → CL | **Control plane:** CSR `poke`/`peek` via `libfpga_mgmt` (kernel base addresses, shapes, `ap_start`, status) |
| **PCIS** | *PCIe Slave* (CL is the AXI slave) | AXI4, 512-bit | **BAR4 / XDMA** (AppPF) | Host → CL | **Data plane (host-initiated):** bulk DMA bursts from host RAM into CL memory (HBM2 / DDR4) via `/dev/xdma0_{h2c,c2h}_0` |
| **PCIM** | *PCIe Master* (CL is the AXI master) | AXI4, 512-bit | Host RAM (AppPF) | CL → Host | **Data plane (CL-initiated):** allows your CL to master DMA bursts directly to/from host RAM |
| **SDA** | *SDAccel Debug / Shell Debug Access* | AXI4-Lite, 32-bit | **BAR1** (MgmtPF) | Host → CL | Management/debug register space (Virtual JTAG, clockgen, shell diagnostics) |

### Why control plane and data plane must stay separate

Every **OCL (BAR0)** access is a single 32-bit **MMIO** (*Memory-Mapped I/O*) register transfer
with no bursting:

- Measured on real `f2.6xlarge` silicon (`N = 100,000`):
  - `poke` (posted 32-bit write): **`0.997 µs`** (~4 MB/s)
  - `peek` (non-posted 32-bit read round trip): **`2.025 µs`** (~2 MB/s)
- Moving a 128 KiB weight buffer over BAR0 takes ~20 ms of CPU pokes; moving the same 128 KiB via
  **XDMA** over `PCIS` into HBM2 takes **`0.08–0.18 ms`** (>100× faster) and scales into GB/s for
  multi-megabyte transfers.

Rule of thumb for every F2 accelerator: **OCL BAR0 carries only control registers** (a few writes
to configure and start a kernel, plus polling `ap_done`); **XDMA (`PCIS`) moves all tensors**
between host RAM and card **HBM2**, while the accelerator engine streams directly from **HBM2**
over wide on-chip AXI4 bursts:

```text
  Host CPU (x86)                                  AWS F2 (VU47P, xdma_shell)
  ┌──────────────────────────┐                    ┌──────────────────────────────────────────┐
  │ Control: libfpga_mgmt    │── BAR0 (OCL 32b) ─►│ s_axi_control (base, shape, start, done) │
  │ Data: /dev/xdma0_h2c/c2h │── PCIS (512b DMA)─►│ cl_axi_sc_2x2 (512b SmartConnect)        │
  └──────────────────────────┘                    │       │                      ▲           │
                                                  │       ▼                      │ 512b AXI4 │
                                                  │  16 GiB HBM2          Accelerator Kernel │
                                                  │ (0x10_0000_0000)      (streams weights)  │
                                                  └──────────────────────────────────────────┘
```

## 4. AWS F2 HDK vs. a local Alveo card (Vitis / XRT)

On a local **AMD Alveo U50 / U55C**, you typically build with **Vitis** (`v++ -l`) and run with
**XRT** (*Xilinx Runtime*). On **AWS F2**, Vitis currently supports hardware emulation only — real
silicon uses the raw **Vivado HDK** flow. Understanding the exact boundary between the two clarifies
what Vitis normally hides from you:

| Dimension | Local Alveo card (Vitis + XRT) | AWS EC2 F2 (Vivado HDK + `xdma_shell`) |
|---|---|---|
| **Kernel source** | C++ HLS (`v++ -c` → `.xo`) or RTL (`package_xo` → `.xo`) | Same RTL (either HLS-generated Verilog or hand-written SV), instantiated directly in the CL |
| **Shell, HBM & SmartConnect** | Auto-generated by `v++ -l` from a 4-line `--connectivity.sp` config (`0 LOC` of glue RTL) | Explicit RTL integration into an AWS reference CL (e.g., `cl_dram_hbm_dma`), including AXI width/burst adapters and OCL address decoding |
| **Final build artifact** | `.xclbin` (bitstream + metadata in one Vivado/Vitis run) | Routed `.Developer_CL.tar` DCP → separate AWS backend step (`create-fpga-image`, ~13–20 min) → `agfi-...` |
| **Host runtime & permissions** | `pyxrt` / XRT C++ API; unprivileged user; auto-reads register map from `.xclbin`; pinned DMA buffers (`bo.sync`) | `libfpga_mgmt` (BAR0 `peek`/`poke`) + `xdma.ko` (`/dev/xdma0_*` `pwrite`/`pread`); requires `sudo` and explicit register offsets + HBM addresses |
| **Measured glue code (Lab 7→8)** | `295 LOC` total (`0` SV files) | `1,514 LOC` (one-time reusable F2 wrapper, CL patcher, BFM testbench, host runner) |
| **Measured build turnaround** | ~46 min (Alveo U50 `v++ -l`, 2 SLRs) | ~33.5 min DCP + ~19.5 min AFI = ~53 min (`xdma_shell`, 3 SLRs) |
| **Measured runtime (603 GEMVs)** | `1.689 ms/tok` @ 200 MHz (`0.618 ms` kernel + `0.333 ms` pinned DMA + `~0.74 ms` Python) | `2.156 ms/tok` @ 250 MHz (`0.480 ms` kernel + `0.758 ms` unpinned DMA + `~0.92 ms` Python) |
| **Licensing & hardware cost** | Own card (~$4k+ U50/U55C) + Vivado license | $0 upfront; bundled VU47P license on AMI (~$0.50–$1.08/h build, ~$1.98/h F2 run) |

**Why F2's faster FPGA still has slower wall time above:** both runs execute the identical 33
Verilog files (9 GEMVs/token = 18 tiny 64–512 B DMA transfers/token). F2's 250 MHz clock makes
kernel wait **1.29× faster** than the 200 MHz U50 (`0.480` vs. `0.618 ms/tok`). However, XRT's
`bo.sync()` operates on **page-locked (pinned)** host buffers allocated once at startup
(`0.333 ms/tok`), whereas Lab 8's minimal `os.pwrite`/`os.pread` calls on `/dev/xdma0_*` pass
regular **unpinned** Python buffers — forcing Linux's `xdma.ko` driver to pin user pages
(`get_user_pages`), build a scatter-gather descriptor list, transfer, and unpin on every call
(`0.758 ms/tok`, `+0.425 ms/tok` of driver overhead). In production F2 runtimes, pre-pinned DMA
buffers or on-chip layer fusion eliminate that software gap.

**Key takeaway:** Vitis automates the platform glue; AWS F2 HDK makes you own it once. Once your
F2 wrapper and CL patcher exist (Lab 8), swapping in a new kernel with the same AXI4 / AXI4-Lite
interface reuses the entire shell integration.

## 5. Practical F2 engineering constraints and gotchas

Six concrete F2 behaviors catch first-time cloud FPGA builders:

1. **SmartConnect narrow-burst restriction (`SUPPORTS_NARROW_BURST=0`).** AWS's reference
   `cl_axi_sc_2x2` SmartConnect disables narrow AXI bursts on its 512-bit ports to save LUTs.
   Connecting a 128-bit or 256-bit AXI4 master directly without converting to full-width 64-byte
   aligned beats (`AxSIZE = 6`, `AxADDR[5:0] == 0`) causes silent data corruption. Lab 8 solves
   this with an explicit 128b → 512b full-width bridge.
2. **HBM2 lives in the CL at `0x10_0000_0000` (16 GiB).** In `cl_dram_hbm_dma`, `PCIS` (XDMA) and
   your accelerator master share `cl_axi_sc_2x2`, which maps the 16 GiB HBM2 range to
   `0x10_0000_0000..0x13_FFFF_FFFF` (while DDR4 sits at `0x00_0000_0000`). Both host `os.pwrite`
   offsets and kernel `m_axi` addresses use this same byte address space.
3. **HBM2 initialization & clock resets after AFI load.** Loading an AFI resets clocks and starts
   HBM2 PHY calibration. Host code must deassert clockgen resets (`aws_clkgen_deassert_resets`) and
   poll the CL's HBM status register (`0x0300` on OCL BAR0) until HBM reports ready before issuing
   any DMA or kernel start.
4. **Unused IP bloat in reference CLs.** `cl_dram_hbm_dma` instantiates both 16 GiB HBM2 and a
   64 GiB DDR4 controller (plus a MicroBlaze calibration core) and Virtual JTAG debug cores.
   Defining `DISABLE_VJTAG_DEBUG` trims build time immediately; stripping unused DDR4 saves further
   LUTs and routing congestion in production HBM-only CLs.
5. **Vivado build scaling.** Vivado caps place-and-route parallelism at **8 threads**, so 8–16 vCPU
   build instances (`r6i.2xlarge` or `r8a.4xlarge` with ≥ 64 GiB RAM) sit near the cost/speed knee.
   Always verify **0 `.VIOLATED.dcp`** files and positive `WNS`/`WHS` on both `clk_main_a0`
   (250 MHz) and `cl_hbm_mmcm` (450 MHz) before submitting an AFI.
6. **XDMA kernel driver & PCI ID.** After loading an `xdma_shell` AFI (`0x1d0f:0xf001`), install
   the AWS `xdma.ko` driver (`install_xdma_driver.sh -d 0xf001`) so `/dev/xdma0_h2c_0` and
   `/dev/xdma0_c2h_0` appear.

## 6. The F2 verification ladder (don't debug on `$2/h` silicon)

Because DCP builds take ~33 min and AFI creation adds ~19 min, always climb four rungs in order:

| Rung | Where it runs | Time | Cost | What it catches |
|---|---|---:|---:|---|
| **1. Local RTL sim (Verilator)** | Laptop / local Linux | ~1 s | $0 | Compute math, 128→512b bridge bugs, `AxSIZE == 6` & 64B alignment assertions across all 603 calls |
| **2. AWS HDK Shell-BFM (`xsim`)** | Local x86 Linux w/ Vivado *or* EC2 build host | 14–16 min *(2-stack HBM2)* | $0 local | Real `cl_dram_hbm_dma` wiring, OCL BAR0 split, `cl_axi_sc_2x2` protocol rules, XDMA H2C/C2H flow |
| **3. Full-shell DCP + STA** | EC2 build host (`r6i`/`r8a`) | ~33 min | ~$0.60 | Synthesis/encryption file lists, LUT/BRAM/DSP fit, timing closure at 250 MHz + 450 MHz |
| **4. AFI + `f2.6xlarge` run** | `f2.6xlarge` | ~5 min | ~$0.20 | AFI loading, `xdma.ko` driver, HBM2 calibration, real end-to-end PCIe/DMA wall time |

Note on Rung 2: AMD's `xsim` simulator requires **no VU47P license**, so you can clone `aws-fpga`
(`-b f2`) and run the full unmodified AWS Shell-BFM testbenches locally on any x86 Linux box with
free Vivado 2025.2 installed, reserving AWS EC2 strictly for Rungs 3 and 4 (see
[FINDING-f2-vs-u50-comparison.md](FINDING-f2-vs-u50-comparison.md#5-local-cpu-offload-akita-fpga-va--simulation-vs-real-silicon)).
