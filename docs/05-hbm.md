# 05 · Accessing HBM from an FPGA (Alveo U55C / AWS F2 and Alveo V80)

Read alongside **Lab 7** (production AXI4 HBM kernel on Alveo U50) and **Lab 8** (AWS F2 HBM2 +
XDMA). Builds on [02-fpga-memory.md](02-fpga-memory.md) and [04-axi.md](04-axi.md).

**HBM** (*High Bandwidth Memory*) stacks multiple DRAM dies vertically next to the FPGA die on a
shared silicon **interposer** (a passive silicon bridge carrying thousands of short, low-power
micro-wires). Instead of a handful of long, high-speed DDR4 traces across a PCB (~20–77 GB/s),
HBM exposes **32 independent, parallel memory channels** right at the edge of the FPGA — delivering
**460–820 GB/s** of aggregate bandwidth for LLM weights and KV caches.

## 1. Physical mental model: stacks, channels, and pseudo-channels

HBM is not one giant 460 GB/s or 820 GB/s memory pipe. Physically, each HBM stack contains 8
independent 128-bit DRAM channels serviced by **8 hardened memory controllers (MCs)** etched along
the bottom edge of the **FPGA die**. Each MC runs in **pseudo-channel mode**, splitting its
128-bit channel into two 64-bit **pseudo-channels (PCs)** that share a command/address bus (16 PCs
per stack). Both reference cards mount **two HBM stacks**, exposing **16 hardened MCs / 32 PCs**:

```text
  FPGA package (shared silicon interposer — 2.5D integration)
 ┌───────────────────────────────────────────────────────────────────────────────┐
 │                                                                               │
 │   ┌───────────────────────────────────────────────────────────────────────┐   │
 │   │                            FPGA Die                                   │   │
 │   │   Programmable logic: compute engines, BRAM/URAM, AXI masters         │   │
 │   │   ┌─────────────────────────────┐   ┌─────────────────────────────┐   │   │
 │   │   │ 8 hardened MCs (16 PCs)+PHY │   │ 8 hardened MCs (16 PCs)+PHY │   │   │
 │   │   └──────────────┬──────────────┘   └──────────────┬──────────────┘   │   │
 │   └──────────────────┼─────────────────────────────────┼──────────────────┘   │
 │                      │ 1,024-bit DRAM wires            │ 1,024-bit DRAM wires │
 │        ══════════════▼═══════════════   ═══════════════▼══════════════        │
 │        ┌───────────────────────────┐     ┌───────────────────────────┐        │
 │        │       HBM Stack 0         │     │       HBM Stack 1         │        │
 │        │  PC0   PC1  ...  PC15     │     │  PC16  PC17 ...  PC31     │        │
 │        │ (DRAM dies + base die)    │     │ (DRAM dies + base die)    │        │
 │        └───────────────────────────┘     └───────────────────────────┘        │
 │  ══════════════════════════════ Silicon Interposer ═════════════════════════  │
 └───────────────────────────────────────────────────────────────────────────────┘
```

| Spec | Alveo U55C / AWS F2 (`VU47P`) | Alveo V80 (Versal `XCV80`) |
|---|---|---|
| **HBM generation & stacks** | HBM2, 2 stacks × 8 GB | HBM2e, 2 stacks × 16 GB |
| **Total capacity** | 16 GB | 32 GB |
| **Pseudo-channels (PCs)** | **32 PCs** (512 MB each) fxl: each PC owns a fixed bank | **32 PCs** (1 GB each) |
| **Per-PC DRAM pin rate** | 64-bit × 1.8 Gbps/pin = **14.4 GB/s** | 64-bit × 3.2 Gbps/pin = **25.6 GB/s** |
| **Aggregate peak bandwidth** | `32 × 14.4` = **460.8 GB/s** (~460 GB/s) | `32 × 25.6` = **819.2 GB/s** (~820 GB/s) |
| **Native controller AXI ports** | 32 × 256-bit AXI3 @ 450 MHz (`14.4 GB/s` each) | 64 × 256-bit AXI4 @ 400 MHz (2 ports/PC, `12.8 GB/s` each) |
| **Fabric-to-HBM interconnect** | Hardened segmented AXI switch matrix in **SLR0** (*Super Logic Region 0*, bottom die) | Chip-wide hardened **Programmable NoC** (*Network-on-Chip*) |

**Core implication:** a single AXI master reading a single PC can never exceed **14.4 GB/s** on
U55C/F2 or **25.6 GB/s** on V80 — just **3.1%** of card peak. Reaching hundreds of GB/s requires
sharding tensors across many (ideally all 32) PCs and driving them with parallel AXI masters.

## 2. How user logic reaches HBM: U55C/F2 vs. Alveo V80

Large FPGAs split programmable fabric across multiple silicon dies called **SLRs** (*Super Logic
Regions*), stitched vertically on the interposer by limited **SLL** (*Super Long Line*) crossing
wires. The biggest architectural difference between U55C/F2 (UltraScale+) and V80 (Versal) is how
AXI traffic travels from your compute logic in any SLR down to the HBM stacks at the bottom edge.

```text
  Alveo U55C / AWS F2 (UltraScale+ VU47P)              Alveo V80 (Versal XCV80)
 ┌────────────────────────────────────────┐     ┌────────────────────────────────────────┐
 │  SLR2   [ compute ]                    │     │  Upper  [ compute ] ──► [NMU]          │
 │             │ (soft fabric + SLLs)     │     │  SLRs                      ║           │
 │ ────────────▼───────────────────────── │     │ ───────────────────────────║────────── │
 │  SLR1   [ compute ]                    │     │  Mid    [ compute ] ──► [NMU]  Hard    │
 │             │ (soft fabric + SLLs)     │     │  SLRs                      ║   NoC     │
 │ ────────────▼───────────────────────── │     │ ───────────────────────────║  (metal   │
 │  SLR0   [ compute ]  ◄── congestion!   │     │  SLR0   [ compute ] ──► [NMU]  mesh)   │
 │             │ (all 32 AXI ports land   │     │                            ║           │
 │             ▼  in SLR0 soft fabric)    │     │                            ▼           │
 │  ┌──────────────────────────────────┐  │     │  ┌──────────────────────────────────┐  │
 │  │ Hardened Segmented Switch Matrix │  │     │  │     64 × HBM_NSU (NoC Slaves)    │  │
 │  │ [4×4]══[4×4]══...══[4×4]══[4×4]  │  │     │  │   Hardened HBM2e Controllers     │  │
 │  └────┬──────┬──────────┬──────┬────┘  │     │  └────┬──────┬──────────┬──────┬────┘  │
 │      PC0    PC1   ...  PC30   PC31     │     │      PC0    PC1   ...  PC30   PC31     │
 └────────────────────────────────────────┘     └────────────────────────────────────────┘
```

### Alveo U55C / AWS F2 (segmented switch matrix in SLR0)
- **All 32 HBM AXI3 ports physically emerge along the bottom of SLR0.** Any engine placed in SLR1
  or SLR2 must route wide 256/512-bit AXI buses through soft fabric and scarce SLL wires down into
  SLR0. Connecting 16–32 wide masters quickly causes severe routing congestion in SLR0 and pulls
  achieved clock frequency down toward 200–250 MHz unless you floorplan carefully (`pblocks` +
  AXI register slices across SLR boundaries).
- **Segmented switch matrix (8 groups of `4×4` switches):** a master plugged into port `i` reaches
  its local group of 4 PCs directly, and can reach any other PC across lateral switch links — even
  across stacks. However, lateral hops add latency and contend with neighbors. For full bandwidth,
  keep each master talking exclusively to its own local PC (1-to-1 affinity).

### Alveo V80 (hardened Programmable NoC)
- **The NoC replaces soft AXI routing.** Instead of burning LUTs and fabric wires to haul wide
  AXI buses down to SLR0, user logic connects locally to hardened **NMUs** (*NoC Master Units*)
  distributed across the entire chip. The NoC packetizes AXI transactions and routes them over
  dedicated high-speed metal channels (~1 GHz internal clock) directly to the 64 **HBM_NSUs** (*NoC
  Slave Units*) fronting the two HBM2e stacks.
- **Practical impact:** placing GEMV engines in upper SLRs no longer chokes SLR0 routing, timing
  closure stays much cleaner at high utilization, and cross-PC routing is handled in hard silicon
  rather than soft fabric. (You still want 1-to-1 PC sharding to avoid saturating individual NoC
  links or HBM controllers.)

## 3. Bus width, clock domains, and saturating a channel

The HBM controller fixes the **memory-side** AXI width and clock, while your RTL/HLS defines the
**accelerator-side** AXI4 width and clock. An AXI SmartConnect (or Versal NoC NMU) bridges any
difference in width and performs **CDC** (*Clock-Domain Crossing*):

```text
  Your RTL / HLS engine                  Bridge (SmartConnect / NoC)          Hard HBM Controller
 ┌──────────────────────────┐           ┌───────────────────────────┐        ┌───────────────────┐
 │ 128b / 256b / 512b AXI4  ├──────────►│ Width conv + CDC + AXI4→3 ├───────►│ U55C: 256b @ 450  │
 │ @ 200–300 MHz (fabric)   │           │                           │        │ V80: 2×256b @ 400 │
 └──────────────────────────┘           └───────────────────────────┘        └───────────────────┘
```

Effective bandwidth on one channel is bounded by the slower side:
`BW_achieved ≤ min(master_width × f_clk, PC_peak_BW)`.

| Accelerator `m_axi` width (at 250 MHz) | Master peak | Share of 1 U55C PC (`14.4 GB/s`) | Share of 1 V80 PC (`25.6 GB/s`, 2 ports) |
|---|---:|---:|---:|
| **128-bit** (16 B, Lab 8) | 4.0 GB/s | 28% | 16% |
| **256-bit** (32 B) | 8.0 GB/s | 56% | 31% |
| **512-bit** (64 B, production) | 16.0 GB/s | **100%** (saturates at ≥ 225 MHz) | 63% (saturates 1 of the PC's 2 ports @ 12.8 GB/s) |

- **Why production HBM kernels use 512-bit AXI4:** FPGA fabric comfortably closes timing around
  225–300 MHz, whereas HBM controllers run at 400–450 MHz. Widening the fabric bus to 512 bits
  (64 B) compensates for the ~2× lower fabric clock and saturates a U55C PC (`14.4 GB/s`) or one
  V80 HBM AXI port (`12.8 GB/s`). To saturate a full V80 PC (`25.6 GB/s`), feed both of its
  256-bit HBM AXI ports from two 512-bit masters (or a 512-bit NMU clocked at ≥ 400 MHz).
- **Watch narrow-burst restrictions:** some platform interconnects disable AXI narrow bursts
  (`SUPPORTS_NARROW_BURST=0`) to save LUTs. On AWS F2, `cl_axi_sc_2x2` requires strictly full-width
  64-byte-aligned transactions (`ARSIZE=6`, `AWSIZE=6`, `AxADDR[5:0]==0`) — which is why
  [`labs/lab08_aws_f2/rtl/llm_hls_f2_wrapper.sv`](../labs/lab08_aws_f2/rtl/llm_hls_f2_wrapper.sv)
  inserts an explicit 128→512-bit packing/unpacking bridge in front of Lab 7's 128-bit kernel.

## 4. Four rules to approach peak HBM bandwidth

Datasheet peak (460 GB/s on U55C, 820 GB/s on V80) is easy to miss by 5–10×. Achieving >70% of
peak requires satisfying four hardware constraints simultaneously:

### Rule 1 · Shard tensors across all 32 PCs
Partition weight matrices by rows (or output-channel blocks) across all 32 PCs so 32 parallel AXI4
masters stream simultaneously without contending on any single controller:

```text
  Weight matrix W (e.g., 4.5 GB int4 for an 8B LLM → ~141 MB per PC)
  ┌───────────────────┐     ┌─────────────┐     ┌──────────────────────────┐
  │ rows   0 .. N/32  │ ──► │ HBM PC0     │ ──► │ AXI4 master 0  ──► GEMV 0│
  │ rows N/32..2N/32  │ ──► │ HBM PC1     │ ──► │ AXI4 master 1  ──► GEMV 1│
  │        ...        │     │     ...     │     │           ...            │
  │ rows 31N/32 .. N  │ ──► │ HBM PC31    │ ──► │ AXI4 master 31 ──► GEMV31│
  └───────────────────┘     └─────────────┘     └──────────────────────────┘
```

All 141 MB/PC fits comfortably inside U55C's 512 MB/PC and V80's 1 GB/PC, leaving headroom for
KV caches. Each master reads only its assigned PC (zero cross-switch traffic).

### Rule 2 · Issue long sequential bursts (DRAM row-buffer hits)
Inside each PC, HBM is still **DRAM** organized into banks with **row buffers** (open pages of
1–2 KB). Contiguous `INCR` bursts hit the already-open row at full speed; random or strided
accesses force a row **precharge + activate** (tens of cycles of stall) and collapse achieved
bandwidth by 3–10×.
- Lay out quantized weights in the exact sequential order the engine consumes them (`compile_model.py`
  in Lab 5 demonstrates this layout step).
- Target **1–4 KB bursts** (16–64 beats on a 512-bit bus), split cleanly on 4 KB boundaries
  ([04-axi.md](04-axi.md#3-bursts-addressing-and-the-4-kb-rule)).

### Rule 3 · Keep enough bytes in flight to hide latency (Little's Law)
A read traveling from your engine through SmartConnect/NoC, into the HBM controller, to DRAM, and
back takes roughly **100–250 ns** (25–65 cycles at 250 MHz). By Little's Law, the bytes in flight
per channel must cover the bandwidth–delay product:

$$\text{bytes in flight} \;\ge\; \text{BW} \times \text{latency}$$

- **U55C PC** (`14.4 GB/s × 150 ns`): **≥ 2,160 B** in flight (~34 beats at 512-bit, or ~135 beats
  at 128-bit).
- **V80 PC** (`25.6 GB/s × 150 ns`): **≥ 3,840 B** in flight (~60 beats at 512-bit).

Configure multiple **outstanding bursts** (e.g., `num_read_outstanding=16` in Lab 8) and size the
receiving data FIFO (`w_stream` in Lab 8) large enough to absorb burst jitter without stalling
downstream compute.

### Rule 4 · Avoid read/write thrashing and partial-word ECC penalties
- **Read/write turnaround:** at the DRAM pins, each PC is half-duplex; alternating short reads and
  writes on the same PC stalls the bus on every direction switch. Keep read-only weights on
  separate PCs from read/write activation or KV-cache buffers, or batch reads and writes into
  coarse phases.
- **Full-width writes avoid ECC Read-Modify-Write (RMW):** HBM2e on V80 (and ECC-enabled HBM2)
  computes inline **ECC** (*Error-Correcting Code*) over 256-bit (32 B) granules. A partial write
  (some `WSTRB` bits low) forces the controller to read the existing 32 B word, merge the new bytes,
  recompute ECC, and write it back — roughly halving write bandwidth. Always pack and align writes
  to full bus width.
- **DRAM refresh:** periodic cell refresh consumes an unavoidable ~3–5% of raw peak bandwidth.

## 5. Host-to-HBM data movement and course map

User logic never reads weights directly from host RAM across PCIe during decode; the host stages
weights into HBM once, then launches the accelerator over AXI4-Lite:

```text
  Host CPU (Python / C++)
    1. Allocate HBM buffers per PC (XRT xrt::bo on Alveo; fixed HBM physical addr on F2)
    2. Bulk-copy weights once: Host RAM ──(PCIe DMA: XDMA / QDMA)──► HBM PC0..PC31
    3. Per GEMV / step:
         write pointers + scalars + ap_start ──(PCIe BAR0 / AXI4-Lite)──► Accelerator
         Accelerator ◄══(AXI4 bursts, 100s GB/s)══► HBM PC0..PC31
```

### Vitis bank mapping on Alveo U50: `HBM[i]` and `PLRAM[i]`

On Alveo U50 (`8 GiB` HBM2 across `32` PCs = **`256 MiB` / PC**, `14.4 GB/s` each), Vitis names the
32 pseudo-channels **`HBM[0]`–`HBM[31]`** and also exposes **PLRAM** (*Programmable Logic RAM*,
on-chip BRAM banks wired into the dynamic region — `4 × 128 KiB` on
`xilinx_u50_gen3x16_xdma_5_202210_1`, named **`PLRAM[0]`–`PLRAM[3]`**).

At link time (`v++ -l --config`), `[connectivity]` `sp=` directives bind each kernel AXI master
port to a specific memory bank (see [Lab 9's `u50_hbm.cfg`](../labs/lab09_hbm_gemv/u50/u50_hbm.cfg)):

```ini
[connectivity]
nk=gemv_hbm_kernel:1
sp=gemv_hbm_kernel_1.m_axi_w0:HBM[0]   # read-only weight shard -> PC0 (256 MiB)
sp=gemv_hbm_kernel_1.m_axi_w1:HBM[1]   # read-only weight shard -> PC1 (256 MiB)
sp=gemv_hbm_kernel_1.m_axi_io:HBM[4]   # host act/output staging -> PC4 (or PLRAM[0] if <= 128 KiB)
```

On the host, **XRT** (*Xilinx Runtime*) allocates each **BO** (*Buffer Object*) in the exact bank
wired to that kernel argument via `krnl.group_id(arg_idx)`
(`pyxrt.bo(dev, nbytes, pyxrt.bo.normal, krnl.group_id(i))`), then transfers host buffers over PCIe
DMA with `bo.sync(...)`.

- **`PLRAM[i]` vs. `HBM[i]` vs. kernel-internal URAM:** `PLRAM` provides low-latency, off-HBM host
  staging for small buffers (`≤ 128 KiB` per bank; enlarging PLRAM via pre-link Tcl is tightly
  bounded by the shell's fixed address apertures). For larger activations or outputs, stage host
  transfers through a separate HBM PC (`HBM[4]`, `256 MiB`) and keep active compute scratchpads
  inside the kernel's own **BRAM/URAM** (`640 × 36 KiB` = `22.5 MiB` raw URAM on U50, with no shell
  aperture limits).

### Course map

How this architecture maps onto the labs and deployment targets in this repository:

| Location | HBM role | What it demonstrates |
|---|---|---|
| [Lab 7](../labs/lab07_axi_kernel/README.md) (`gemv_w4a8_kernel`, HLS & RTL) | Single 128-bit `m_axi` port (`gmem0`) | 16–64-beat `INCR` bursts, outstanding reads, FIFOs hiding DRAM latency |
| [Lab 7 `u50/`](../labs/lab07_axi_kernel/u50/README.md) | Real Alveo U50 HBM2 (1 PC via Vitis) | `v++ -l` auto-wires SmartConnect + width conv + CDC + XRT (`1.689 ms/tok`) |
| [Lab 8](../labs/lab08_aws_f2/README.md) (`cl_llm_hbm`) | Real AWS F2 16 GiB HBM2 + XDMA | Explicit 128→512b full-width bridge into `cl_axi_sc_2x2` SmartConnect (`2.156 ms/tok`) |
| [Lab 9](../labs/lab09_hbm_gemv/README.md) (`gemv_hbm_kernel`) | 4-PC 512-bit dense W4A8 (`HBM[0..4]` / `PC11..15`) | 1-to-1 PC sharding hitting `52.16 GB/s` (U50 @ 225 MHz) and `56.00 GB/s` (F2 @ 250 MHz) |
| **Full-chip scaling target** ([03-llm-on-fpga-math.md](03-llm-on-fpga-math.md)) | All 32 PCs, 512-bit AXI4 masters | 32× parallel GEMV engines saturating U55C (~460 GB/s) or V80 (~820 GB/s) |

Next: [99-next-steps.md](99-next-steps.md).
