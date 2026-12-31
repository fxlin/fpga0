# 02 · On-chip memory: distributed RAM, Block RAM, and UltraRAM

Read alongside **Lab 4** (first Block RAM) and before **Lab 9** (weight/activation buffers).
Expands on the memory rows in [00-fpga-concepts.md](00-fpga-concepts.md#3-physical-blocks-on-the-chip).

## 1. The five memory tiers

Etched between columns of LUT fabric are hard **DSP** columns and hard **SRAM** columns.
Counts below are for this course's default target, **AMD Alveo U55C** (`xcu55c-fsvh2892-2L-e`,
the same Virtex UltraScale+ **VU47P** silicon as AWS F2):

| Tier | What it is | Unit size | On Alveo U55C / F2 | Read latency |
|---|---|---|---|---|
| **Flip-flops (FFs)** | 1-bit fabric registers | 1 b | 2,607K FFs | Same cycle, unlimited parallel reads |
| **Distributed (LUT) RAM** | LUT6 cells used as tiny SRAMs | 64 b / LUT6 | Up to 36.7 Mb (from 1,304K LUT6s) | Same cycle (**asynchronous**) |
| **Block RAM (BRAM)** | Dedicated dual-port SRAM blocks | 36 Kb (or 2 × 18 Kb) | 2,016 blocks = 70.9 Mb | 1 cycle (**synchronous**) |
| **UltraRAM (URAM)** | Bigger, denser SRAM blocks | 288 Kb | 960 blocks = 270 Mb | 1 cycle (more when cascaded) |
| **Off-chip DRAM** | External **HBM2** (or DDR4) via memory controller | GBs | 16 GB HBM2 (~460 GB/s) | Tens–hundreds of cycles (via **AXI** bus) |

**GPU analogy:** FFs ≈ registers; **BRAM/URAM** ≈ shared memory / L1 (fast, fixed, explicitly
budgeted); DDR/HBM ≈ global memory holding LLM weights ([03-llm-on-fpga-math.md](03-llm-on-fpga-math.md)).

**Why "Block" RAM?** In contrast to **Distributed RAM** (tiny 64-bit LUTs smeared across the logic
fabric), **Block RAM (BRAM)** consists of discrete, hard-wired SRAM blocks etched in dedicated
columns and allocated in whole fixed-size units.

## 2. Distributed RAM (LUTs as memory)

A LUT6 *is* a 64-bit SRAM, so Vivado can gang LUTs into small memories anywhere in the fabric.

- **Pro:** asynchronous (0-cycle) reads (`assign y = mem[addr];`), which BRAM cannot do.
- **Con:** consumes LUTs from your logic budget.
- **Use for:** register files, shallow FIFOs, and tables under a few hundred bits.

## 3. Block RAM (BRAM)

Each UltraScale+ BRAM is a **36 Kb** dual-port SRAM (`RAMB36E2`), splittable into two independent
**18 Kb** halves (`RAMB18E2`).

### How RTL maps to BRAM (inference & granularity)

You do not instantiate `RAMB36E2` / `RAMB18E2` primitives by hand. Write a plain unpacked array
(`logic [15:0] mem [256];`) with clocked reads; Vivado recognizes the pattern and **infers**
(maps) it onto a hard BRAM block automatically — spending zero LUTs on storage.

- **Whole-block allocation:** hard BRAMs are claimed in fixed 18 Kb or 36 Kb units, even if mostly
  empty. Lab 4's `256 × 16 = 4 Kb` table fills under a quarter of an 18 Kb block, yet claims one
  full `RAMB18E2` (Vivado reports `1 RAMB18E2, 1 LUT, 1 FF`; the remaining 14 Kb cannot be shared
  with another module).
- **Tool heuristics differ:** open-source **Yosys** is more conservative on small tables and maps
  the same 4 Kb table to ~50 LUTs (`extras/opensource_synth`).

### Synchronous reads (1-cycle latency)

BRAM reads are clocked — the clock edge triggers internal address decode, wordline drive, and
bitline sense-amplification, so no combinational `addr → data` path exists:

```
             edge N                edge N+1
clk     ────┐________┌────────────┐________
addr    ══ 0x18 ═════╬══ next ═════════════     present address before edge N
data    ══ old ══════╬══ rom[0x18] ════════     output updates after edge N
                                  ↑ downstream logic samples here
```

Two RTL rules follow directly:
1. **Put the read inside `always_ff`** (`y_q <= rom[addr];`) so Vivado can infer BRAM. Writing
   `assign y = rom[addr];` forces distributed RAM.
2. **Budget 1 pipeline stage per read.** Lab 4 delays `in_valid` by one register to produce
   `out_valid` (matching Lab 2's `s1_valid`/`s2_valid`).

### Dual ports, FIFOs, and collisions

A **port** is a complete interface (address, data, enable, clock). Every BRAM has **two
independent ports** that can even run on **separate clock domains**:

- **True Dual Port (TDP):** both ports can read *or* write each cycle.
- **Simple Dual Port (SDP):** Port A writes, Port B reads. Freeing unused pins enables the widest
  bus shapes (below).

A **FIFO** (*First-In, First-Out* queue) is an SDP BRAM with write/read pointers on Ports A/B;
separate clocks on the two ports make an **async FIFO** for clock-domain crossings.

**Same-address collisions:** one port writing while the other reads the same address returns old,
new, or undefined data depending on mode (`READ_FIRST` / `WRITE_FIRST` / `NO_CHANGE`); dual writes
to the same address corrupt data. There is no hardware arbiter — prevent collisions structurally
(e.g., FIFO full/empty guards, or in Lab 9 filling buffers via **AXI-Lite** before the engine
reads).

### Aspect ratios (depth × width)

Total bits are fixed; shape is configurable. One 18 Kb block (`RAMB18E2`) supports:

```
16K × 1    8K × 2    4K × 4    2K × 9    1K × 18    512 × 36 (Simple Dual Port only)
```

Widths of 9/18/36 include one **parity bit** per byte (usable as extra data bits). A 36 Kb block
(`RAMB36E2`) doubles these up to `512 × 72` (SDP). Wider or deeper arrays gang blocks in parallel
or depth (Lab 9's buffers map to 19 `RAMB36E2`s).

### ROMs and synthesis attributes

- **A ROM is a BRAM you never write.** Initialize with `$readmemh` (Lab 4's `silu_lut.sv`) and
  omit writes; contents are baked into the bitstream.
- Override Vivado's choice with synthesis attributes:
  ```systemverilog
  (* rom_style = "block" *)        logic [15:0] silu_rom [256];
  (* ram_style = "distributed" *)  logic [7:0]  small_q  [32];
  ```

## 4. UltraRAM (URAM) vs. Block RAM

**UltraRAM (URAM)** trades flexibility for on-chip capacity:

| Feature | Block RAM (BRAM) | UltraRAM (URAM) |
|---|---|---|
| **Unit size** | **36 Kb** (splittable to 2 × 18 Kb) | **288 Kb** (8× larger, not splittable) |
| **Shape** | Flexible (`1` to `72` bits wide) | Fixed `4K × 72` |
| **Dual-port clocking** | 2 independent clocks (async FIFOs) | Single shared clock |
| **Bitstream init (ROM)** | Yes | No on UltraScale+ (boots to 0; Versal added init) |
| **Cascading** | Limited before fabric routing | Dedicated column cascading with pipeline registers |
| **Best for** | Small/odd-shaped buffers, ROMs, async FIFOs, high ports/Mb | Large uniform buffers (activations, KV tiles) |

**Explicit opt-in required:** Vivado auto-selects between distributed RAM and BRAM, but **never
infers URAM automatically** in RTL — even huge arrays will consume BRAMs unless annotated:

```systemverilog
(* ram_style = "ultra" *) logic [71:0] kv_buf [4096];   // single clock, sync read, no init on US+
```

(In Vitis HLS, use `#pragma HLS bind_storage variable=kv_buf type=ram_2p impl=uram`.)

**Rule of thumb:** put large uniform tensors in **URAM**; reserve **BRAM** for small tables,
FIFOs, and odd shapes.

## 5. Capacity vs. banked bandwidth

On-chip SRAM cannot hold large LLM weights: U55C's 70.9 Mb BRAM + 270 Mb URAM totals **~42.6 MB**
(vs. ~4 GB for an 8B model at int4). Weights stream from off-chip HBM2/DDR
([03-llm-on-fpga-math.md](03-llm-on-fpga-math.md)).

Where on-chip SRAM wins is **bandwidth by instantiation** — every block serves its two ports in
parallel every cycle with no shared bus:

- U55C aggregate BRAM bandwidth: `2,016 blocks × 2 ports × 72 bits × 300 MHz` ≈ **87.1 Tb/s (~10.9 TB/s)**.
- Lab 9's weight buffer (`8,192 beats × 80 bits = 640 Kb`) spans 18 of 19 `RAMB36E2`s, delivering
  one full 80-bit beat every clock cycle.

## 6. Kernel-internal SRAM vs. platform memory banks (Vitis / XRT)

When deploying on a Vitis-managed card (such as Alveo U50 or U55C), an AMD-provided **platform
(shell)** wraps PCIe, **DMA** (*Direct Memory Access*), and the off-chip memory controllers. The
host runtime (**XRT**, *Xilinx Runtime*) cannot directly address BRAM or URAM arrays instantiated
privately inside your kernel RTL — it can only allocate buffers (`pyxrt.bo`) and run PCIe DMA
(`bo.sync()`) against **platform memory banks**, which are fixed, named memory endpoints wired by
the platform's **AXI** interconnect to both PCIe DMA and your kernel's `m_axi_*` ports at link
time (`v++ -l --config`, e.g., [u50_hbm.cfg](../labs/lab09_hbm_gemv/u50/u50_hbm.cfg)).

| Memory | Exposed to XRT host DMA? | Physical backing | Typical size (Alveo U50 / U55C) | Primary use |
|---|---|---|---|---|
| **Kernel-internal BRAM / URAM** | **No** (private to kernel RTL) | On-chip `RAMB36E2` / `URAM288` | Budgeted per kernel (tens of KiB – tens of MiB) | High-bandwidth activation/output scratchpads, FIFOs, accumulators |
| **`HBM[0..31]`** *(platform bank)* | **Yes** (`bo.sync()`) | Off-chip **HBM2** pseudo-channels | 256 MiB/bank (8 GiB U50); 512 MiB/bank (16 GiB U55C) | Bulk weights and large I/O staging buffers ([05-hbm.md](05-hbm.md)) |
| **`PLRAM[0..3]`** *(platform bank)* | **Yes** (`bo.sync()`) | On-chip BRAM/URAM owned by the shell (*Programmable Logic RAM*) | 128 KiB/bank (U50) | Low-latency small host↔kernel staging buffers without hitting HBM |
| **`DDR[0..3]`** *(platform bank, DDR cards)* | **Yes** (`bo.sync()`) | Off-chip DDR4 DIMMs (e.g., Alveo U250/U280) | 16 GiB/bank | Large off-chip datasets |

**Practical consequence for accelerator design:** if a kernel keeps activations or partial sums in
internal BRAM/URAM scratchpads for maximum compute bandwidth, the host moves data in two hops —
PCIe DMA into a platform memory bank (`HBM[k]` or `PLRAM[k]`), followed by a kernel `m_axi` burst
copy into internal SRAM (and the reverse to read results back). Switching a kernel port between
`HBM` and `PLRAM` requires zero RTL changes — only changing the `sp=<kernel>.<port>:<bank>` line
in the Vitis connectivity `.cfg`.

Next: [03-llm-on-fpga-math.md](03-llm-on-fpga-math.md).
