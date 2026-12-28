# 04 · AXI: the on-chip bus

**AXI** (*Advanced eXtensible Interface*, ARM's AMBA standard) is the universal on-chip bus spoken
by Vivado IP, DDR/HBM (*High Bandwidth Memory*) controllers, **DMA** (*Direct Memory Access*)
engines, platform shells (e.g., AWS F2), and **HLS** (*High-Level Synthesis*) kernels. Every
connection has two roles — a **master** (manager) initiates requests and a **slave** (subordinate)
responds — routed across an on-chip crossbar (**AXI interconnect**, or hardened **NoC**,
*Network-on-Chip*, on Versal).

## 1. Primitives: handshake, beat, and channel

All AXI interfaces are built from three concepts:

- **`VALID`/`READY` handshake:** every data wire bundle carries a sender-driven `VALID` and a
  receiver-driven `READY`. One transfer occurs on each rising clock edge where `VALID && READY` is
  high (same rule as Lab 2). If either side drops its signal, the link stalls cleanly with zero
  dropped data.
- **Beat:** a single transfer on one handshake clock edge — carrying one bus-width word (e.g., 4 B
  on a 32-bit register bus, 16 B on a 128-bit engine bus, or 64 B on a 512-bit HBM bus).
- **Channel:** one independent, unidirectional signal bundle with its own `VALID`/`READY` pair.

**Deadlock rule (critical in RTL):** a sender's `VALID` must never depend combinationally on the
receiver's `READY`. A receiver may wait for `VALID` before asserting `READY`, not the reverse —
otherwise two sides waiting on each other deadlock or form a combinational loop.

## 2. The three AXI variants

AXI splits into **memory-mapped** variants — an address-space abstraction where every byte of
memory *and* every control register has a byte address (the slave decodes the address into DRAM,
flip-flops, counters, or command triggers) — and an addressless **streaming** variant (a FIFO-like
pipe). Memory-mapped AXI further splits by whether it supports **bursts** (one address request that
transfers multiple consecutive beats back-to-back without resending the address):

| Variant | Addressing | Channels | Beats per request | Typical uses |
|---|---|---|---|---|
| **AXI4-Stream** | None (point-to-point) | 1 (`TDATA`, `TVALID`, `TREADY`, opt. `TLAST` end-of-frame) | Unbounded stream | Compute pipelines (Labs 2–3 streams, Lab 6 `w_in`/`y_out`) |
| **AXI4-Lite** | Memory-mapped (32/64-bit) | 5 (read + write) | Fixed at 1 | Control/status registers (Lab 7 `s_axi_control`, `extras/f2_axil_bram`) |
| **AXI4** ("full") | Memory-mapped (byte-addressed) | 5 (read + write) | 1–256 (bursts) | DDR/HBM controllers, DMA engines, kernel bulk memory ports (`m_axi`) |

Rule of thumb: use **AXI4-Stream** between compute stages (zero address overhead), **AXI4-Lite**
for control/config registers, and full **AXI4** for bulk tensor transfers to off-chip memory.

## 3. Memory-mapped AXI: the five channels

AXI4 and AXI4-Lite split reads and writes into five independent channels — each with its own
`VALID`/`READY` handshake — so read and write traffic run **full-duplex** simultaneously and
address requests can pipeline ahead of slow DRAM responses:

| Channel | Direction | Core signals | Role |
|---|---|---|---|
| **AR** (Read Address) | Master → Slave | `ARADDR` (+ burst/ID fields in full AXI4) | Requests a read |
| **R** (Read Data) | Slave → Master | `RDATA`, `RRESP` (`OKAY`/`SLVERR`), `RLAST` | Returns read data beat(s) |
| **AW** (Write Address) | Master → Slave | `AWADDR` (+ burst/ID fields in full AXI4) | Requests a write |
| **W** (Write Data) | Master → Slave | `WDATA`, `WSTRB` (per-byte write mask), `WLAST` | Sends write data beat(s) |
| **B** (Write Response) | Slave → Master | `BRESP` (`OKAY`/`SLVERR`) | Confirms write completion |

**AXI4-Lite** keeps only the single-beat core signals (dropping `*LAST`, burst fields, and IDs):
one `AR` returns one `R` beat; one `AW` + one `W` returns one `B` beat.

## 4. Full AXI4: bursts, addressing, and latency hiding

### Bursts and encoding
Sending an address per word wastes bus cycles and destroys DRAM row efficiency. In full AXI4, a
single address beat on `AR`/`AW` triggers up to 256 consecutive data beats:

```text
AR (master → slave), 1 beat  : ARADDR=0x4000  ARLEN=63 (64 beats)  ARSIZE=4 (16 B/beat)  ARBURST=INCR
R  (slave → master), 64 beats: 63 × RDATA, then final RDATA with RLAST=1
```

- **Length (`ARLEN`/`AWLEN`):** encoded as `beats − 1` (`0` = 1 beat, `255` = 256 beats).
- **Beat width (`ARSIZE`/`AWSIZE`):** encoded as `log2(bytes/beat)` (`4` → 16 B, `6` → 64 B on a
  512-bit bus). The request above moves `64 × 16 B = 1 KB` per `AR` beat.
- **Address mode (`ARBURST`/`AWBURST`):** `INCR` steps by `2^ARSIZE` per beat (tensors/weights),
  `FIXED` repeats `ARADDR` (FIFO register portals), `WRAP` wraps a cache line (CPU fills).
- **4 KB boundary rule:** a single burst may never cross a 4 KB (`0x1000`) aligned boundary.
  Interconnects assume ≥4 KB slave address windows so they can route a burst once from its start
  address; any AXI4 master or DMA must split transfers that would cross `0x1000`.

### Pipelining across DRAM/HBM latency
Off-chip DDR4/HBM2 takes ~100–300 ns (tens to hundreds of cycles) to return beat 0 after `AR`.
Waiting for `RLAST` before issuing the next `AR` leaves the data bus mostly idle. AXI4 masters
instead keep multiple **outstanding transactions** in flight on `AR`/`AW`:

```text
AR:  [burst 0] [burst 1] [burst 2] ... [burst 15]
                  ◄─── ~100-cycle DRAM latency ───►
R :                                    [64 beats of burst 0][64 beats of burst 1]...
```

Holding 16 outstanding 64-beat bursts (`1,024` beats in flight) saturates the `R` channel across
HBM latency. Optional **transaction IDs** (`ARID`/`RID`, `AWID`/`BID`) enforce ordering only within
matching IDs — different IDs may return out of order so multi-bank DRAM/HBM serves whichever bank
finishes first.

## 5. Host-to-FPGA integration and who implements what

Every memory-mapped slave owns a non-overlapping window in one flat byte-addressable space. Over
PCIe, the host CPU reaches that space through two paths — **MMIO** (*Memory-Mapped I/O*, single
register reads/writes via a PCIe **BAR**, *Base Address Register*) and bulk **DMA**:
fxl: (M), m_XXX means master; s_XXX means slave

```text
                PCIe Accelerator Card (PCB: Alveo U55C / V80 / AWS F2)
            ┌─────────────────────────────────────────────────────────────────────────────────────────────────┐
            │ ┌────────────────────────────────────────────────────────────────────────────────┐              │
            │ │ FPGA Package / Chip                                                            │              │
            │ │ ┌────────────────────────────────────────────────────────────────────────────┐ │              │
            │ │ │ Platform Shell  (AMD / AWS prebuilt IP — you do not write this)            │ │              │
┌────────┐  │ │ │ ┌──────────────┐          AXI4 (M)         ┌────────────────┐  ┌─────────┐ │ │              │
│  Host  │══╪═╪═╪►│ Hard PCIe +  ├──────────────────────────►│AXI Interconnect├┬►│Hard HBM │ │ │              │
│  CPU   │  │ │ │ │ XDMA Bridge  │                           │(or Versal NoC) ││ │Ctrl +   │ │ │              │
│ (x86)  │  │ │ │ └──────┬───────┘                           └────────▲───────┘│ │HBM2/2e  │ │ │              │
└────────┘  │ │ │        │                                            │        │ │(on-pkg) │ │ │              │
  (PCIe)    │ │ │        │ AXI4-Lite (M)                     AXI4 (M) │        │ └─────────┘ │ │              │
            │ │ │        │ (MMIO BAR0)                                │        │ ┌─────────┐ │ │ ┌──────────┐ │
            │ │ │        │                                            │        └►│DDR4 Ctrl├─┼─┼►│Board DDR4│ │
            │ │ │        │                                            │          │(V80/F2) │ │ │ │DIMM (PCB)│ │
            │ │ └────────┼────────────────────────────────────────────┼──────────┴─────────┘ │ │ └──────────┘ │
            │ │          │                                            │                      │ │              │
            │ │ ┌────────▼────────────────────────────────────────────┴──────────────────────┐ │              │
            │ │ │ Your Kernel / Custom Logic  (RTL or Vitis HLS — what you write)            │ │              │
            │ │ │ ┌───────────────┐  cfg/start ┌──────────────┐  Stream  ┌─────────────────┐ │ │              │
            │ │ │ │AXI4-Lite Slave├───────────►│Compute Engine│◄────────►│   AXI4 Master   │ │ │              │
            │ │ │ │(s_axi_control)│            │ (gemv_w4a8)  │          │   (HLS m_axi)   │ │ │              │
            │ │ │ └───────────────┘            └──────────────┘          └─────────────────┘ │ │              │
            │ │ └────────────────────────────────────────────────────────────────────────────┘ │              │
            │ └────────────────────────────────────────────────────────────────────────────────┘              │
            └─────────────────────────────────────────────────────────────────────────────────────────────────┘
```

### Who implements each AXI block?

| Block | Physical location | Implemented by | AXI role |
|---|---|---|---|
| **PCIe + XDMA Bridge** | FPGA chip (shell) | Vendor / AWS shell IP | **AXI4-Lite Master** (MMIO BAR0) + **AXI4 Master** (host DMA) |
| **AXI Interconnect / NoC** | FPGA chip (shell) | Vivado `SmartConnect` / Versal NoC | Crossbar routing masters to address-mapped slaves |
| **HBM / DDR4 Controllers** | FPGA chip (shell) | Hardened silicon (HBM) / vendor IP (DDR4) | **AXI4 Slaves** driving on-package HBM2/2e or PCB DDR4 DIMMs |
| **Control Register File** | FPGA chip (kernel) | **You** (RTL or HLS `s_axi_control` in Lab 7) | **AXI4-Lite Slave** (`args`, pointers, `start`/`done`) |
| **Bulk Memory Port (`m_axi`)** | FPGA chip (kernel) | **HLS compiler** or aligned RTL master (Lab 7) / IP (`AXI DataMover`) | **AXI4 Burst Master** feeding your engine over AXI4-Stream |

### Two integration patterns in this course
- **AXI4-Lite-only peripheral (`extras/f2_axil_bram`):** skips `m_axi` and HBM; host pushes weights/activations and
  reads outputs through 32-bit MMIO registers. Simple hand-written RTL (~250 LOC), but every PCIe
  read pays a ~2 µs round trip (`7.67 ms/tok` on F2).
- **AXI4-Lite control + AXI4 burst masters (Lab 7 on Alveo U50, Lab 8 on AWS F2):**
  host DMAs bulk buffers into HBM once, writes buffer pointers and dimensions over AXI4-Lite, and
  lets the kernel's `m_axi` masters burst directly from HBM (`1.7–2.2 ms/tok`).

**Why full general-purpose AXI4 masters are rarely hand-written:** an AXI4-Lite slave is ~100–250
lines of RTL, whereas a general-purpose AXI4 master (unaligned offsets, arbitrary widths, narrow
bursts, reordering) takes thousands of lines (Lab 7's HLS emits ~6,350 lines of Verilog just for
two `m_axi` masters). Constraining the contract to aligned full-width `INCR` bursts shrinks a
hand-written RTL kernel wrapper to ~350 lines (Lab 7's RTL track); otherwise generate `m_axi` via
HLS pragmas or pair hand-written AXI4-Stream RTL (Lab 3) with verified DMA IP such as AMD
`AXI DataMover`.

Next: [05-hbm.md](05-hbm.md).
