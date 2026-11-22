# 05 · On-chip memory: distributed RAM, block RAM, UltraRAM

Read this alongside Lab 4 (first BRAM) and before Lab 9 (buffers between the host and the
engine). [00-fpga-concepts.md](00-fpga-concepts.md#2-whats-on-the-chip) listed the memory blocks
in one table row each; this doc is the working knowledge behind those rows.

## 1. The tiers

The fabric is not a uniform sea of LUTs: etched between the LUT columns are columns of hard
blocks — DSP slices for multiplication, and SRAM macros for storage. On the course's default
part (KU5P, from AMD's Kintex UltraScale+ product table):

| Tier | What it is | Unit size | On the KU5P | Read |
|---|---|---|---|---|
| **Flip-flops** | individual bits in the logic fabric | 1 b | 433,920 FFs | same cycle, any amount in parallel |
| **Distributed (LUT) RAM** | LUTs doubling as tiny memories | 64 b per LUT6 | carved out of 216,960 LUTs | asynchronous (combinational) |
| **Block RAM** | dedicated dual-port SRAM macros | 36 Kb (splits into 2 × 18 Kb) | 480 blocks ≈ 16.9 Mb | synchronous, 1 cycle |
| **UltraRAM** | bigger, less flexible SRAM macros | 288 Kb | 64 blocks = 18 Mb | synchronous, 1 cycle (more when cascaded) |
| **Off-chip DRAM** | DDR4 / HBM behind a memory controller | GBs | — (F2's VU47P adds 16 GiB HBM) | tens–hundreds of cycles, via AXI |

In GPU terms: flip-flops are registers, BRAM/URAM play the role of shared memory / L1 — a fixed,
fast, precious resource you budget explicitly — and DDR/HBM is the capacity tier where weights
live ([02-llm-on-fpga-math.md](02-llm-on-fpga-math.md)).

## 2. Block RAM: a resource you occupy, not build

Each block RAM is a 36 Kb dual-port SRAM (`RAMB36E2`), usable whole or as two independent 18 Kb
halves (`RAMB18E2`). You don't construct it from logic; the synthesizer *infers* that your RTL
array fits one and maps it there. The block is consumed whole whether you fill it or not: Lab 4's
256 × 16 = 4 Kb table occupies under a quarter of one RAMB18E2, and the report still says
`one RAMB18E2, 1 LUT, 1 FF` — zero LUTs spent on storage.

**Aspect ratio.** A block's bit count is fixed; what you configure is its shape, depth × width.
An 18 Kb block offers:

```
16K × 1    8K × 2    4K × 4    2K × 9    1K × 18    512 × 36 (simple dual port only)
```

(widths of 9/18/36 exist because each byte carries a 9th, parity, bit). Depth × width ≈ 18 Kb in
every configuration — you're rewiring how the bits are addressed, not resizing the memory. Wider
than 36/72 bits, or deeper than one block, the tools gang blocks side by side or cascade them;
that's how Lab 9's buffers become 19 RAMB36s.

**A ROM is a RAM you never write.** There is no separate ROM primitive. Initialize the array
(`$readmemh` in `silu_lut.sv`), never write it, and the contents become part of the bitstream.

## 3. Reads are synchronous

A block RAM read is clocked, like a flip-flop — not combinational, like a LUT:

```
             edge N                edge N+1
clk     ────┐________┌────────────┐________
addr    ══ 0x18 ═════╬══ next ═════════════     present the address before edge N
data    ══ old ══════╬══ rom[0x18] ════════     output updates just after edge N
                                  ↑ downstream logic samples it here
```

The address is sampled *at* the clock edge; the data appears just after it and holds until the
next edge. Internally a read is a physical sequence — decode, drive a wordline, sense-amplify
the bitlines — launched by the edge; no combinational path from address to data exists. Hence:

- **Write the read inside `always_ff`** (`y_q <= rom[addr];`). That's what makes BRAM inference
  *possible*: the RTL's semantics match the silicon's. An `assign y = rom[addr]` (asynchronous
  read) can only become distributed RAM.
- **Every RAM read costs a pipeline stage.** You can't look up a value and use it in the same
  cycle. Lab 4's unit has 1 cycle of latency, and `out_valid` is `in_valid` delayed one
  register — the same valid-travels-with-data pattern as Lab 2's `s1_valid`/`s2_valid`.

## 4. Dual port

A **port** is one complete access interface: its own address, data, enable, clock. Block RAMs
have two, fully independent — two addresses served in the same cycle, even from different clock
domains. That concurrency is the point: with one port, a producer and a consumer would take
turns; with two, port A writes address 7 while port B reads address 200.

- **True dual port (TDP):** each port does a read *or* a write each cycle, any combination.
- **Simple dual port (SDP):** port A writes, port B reads. The freed wiring is what enables the
  widest shapes (512 × 36 on an 18 Kb block, 512 × 72 on a 36 Kb). Most streaming designs want
  exactly this: a **FIFO** is an SDP RAM with a write pointer on one port and a read pointer on
  the other, and with a separate clock per port it's also the standard clock-domain crossing
  (an "async FIFO").

The one hazard is a **same-address collision**. One port writing while the other reads the same
address in the same cycle returns old, new, or undefined data depending on a configured mode
(`READ_FIRST` / `WRITE_FIRST` / `NO_CHANGE`); two ports writing the same address corrupts it.
There is no arbiter — not colliding is the design's job, usually structurally: a FIFO's pointers
never meet while the flags are honored, and in Lab 9 the host fills the buffers over AXI-Lite on
one port *before* the engine starts reading on the other.

## 5. Distributed RAM: LUTs as memory

A LUT6 implements logic as a 64-entry truth table — so it *is* a 64-bit memory, and the tools
can gang LUTs into small memories smeared through the fabric. Reads are asynchronous (same
cycle, no clock), which is exactly what block RAM can't do; the cost is your logic budget.
Right for register files, shallow FIFOs, and anything under a few hundred bits. Wrong for big
tables: Yosys, which is conservative about BRAM inference, turns Lab 4's table into ~50 LUTs
(`extras/opensource_synth`) where Vivado uses a quarter of a free RAMB18E2. Force a choice with
`(* rom_style = "block" *)` or `"distributed"` (and `ram_style` for RAMs).

## 6. UltraRAM, and where weights actually live

UltraRAM trades flexibility for density: 288 Kb per block, a fixed 4K × 72 shape, two ports on a
single clock, and column-internal cascading for building multi-megabit memories without fabric
routing. On devices that have it, large on-chip tensors (KV tiles, activation buffers) belong
here, keeping block RAM for the many small, oddly-shaped buffers.

None of it holds an LLM's weights: the KU5P's 16.9 Mb of BRAM + 18 Mb of URAM together are
~4.4 MB. Weights stream from off-chip DRAM/HBM, and on-chip SRAM's job is to hold everything
else close to the datapath ([02-llm-on-fpga-math.md](02-llm-on-fpga-math.md)).

## 7. Bandwidth by instantiation

Each block serves its two ports every cycle, independently — so on-chip bandwidth scales with
how many blocks you use, not with a shared bus. 480 BRAMs × 2 ports × up to 72 bits at 300 MHz
is ~2.6 Tb/s of aggregate on-chip bandwidth on the KU5P. This is the FPGA counterpart of a GPU's
banked shared memory, and it's where streaming datapaths get fed despite modest clocks: Lab 9's
weight memory is 8,192 beats × 80 bits (16 int4 weights plus the scale slot) = 640 Kb spread
over 18 of its 19 RAMB36s, and the engine pulls one full 80-bit beat from it every cycle.
