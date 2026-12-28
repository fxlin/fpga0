# 00 · FPGA concepts: the mental model

Read before Lab 0. Core rule: **an FPGA does not run a program — it *becomes* your circuit.**

## 1. Software vs. hardware

A CPU or GPU executes instructions on fixed silicon. An **FPGA** (*Field-Programmable Gate Array*)
has no instruction stream: it is a grid of small configurable logic cells inside a programmable
wiring network (together, the **fabric**). Compiling a design produces a **bitstream** that sets
millions of switches so the chip physically wires itself into your circuit.

Your design is **instantiated**, not executed:

- **True spatial parallelism.** 5,000 multipliers in your design means 5,000 physical multipliers
  computing every clock cycle. Nothing is "called."
- **Speed = clock frequency × work per cycle.** Programmable routing is slower than ASIC metal, so
  large FPGA designs clock at **200–500 MHz** (vs. ~2 GHz on a GPU). FPGAs win on work per cycle.
- **Explicit data movement.** No hardware cache hides latency; you place every buffer and schedule
  every transfer.

## 2. Clocks, logic, state, and streams

### Registers and combinational logic

Synchronous FPGA designs march to a single **clock** toggling `0 → 1 → 0 → 1`. Every circuit splits
into two primitives:

- **Combinational logic** — stateless gates (AND/OR, adders, muxes). Outputs follow inputs after a
  short propagation delay.
- **Flip-flops (FFs) and registers** — clocked state. One **flip-flop** holds **1 bit**; on every
  **rising edge** (`0 → 1`) of the clock, it captures its input and holds it until the next edge.
  A **register** is a multi-bit group of FFs sharing a clock (e.g., 16-bit register = 16 FFs).
  Vivado reports FFs under "CLB Registers" (Lab 3's engine: 528).

Every synchronous circuit alternates **registers → combinational logic → registers**:

```
   ┌────┐   comb logic (adders, muxes)   ┌────┐
──►│ FF │──►──────────── 4.2 ns ────────►│ FF │──►     Fmax ≈ 1 / 4.2 ns ≈ 238 MHz
   └────┘                                └────┘
```

Every signal must leave a launch register, settle through combinational logic, and arrive at the
next register before the next clock edge (minus **setup time**). The slowest register-to-register
path is the **critical path**; its delay sets the maximum clock frequency (**Fmax**).

### Pipelining

To raise Fmax, cut a long combinational path by inserting a register in the middle (**pipelining**):

```
 no pipeline:   [ multiply ─── add tree ]               1 result/cycle @ 59 MHz (ECP5)
 pipelined:     [ multiply ] → reg → [ add tree ]       1 result/cycle @ 98 MHz, +1 cycle latency
```

On a Lattice ECP5, one pipeline register lifted the GEMV engine from **58.9 MHz to 98.2 MHz**
(Lab 6 repeats this on UltraScale+).

- **Latency**: cycles from input to output (Lab 3: 6 cycles).
- **Throughput**: results per cycle in steady state (Lab 3: 1 output beat = 16 weights/cycle).
- **Initiation interval (II)**: cycles between accepted inputs (`II = 1` = one new input every cycle).

LLM decode streams millions of weights per token, so tens of cycles of latency are negligible —
**throughput dominates**.

### Modules, streams, and valid/ready handshakes

Designs compose **modules** (named SystemVerilog hardware blocks with input/output ports and
internal FFs/logic). Modules pass streaming data over a **valid/ready handshake** (the core of
**AMBA AXI-Stream**):

- Producer drives `data` and asserts `valid = 1` when data is present.
- Consumer asserts `ready = 1` when it can accept data.
- One transfer — a **beat** — occurs on any rising clock edge where **`valid && ready`**.

```
 clk     _/‾\_/‾\_/‾\_/‾\_/‾\_/‾\_
 valid   ___/‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾\_____     (producer)
 ready   ‾‾‾‾‾‾‾\_______/‾‾‾‾‾‾‾‾‾     (consumer)
 data    ---< A >< B        >-----     (producer)
                ^       ^   ^
                A moves │   B moves
                        B holds (consumer not ready)
```

Two protocol rules prevent deadlock:
1. Once `valid` is high, the producer must hold `valid` and `data` stable until `valid && ready`.
2. The producer must not wait for `ready` before asserting `valid`.

When a slow consumer deasserts `ready`, stalls propagate upstream (**backpressure**; Lab 2).

WNS: worst negative slack. >0 means closes timing, <0 means deficit

## 3. Physical blocks on the chip

Physical building blocks on an AMD FPGA fall into two categories:
1. **Programmable fabric** — millions of general-purpose logic cells and flip-flops.
2. **Hard blocks** — fixed-function silicon columns (multipliers, SRAM, high-speed I/O) embedded
   in the fabric for density and speed.

This course's default target is the **AMD Alveo U55C** (`xcu55c-fsvh2892-2L-e`), which uses the
exact same **Virtex UltraScale+ VU47P** silicon die as **AWS F2** (`xcvu47p-fsvh2892-2-e`, Lab 9).
The table compares U55C / F2 against the newer **AMD Alveo V80** (Versal XCV80):

| Category | Block | What it is | Alveo U55C / F2 (default) | Alveo V80 |
|---|---|---|---|---|
| **Fabric** | **LUT** (look-up table, **LUT6**) | 64-bit SRAM storing a 6-input truth table (2⁶ rows → 1-bit output, or two 5-input LUTs sharing inputs); computes any 6-bit boolean function by lookup | 1.30 M | 2.6 M |
| **Fabric** | **FF** (flip-flop) | 1 bit of clocked state | 2.61 M | ~5.1 M |
| **Fabric** | **Carry chain** | Dedicated vertical wiring inside logic blocks for fast adders | (in logic blocks) | (in logic blocks) |
| **Hard math** | **DSP slice** (DSP48E2 / DSP58) | Hardwired MAC: 27×18 mult + 48-bit acc (U55C DSP48E2); 27×24 mult + 58-bit acc (V80 DSP58) | 9,024 | 10,848 |
| **Hard SRAM** | **Block RAM (BRAM)** | 36 Kb dual-port SRAM blocks, splittable into 2 × 18 Kb ([02-fpga-memory.md](02-fpga-memory.md)) | 70.9 Mb (2,016) | 132 Mb |
| **Hard SRAM** | **UltraRAM (URAM)** | 288 Kb SRAM blocks — 8× denser, less flexible ([02-fpga-memory.md](02-fpga-memory.md)) | 270 Mb (960) | 541 Mb |
| **External memory** | **HBM** (High Bandwidth Memory) | In-package DRAM stacks behind hardened controllers (plus an on-chip **NoC** on Versal) | 16 GB, ~460 GB/s | 32 GB, 820 GB/s |
| **Hard I/O** | **Transceivers / hard IP** | Fixed PCIe and 100G/400G Ethernet MACs | PCIe Gen3×16 / Gen4×8, 2× QSFP28 | PCIe Gen5, 4× QSFP56 |

For an LLM accelerator, three budgets dominate: **compute** (DSPs, or LUTs for very low-bit
multipliers — measured in Lab 6), **on-chip SRAM** (BRAM + URAM for activations, KV tiles, and
buffers), and **external memory bandwidth** (HBM/DDR for weights).

On UltraScale+, each **DSP48E2** computes `P = A * B + C` with a 27×18 multiplier and a **48-bit
accumulator** — which is why Lab 3's accumulator is 48 bits wide (that width is free in silicon).

## 4. Numbers in hardware: integers and fixed point

Floating point in fabric costs far more area and latency than integer math (Versal DSP58s add
hardened FP32; UltraScale+ DSP48E2s are integer-only). LLM accelerators use integers plus scales
(**quantization**):

- **Explicit widths.** You size every wire. `int8 × int8` requires 16 bits; summing $N$ products
  requires `16 + log2(N)` bits. Too narrow causes silent wraparound — no exceptions, no NaNs.
- **Fixed point (`Qm.n`).** An integer interpreted as `value / 2^n` (binary point $n$ bits from
  the right). Plain integer adders work directly. Lab 4's SiLU table uses `Q3.4` in, `Q7.8` out.
- **Group quantization (`W4A8`).** Weights are **int4** with one float scale per group of 32;
  activations are **int8** with one scale per vector. Hardware runs pure integer math; scales
  apply once per group (hardware) and once per output (software). Spec: [common/quant.py](../common/quant.py).

## 5. The design flow

Hardware is written as **RTL** (*Register-Transfer Level*) in SystemVerilog (`.sv`), describing
registers and the combinational logic between them:

```
 RTL (.sv)  ──►  lint + simulate  ──►  synthesis  ──►  place & route  ──►  timing  ──►  bitstream  ──►  hardware
            (Vivado xsim;          (Vivado:          (Vivado:            (every path    (AWS F2:
             Verilator)             RTL → LUTs,       cell placement      within 1       DCP → AFI)
             seconds                FFs, DSPs, RAMs)  + wiring)           period?)
                                    minutes           minutes – hours
```

- **Lint & simulate (seconds).** `verilator -Wall` catches structural bugs statically; **xsim** or
  **Verilator** runs **behavioral simulation** directly on RTL (plus AMD's `UNISIM` models for any
  instantiated primitives/IP) to prove logical correctness. You spend most time here.
- **Synthesis (minutes).** Maps RTL to chip primitives (LUT6s, FFs, DSPs, BRAMs) and reports
  resource utilization.
- **Place & route, P&R (minutes–hours).** Assigns every primitive a die site and routes wires.
  Real wire delays — and real **Fmax** — are known only after P&R.
- **Timing closure.** **Static Timing Analysis (STA)** checks that every register-to-register path
  meets the clock period (positive **slack**). On a 70%-full V80, one P&R run takes hours and
  closure can take weeks (Lab 6).
- **Bitstream.** Final configuration image. On AWS F2 (Lab 9), AWS converts Vivado's design
  checkpoint (**DCP**) into an **AFI** (*Amazon FPGA Image*) to load onto the card.

Vivado can also simulate the post-synthesis or post-P&R primitive netlist (annotated with real cell
and wire delays), but it is 10×–1000× slower than RTL simulation. Standard flow: behavioral RTL
simulation proves logic, and STA proves timing exhaustively.

## 6. Verification

Hardware rebuilds take minutes to hours and silicon has no `printf`. Every module gets a
self-checking testbench and a golden model before synthesis:

- **Golden model**: reference software implementation (NumPy here). RTL must match **bit for bit**;
  approximate matches hide real bugs.
- **Testbench**: simulation-only driver/checker. Primary lab testbenches are self-checking
  SystemVerilog fed by Python-generated **golden vectors** (runs in both `xsim` and `Verilator`).
- **Model-in-the-loop ([cocotb](https://www.cocotb.org))**: Python library plugging into
  Verilator so Python drives RTL pins and checks outputs live (in Lab 5, the Python LLM calls the
  simulated engine directly).
- **Randomization**: randomized data, shapes, and producer/consumer stalls expose corner bugs
  (e.g., backpressure on the last cycle of a row, `-128 × -128`).
- **Waveforms**: `xsim <snapshot> -gui` inspects every signal cycle-by-cycle — the hardware
  debugger.

## 7. Where the LLM fits

At batch 1, each decode token multiplies every weight matrix by one activation vector (**GEMV**,
*General Matrix-Vector multiply*), reading each weight once:

```
tokens/s  ≤  memory bandwidth  /  bytes of weights (+ KV cache) per token
```

The FPGA's job is to stream weights at full memory bandwidth. Lab 3 consumes `P` int4 weights per
cycle (`P = 16` at 300 MHz → `2.4 GB/s`); saturating a U55C / F2's 460 GiB/s (≈ 494 GB/s) HBM2
peak takes `P ≈ 3,300` lanes (and a V80's 820 GB/s takes `P ≈ 5,500`).

Full scaling math: [03-llm-on-fpga-math.md](03-llm-on-fpga-math.md). Next:
[01-systemverilog-crash-course.md](01-systemverilog-crash-course.md).
