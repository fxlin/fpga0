# 00 · FPGA concepts: the mental model

Read this before Lab 0. It's the minimum theory you need. Everything here comes back in the labs.

## 1. What an FPGA is

A CPU or GPU runs a *program*: a sequence of instructions over fixed hardware. An FPGA has no
program. It is a sea of small configurable blocks plus a programmable wiring network, and the
"bitstream" you load sets every switch so the chip *becomes* your circuit. Your design isn't
executed; it is instantiated.

Consequences that shape everything:

- **Everything runs in parallel, all the time.** 5,000 multipliers in your design means 5,000
  physical multipliers working every clock cycle. Nothing is "called."
- **There is one heartbeat: the clock.** On every rising edge, every flip-flop in the design
  captures its input at the same instant. Between edges, combinational logic settles.
- **Speed = clock frequency × work per cycle.** FPGAs clock slowly (typically 200–500 MHz for
  big designs vs ~2 GHz for a GPU), so they win only by doing a lot per cycle, exactly the
  right thing for each workload.

## 2. What's on the chip

| Block | What it is | Count on an AMD Alveo V80 (Versal XCV80) |
|---|---|---|
| **LUT** (look-up table) | 6-input truth table: any boolean function of 6 bits | 2.6 M |
| **FF** (flip-flop) | 1 bit of state, updates on the clock edge | ~5.1 M |
| **Carry chain** | fast dedicated wiring for adders | (inside the logic blocks) |
| **DSP slice** (DSP58) | hard multiplier + adder + accumulator (27×24 mult, 58-bit acc) | 10,848 |
| **Block RAM** | 36 Kb dual-port SRAM blocks | 132 Mb total |
| **UltraRAM** | 288 Kb SRAM blocks, larger and less flexible | 541 Mb total |
| **HBM** | DRAM stacks in the package, behind a hardened controller + NoC | 32 GB, 820 GB/s peak |
| **Transceivers / hard IP** | PCIe Gen5, 100G/400G Ethernet MACs, etc. | 4× QSFP56 on the card |

For an LLM engine, three numbers dominate: **DSP count** (multipliers), **on-chip SRAM**
(activations, KV tiles, buffers), and **external memory bandwidth** (weights). LUTs are the
glue, and also a source of multipliers for very low-bit math (Lab 6 measures that). The memory
blocks get their own doc: [05-fpga-memory.md](05-fpga-memory.md).

The DSP numbers are worth internalizing. A DSP48E2 (UltraScale+) computes `P = A*B + C` with a
27×18 multiplier and a **48-bit** accumulator. That's why Lab 3's accumulator is 48 bits: that
width is free inside a DSP.

## 3. The design flow

```
 RTL (.sv)  ──►  lint + simulate  ──►  synthesis  ──►  place & route  ──►  timing  ──►  bitstream  ──►  hardware
            (Vivado xsim;          (Vivado:          (Vivado:            (did every     (on F2: AWS
            Verilator)             RTL -> LUTs,      where each cell     path fit in     turns your
            seconds                FFs, DSPs, RAMs)  goes, wires)        one period?)    DCP into an AFI)
                                   minutes           minutes – hours
```

- **Simulation** proves the design is *logically* correct. It is fast and has full visibility.
  You live here.
- **Synthesis** turns RTL into the chip's primitives. It tells you resource usage.
- **Place and route** puts each primitive somewhere on the die and wires them. Only now are wire
  delays known, so only now do you know the real maximum clock (**Fmax**).
- **Timing closure** = making every register-to-register path fit within one clock period.
  On a big design (a V80 at 70% full) a single P&R run takes hours, and closing timing can take
  weeks. This is a large share of real FPGA engineering effort; Lab 6 gives you a small taste.

## 4. Thinking in hardware

### Registers and combinational logic

Every synchronous design is: registers → combinational logic → registers → … The clock period
must be longer than the slowest combinational path between two registers (plus some setup time).
That slowest path is the **critical path**, and it sets Fmax.

```
   ┌────┐   comb logic (adders, muxes)   ┌────┐
──►│ FF │──►──────────── 4.2 ns ────────►│ FF │──►     Fmax ≈ 1 / 4.2 ns ≈ 238 MHz
   └────┘                                └────┘
```

**FF vs register.** A flip-flop (FF) stores 1 bit, captured at the clock edge. A register is a
group of flip-flops sharing a clock and storing a multi-bit value: a 16-bit register is 16
flip-flops. The two words are used almost interchangeably, and a 1-bit register is just one
flip-flop. Vivado's utilization report counts flip-flops in its "CLB Registers" row (Lab 3's
engine: 528).

### Pipelining: the most important trick

Cut a long path with a register in the middle: each half is shorter, so the clock can go faster.
You pay one cycle of **latency**, but **throughput** (results per cycle) stays at one. On a
Lattice ECP5, one register stage took the GEMV engine from **58.9 MHz to 98.2 MHz**; Lab 6
repeats the experiment in Vivado on UltraScale+.

```
 no pipeline:   [ multiply ─── add tree ]               1 result/cycle @ 59 MHz (ECP5)
 pipelined:     [ multiply ] → reg → [ add tree ]       1 result/cycle @ 98 MHz, +1 cycle latency
```

LLM engines are built as long pipelines that stream data: latency of tens of cycles doesn't
matter when you process millions of weights per token. Throughput is what counts.

### Latency vs throughput

- **Latency**: cycles from an input going in to its result coming out (Lab 3: 6 cycles).
- **Throughput**: results per cycle in steady state (Lab 3: 1 beat = 16 weights per cycle).
- **Initiation interval (II)**: cycles between accepting new inputs (1 is ideal).

### Streams and valid/ready handshakes

Modules talk through streams. A transfer happens on a clock edge where **both** `valid`
(producer has data) and `ready` (consumer can take it) are 1. This is the core of AMBA
AXI-Stream, which nearly every FPGA IP uses.

Module: 
A module is SystemVerilog's unit of hardware: a named block with input and output ports and, inside, the logic (FFs and combinational logic) that connects them

```
 clk     _/‾\_/‾\_/‾\_/‾\_/‾\_/‾\_
 valid   ___/‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾\_____
 ready   ‾‾‾‾‾‾‾\_______/‾‾‾‾‾‾‾‾‾
 data    ---< A >< B        >-----
                ^       ^   ^
                A moves B waits, B moves
```
to read the diagram:
signals. "valid/data" driven by producer; "ready" by consumer. 
data bus. A: bus holds value A; B: bus holds value B. 

Rules: a producer must not drop `valid` or change data until the beat is accepted, and must
not wait for `ready` before raising `valid`. When the consumer is slow (`ready` low), pressure
propagates backwards through the pipeline: **backpressure**. Lab 2 builds and tests this.

## 5. Numbers in hardware: fixed point

No floating point by default. FP adders and multipliers built from fabric cost far more logic and
latency than integer ones (Versal's DSP58s do have hardened FP32 support, older DSPs don't).
LLM accelerators mostly use integers plus scale factors, i.e. quantization:

- **Integers with explicit widths.** `int8 × int8` needs 16 bits; a sum of N of them needs
  `16 + log2(N)` bits. You pick every width. Too narrow means silent wraparound.
- **Qm.n fixed point**: an integer understood to be divided by 2ⁿ. Lab 4 uses Q3.4 in, Q7.8 out.
- **Quantization (W4A8)**: weights as int4 with a float scale per group of 32, activations as
  int8 with a scale per vector. The hardware does pure integer math; scales are applied once
  per group (in hardware) and once per output (in software). `common/quant.py` is the exact spec.

## 6. How you know it works: verification

Hardware bugs are expensive (a re-spin of a chip, or hours per FPGA rebuild), so the
discipline is: **every module gets a testbench and a golden model before you trust it.**

- **Golden model**: a short, obviously correct software implementation (numpy here). The RTL must
  match it **bit for bit**, not approximately. Approximate matches hide bugs.
- **Testbench**: drives inputs, collects outputs, compares. Here it's a self-checking
  SystemVerilog module fed by **golden vectors** that Python writes to files, so it runs in any
  simulator (Vivado's xsim by default). For model-in-the-loop tests, the course also uses
  [cocotb](https://www.cocotb.org), which runs Python testbenches against the RTL.

  cocotb is a Python library that plugs into the simulator (Verilator here). The simulator still runs the SystemVerilog design, and cocotb hands control back and forth between it and your Python code

  "Model-in-the-loop" means the Python model and the simulated RTL run together, live: the model calls into the hardware simulation while it is executing, instead of having its inputs and outputs recorded to files beforehand.


- **Randomization**: random data, random stalls (by producer, consumer..), random shapes. The bugs live in the corners
  (backpressure in the same cycle a row ends, `-128 × -128`, …).
- **Waveforms**: when a test fails, open the simulation in the Vivado GUI (`xsim <snapshot> -gui`)
  and look at the signals cycle by cycle. This is the hardware equivalent of a debugger.

## 7. Where the LLM fits

At batch 1, every decode step multiplies each weight matrix by one vector (GEMV), and each
weight is used exactly once. So:

```
tokens/s  ≤  memory bandwidth  /  bytes of weights (+ KV cache) per token
```

The hardware's job is to **consume the weight stream at full memory bandwidth** with as little
else in the way as possible. Lab 3's engine eats P int4 weights per cycle; at 300 MHz with
P=16 that's 2.4 GB/s. A V80's HBM peak of 820 GB/s would need P ≈ 5,500 lanes. See
[02-llm-on-fpga-math.md](02-llm-on-fpga-math.md).
