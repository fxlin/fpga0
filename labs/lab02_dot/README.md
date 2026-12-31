# Lab 02 · Streaming dot product: lanes, trees, pipelines, handshakes

**Goal:** scale Lab 1's 1 MAC/cycle unit to $P$ MACs/cycle, introducing the two mechanisms every
real FPGA datapath is built around: a **multi-stage pipeline** and **`valid`/`ready` streaming
with backpressure**.

## Overall design

```
 in (P int8 pairs/beat, in_last)
        │  valid / ready
        ▼
  ┌───────────────────┐     ┌──────────────────┐     ┌────────────────────┐
  │ S1: P multipliers │────►│ S2: balanced     │────►│ S3: accumulate,    ├──► out (int32/vector)
  │     (int8 × int8) │     │     adder tree   │     │     emit on last   │    valid / ready
  └───────────────────┘     └──────────────────┘     └────────────────────┘
```

fxl: each beat sends in P pairs. the above: a pipeline

A **beat** is one `valid && ready` transfer across the stream interface ("beat" is standard AXI
vocabulary; the hierarchy to keep in mind is *lane < beat < vector*). Each input beat packs $P$
signed `int8` pairs `(a_p, b_p)` into wide buses (`in_a[8p +: 8]`, `in_b[8p +: 8]`). Because a
stream is just an endless sequence of beats, `in_last` marks the final beat of a vector and rides
down the pipeline alongside its data (`s1_last`, `s2_last`) so `S3` knows when to emit `out_data`
and reset `acc` even when bubbles or stalls shift beats in time.

## Spatial parallelism and balanced adder trees

**Lanes.** Unrolling $P$ multipliers in parallel turns one clock tick into $P$ MACs/cycle. That
spatial parallelism is the core knob that lets an FPGA at ~300 MHz compete with a multi-GHz CPU.

**Balanced adder tree.** Summing $P$ products in a sequential chain puts $P - 1$ adders in series;
a balanced binary tree reduces the depth to $\log_2 P$ levels (4 adder delays instead of 15 at
$P = 16$). In `dot_stream.sv`, the tree is written as an `always_comb` loop that reduces pairs
level by level into a `TW = 16 + log2(P)`-bit sum — the `for` loops are unrolled at elaboration
time into $P - 1$ physical adders.

**The DSP-cascade synthesis trap.** Even though the RTL describes a balanced tree, Vivado's DSP
inference recognizes "products feeding an adder tree" as a multiply-accumulate cascade (the way
DSP48E2 slices chain together). It then decides `8 × 8` multiplies are too small for DSPs and
builds everything from LUTs — *while keeping the linear cascade* ($P - 1$ adders in series, 32
logic levels instead of 12, halving Fmax). Placing `(* use_dsp = "no" *)` on `s1_prod` disables
that inference so the balanced tree survives as written.

## Pipelining, valid/ready handshakes, and backpressure

**Latency vs. throughput.** `S1`, `S2`, and `S3` each end in a bank of flip-flops. A single beat
takes **3 cycles** to cross the module (latency), but a new beat can enter every cycle (throughput
= 1 beat/cycle). The only overhead on a long run is a few drain cycles at the very end.

**`valid`/`ready` and global stall.** A beat transfers on a rising clock edge if and only if both
`valid` and `ready` are `1`. When the consumer drops `out_ready` while `out_valid` is high,
`dot_stream` freezes every pipeline stage simultaneously (`advance = !(out_valid && !out_ready)`)
and drops `in_ready` so the producer waits. Global stall is the simplest correct backpressure
scheme; its trade-off is that `in_ready` depends combinationally on `out_ready`, which can become a
long timing path in large designs (solved there by inserting a 2-entry registered *skid buffer*).

## Stress-testing flow control

A testbench that holds `in_valid = 1` and `out_ready = 1` every cycle can pass a completely broken
pipeline. `tb_dot.sv` therefore models the producer and consumer as two concurrent `initial`
processes that inject random input bubbles (`VALID_PCT`) and random output backpressure
(`READY_PCT`), while enforcing the stream protocol rule that once `in_valid` rises it stays stable
until `in_ready` accepts the beat.

## Code map

| File | Role |
|---|---|
| [`rtl/dot_stream.sv`](rtl/dot_stream.sv) | Parameterized $P$-lane 3-stage streaming dot-product engine (template for Lab 3) |
| [`tb/tb_dot.sv`](tb/tb_dot.sv) | Concurrent producer/consumer SV testbench with randomized stalls and bubbles |
| [`test_dot.py`](test_dot.py) | Optional cocotb (Python/numpy) testbench sweeping `P = 4, 8, 16` + throughput assertion |

---

## How to run

```bash
./run_sim.sh                                            # P=8, randomized stalls (VALID_PCT=70, READY_PCT=60)
GENERICS="P=16,VALID_PCT=100,READY_PCT=100" ./run_sim.sh # no-stall run: measure peak throughput
P=16 ./run_impl.sh                                      # Vivado OOC synth + P&R for 16 lanes (4.0 ns)
pytest labs/lab02_dot                                    # optional cocotb suite (from repo root)
```

*SystemVerilog testbench note:* in `tb_dot.sv`, variables inside loops in `initial` blocks are
declared before being assigned (an inline initializer like `longint sum = 0;` inside a loop is
implicitly static in SV and executes only once at time 0; Verilator catches this as
`IMPLICITSTATIC`).

## Results

Expected simulation output:

```text
P=8: 200 dot products, 670 beats in 1072 cycles (0.625 beats/cycle) with VALID_PCT=70 READY_PCT=60
TEST PASSED
P=16: 200 dot products, 724 beats in 727 cycles (0.996 beats/cycle) with VALID_PCT=100 READY_PCT=100
TEST PASSED
```

724 beats complete in 727 cycles (3 cycles of pipeline drain).

Measured out-of-context implementation on the KU5P at a 4.0 ns target (Vivado 2025.2, 0 DSPs — all
8×8 multipliers in LUTs):

| Configuration | LUT | FF | WNS | Fmax est. | Critical-path logic levels |
|---|---:|---:|---:|---:|---:|
| `P=8` | 636 | 216 | +1.453 ns | 393 MHz | 9 |
| `P=16` | 1,206 | 345 | +0.776 ns | 310 MHz | 12 |
| `P=16`, without `use_dsp = "no"` | 1,332 | 345 | −2.577 ns | 152 MHz | 32 |
