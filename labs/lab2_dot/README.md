# Lab 2 · Streaming dot product: lanes, trees, pipelines, handshakes

**Goal:** go from 1 MAC/cycle to P MACs/cycle, and learn the two things that every real
datapath has: a **pipeline** and **valid/ready flow control with backpressure**.

```
 in (P pairs/beat) ──► [S1: P multipliers] ──► [S2: adder tree] ──► [S3: accumulate] ──► out (1 int32/vector)
                    valid/ready                                                       valid/ready
```

A **beat** is one valid/ready transfer, and each beat carries P **(a, b) pairs** of int8 packed
into the wide `in_a`/`in_b` buses (pair p is `in_a[8p +: 8]` with `in_b[8p +: 8]`), so accepting
one beat per cycle does P MACs/cycle. "Beat" is standard AXI vocabulary (the spec's official
word is "transfer"); the size hierarchy to keep in mind is element/lane < beat < vector/packet.

**S1–S3** are the three pipeline stages a beat flows
through — multiply, adder tree, accumulate — one register stage each: 3 cycles of latency,
1 beat/cycle of throughput.


## Run

```bash
./run_sim.sh                                            # P=8, random stalls on both sides
GENERICS="P=16,VALID_PCT=100,READY_PCT=100" ./run_sim.sh   # no stalls: measure throughput
P=16 ./run_impl.sh                                      # Vivado: resources + timing for 16 lanes
```

```
P=8: 200 dot products, 670 beats in 1072 cycles (0.625 beats/cycle) with VALID_PCT=70 READY_PCT=60
TEST PASSED
P=16: 200 dot products, 724 beats in 727 cycles (0.996 beats/cycle) with VALID_PCT=100 READY_PCT=100
TEST PASSED
```

## Read

[`rtl/dot_stream.sv`](rtl/dot_stream.sv) top to bottom; it's the template for Lab 3.
Then the producer and consumer `initial` blocks in [`tb/tb_dot.sv`](tb/tb_dot.sv): two
concurrent processes, just like two pieces of hardware talking over a stream.

[`test_dot.py`](test_dot.py) is the same testbench in Python (cocotb, optional): `drive()` is the
producer, `monitor()` the consumer, and numpy's `np.dot` supplies the expected results. It runs
P = 4, 8 and 16 under Verilator and adds a no-stall test that asserts more than 0.95 beats/cycle.
Run it from the repo root with `pytest labs/lab2_dot`.

## Concepts

**Lanes.** Each beat carries P (a, b) pairs packed into one wide vector (`in_a[8p +: 8]` is lane
p). P multipliers work in parallel. Throughput is now P MACs/cycle: the knob that lets an
FPGA at 300 MHz compete with a 2 GHz processor.

**Adder tree.** Summing P products in a chain is P-1 adders deep; a balanced tree is log2(P).
At P=16 that's 4 adder delays instead of 15. The tree is written as an `always_comb` that
reduces pairs level by level: the `for` loops are unrolled into P-1 physical adders.

**Vivado can turn the adder tree into a chain.** Measured on the KU5P at a 4 ns target (Vivado 2025.2;
all multipliers are built from LUTs, 0 DSPs):

| P | LUT | FF | WNS | Fmax est. | logic levels on the critical path |
|---|---|---|---|---|---|
| 8 | 636 | 216 | +1.453 ns | 393 MHz | 9 |
| 16 | 1,206 | 345 | +0.776 ns | 310 MHz | 12 |
| 16, without `use_dsp = "no"` | 1,332 | 345 | −2.577 ns | 152 MHz | 32 |

The last row is the same RTL minus one attribute on `s1_prod`. Vivado's DSP inference recognizes
"products feeding an adder tree" as a multiply-accumulate pattern and restructures it into a
cascade, one product added per stage, which is how you would chain DSP slices. It then decides an
8×8 multiply is too small for a DSP and builds everything from LUTs, but keeps the cascade:
P−1 = 15 adders in a row instead of 4 levels. `(* use_dsp = "no" *)` on the products switches the
inference off and the tree survives as written. The RTL was a balanced tree all along; only the
timing report showed what was built.

**Pipelining.** Three register stages: multiply → tree → accumulate. Each beat takes 3 cycles to
get through (latency), but a new beat enters every cycle (throughput 1). Why 727 cycles for
724 beats? The last beat needs the pipeline to drain.

**valid/ready and backpressure.** A beat transfers on an edge where `valid && ready`. The
consumer can hold `out_ready` low; then this design freezes every stage (`advance = 0`) and
drops `in_ready` so the producer waits. This "global stall" is the simplest correct scheme.
Its cost: `in_ready` is a combinational function of `out_ready`, so in a big design the ready
signal becomes a long path across the chip. The fix is a *skid buffer* (exercise 1).

**The testbench is half the lab.** It randomizes both sides: the producer inserts bubbles
(`VALID_PCT=70`) and the consumer applies backpressure (`READY_PCT=60`). The producer follows
the protocol rule that once `valid` is up it stays up until accepted. Bugs in flow control only
show up under exactly this kind of random pressure; a test with `valid=ready=1` always would pass
a broken design.

**A SystemVerilog trap this testbench hit while being written:** a variable declared inside a
loop in an `initial` block is *static*. `longint sum = 0;` there runs its initializer once, at
time 0, not on every iteration, so the expected sums silently accumulated across vectors. The fix
(in the file, with a comment) is to declare, then assign. Verilator flags it as `IMPLICITSTATIC`;
read your lint warnings.

## Exercises

1. **Skid buffer.** Make `in_ready` come straight from a register: add a 2-entry buffer at
   the input so the pipeline can absorb one extra beat when the output stalls. The test must
   still pass unchanged, and the no-stall run must stay above 0.95 beats/cycle.
2. **Pipeline the tree.** Register halfway through the tree (after level log2(P)/2). Latency
   goes to 4; throughput must stay at 1. (Lab 6 shows why you'd do this.)
3. Change `PW`/`TW` to be one bit too narrow. Which test catches it, and with what inputs?
4. Why is `in_last` carried down the pipeline alongside the data instead of being computed at
   the accumulator? Try to remove it and see what goes wrong under stalls.
