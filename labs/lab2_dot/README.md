# Lab 2 · Streaming dot product: lanes, trees, pipelines, handshakes

**Goal:** go from 1 MAC/cycle to P MACs/cycle, and learn the two things that every real
datapath has: a **pipeline** and **valid/ready flow control with backpressure**.

```
 in (P pairs/beat) ──► [S1: P multipliers] ──► [S2: adder tree] ──► [S3: accumulate] ──► out (1 int32/vector)
                    valid/ready                                                       valid/ready
```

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

## Concepts

**Lanes.** Each beat carries P (a, b) pairs packed into one wide vector (`in_a[8p +: 8]` is lane
p). P multipliers work in parallel. Throughput is now P MACs/cycle: the knob that lets an
FPGA at 300 MHz compete with a 2 GHz processor.

**Adder tree.** Summing P products in a chain is P-1 adders deep; a balanced tree is log2(P).
At P=16 that's 4 adder delays instead of 15. The tree is written as an `always_comb` that
reduces pairs level by level: the `for` loops are unrolled into P-1 physical adders.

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
