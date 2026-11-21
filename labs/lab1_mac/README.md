# Lab 1 · MAC: the atom of every matmul

**Goal:** build an INT8 multiply-accumulate unit and get signed arithmetic and bit widths
exactly right. Every matrix engine, from a TPU to Lab 5's accelerator, is thousands of these.

```
acc <- (clear ? 0 : acc) + a * b         one per cycle, when in_valid
```

## Run

```bash
./run_sim.sh       # 50 random dot products + a worst-case run
./run_impl.sh      # Vivado: how is the MAC mapped? look for DSP48E2 in build/impl/mac_int8/util.rpt
```

```
50 random dot products + worst case match
TEST PASSED
```

## Read

[`rtl/mac_int8.sv`](rtl/mac_int8.sv), then [`tb/tb_mac.sv`](tb/tb_mac.sv). The testbench
streams two random int8 vectors (lengths 1–300, with 20% idle cycles where `in_valid=0`) and
computes the expected dot product with ordinary SystemVerilog `longint` arithmetic.

## Concepts

**Bit growth.** The extreme product is `-128 × -128 = +16384`, which needs 16 signed bits
(15 bits only reach +16383). Summing N products needs `16 + ceil(log2 N)` bits, so a 32-bit
accumulator is safe for 2³¹ / 2¹⁴ = 131,072 worst-case terms. In Lab 3, int4 × int8 products
need 12 bits, group sums 24, and the scaled row sum 48.

**Signedness.** `a * b` is signed only because *both* `a` and `b` are declared `signed`. The
explicit sign extension `{{16{prod[15]}}, prod}` copies the sign bit into the upper 16 bits.

**This is a DSP slice.** An AMD DSP48E2 is literally "multiplier + adder + 48-bit accumulator
register + clear/load control", so this whole module *could* live in one DSP. What a tool
actually does is another matter: the open-source Yosys puts the multiply in one DSP48E2 but builds
the accumulator in fabric (32 LUTs + 32 flip-flops + 8 carry blocks). Tools don't always find the
best mapping, which is why performance-critical designs sometimes instantiate DSP primitives
directly. Check what Vivado does with `./run_impl.sh` (exercise 5).

**`clear` without a bubble.** `clear` arrives *with* the first element of a new vector, so a new
dot product starts in the same cycle the old one would have continued, and no cycle is wasted.
Small control choices like this are the difference between 90% and 99% utilization later.

## Exercises

1. **Break it on purpose.** Change the sign extension to zero extension:
   `assign prod_ext = {16'b0, prod};`. Run the test. The random dot products fail. Would the
   worst-case run alone have caught it? (Hint: what is the sign of `-128 × -128`?)
2. Add **saturation**: if the true sum would exceed int32, clamp to `2³¹-1` / `-2³¹` instead of
   wrapping. You'll need one extra bit of accumulator to detect overflow. Add a test that
   overflows on purpose.
3. With a **16-bit accumulator**, what's the longest vector of worst-case values you can sum
   safely? Prove it with a test that passes at length L and fails at L+1.
4. Make it a **2-stage pipeline** (register the product, then accumulate). What changes in the
   testbench timing? (This is exactly what Lab 2 does for P lanes.)
5. **Synthesize it.** `./run_impl.sh`, then open `build/impl/mac_int8/util.rpt` and
   `util_hier.rpt`. How many DSP48E2s, LUTs, flip-flops? Did Vivado absorb the 32-bit
   accumulator into the DSP (its 48-bit P register) or build it in fabric? Then remove the
   `clear` mux (always accumulate) and run again. Does the mapping change?
