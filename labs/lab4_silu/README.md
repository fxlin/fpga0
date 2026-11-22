# Lab 4 · SiLU as a lookup table: nonlinear functions in hardware

**Goal:** implement `SiLU(x) = x · sigmoid(x)` (the activation in Llama's SwiGLU MLP) the way
FPGA designs usually do it: precompute every answer and store it in block RAM.

## Run

```bash
./run_sim.sh                # regenerates silu_rom.hex + expected values, then simulates all 256
                            #   inputs through silu_lut and the 16-lane silu_bank
./run_impl.sh               # Vivado: did the 256 x 16 ROM become a block RAM, LUTs, or something else?
TOP=silu_bank ./run_impl.sh # the 16-lane bank: how many block RAMs for 16 copies? (P=8 etc. to sweep)
```

```
wrote silu_rom.hex + build/vectors/silu_expected.hex; vs float SiLU: max err 0.0361, mean 0.0086
256/256 inputs correct on silu_lut and all 16 bank lanes, latency 1 cycle
TEST PASSED
```

## Read

[`gen_silu_rom.py`](gen_silu_rom.py) (builds the table and is the golden model), then
[`rtl/silu_lut.sv`](rtl/silu_lut.sv) (two modules: the unit, then a 16-lane bank that
instantiates it), then [`tb/tb_silu.sv`](tb/tb_silu.sv), which checks the values, the one-cycle
latency, and every bank lane.

## Concepts

**Fixed-point Q formats.** A Q format is a fixed-point convention: an ordinary integer that
everyone agrees to read with a binary point at a fixed position. **Qm.n** = sign bit + m integer
bits + n fraction bits; the stored integer is the real value premultiplied by 2^n, so

> real value = stored integer / 2^n

The input here is int8 in Q3.4. Same 8 bits as any int8, but the binary point sits 4 places up,
so every bit weight is divided by 2^4 = 16:

```
bit:      7    6    5    4  .  3    2    1    0
weight:  -8    4    2    1  .  1/2  1/4  1/8  1/16
```

Range [-128/16, +127/16] = [-8, +7.9375] in steps of 1/16. Example: `0x18` = `0001.1000` =
1 + 1/2 = 1.5 (= 24/16); `-16` = `1111.0000` = -1.0. The output is int16 in Q7.8: `y_q / 256`,
wider range and 1/256 steps for SiLU's output.

The hardware never sees the point — it computes on plain integers, and you track the format by
hand: adding two Q3.4 values gives Q3.4 (points align); multiplying Qa.b × Qc.d gives
Q(a+c).(b+d) — fraction bits add, like tracking exponents. Compare Lab 3,
where scales are *runtime data* riding on the stream: a Q format is the same quantization idea
with the scale frozen to a compile-time power of two, which is exactly what makes rescaling a
free bit shift instead of a multiply.

Choosing these formats *is* the design: 8 input bits ⇒ a 256-entry table indexed by the raw
byte; 3 integer bits ⇒ the table covers [-8, +8), enough because SiLU is near-linear or
saturated outside; 4 fraction bits ⇒ 1/16 resolution. Exercise 3 widens the input to Q3.8 and
the table grows 16×. Range, precision, and memory are one decision.

**A ROM is just a memory you never write.** 256 entries × 16 bits = 4 Kb, under a quarter of one
18 Kb block RAM. `$readmemh` loads the contents at elaboration; in an FPGA they become part of
the bitstream.

**Block RAM is synchronous.** Present the address at one edge, get data after the next. Writing
the read inside `always_ff` is what *allows* synthesis to use a block RAM (BRAMs can't do
asynchronous reads). That's why the unit has 1 cycle of latency and `out_valid` is `in_valid`
delayed by a register. Every RAM read in a pipeline costs a stage; designs are planned around
it ([docs/05](../../docs/05-fpga-memory.md) covers the memory blocks in full). Whether the tool
actually picks a BRAM is its call. Vivado 2025.2 does (`./run_impl.sh`, KU5P):
**one RAMB18E2, 1 LUT, 1 FF**, the flip-flop being `out_valid`. Yosys turns the same smooth table
into ~50 LUTs instead (see `extras/opensource_synth`). Force either choice with
`(* rom_style = "block" *)` or `"distributed"` on the `rom` array.

The `RESULT` line says `WNS=n/a Fmax=n/a` for this module. That is correct, not a failure: the
address comes straight from an input port and the data goes straight to an output port, so there
is no register-to-register path for the clock constraint to check. The block's speed only shows
once it sits between registers in a larger design.

**Replication by instantiation.** `module silu_lut` is a blueprint; hardware exists only where
something *instantiates* it, and each instantiation is its own physical copy — there are no
"calls". `silu_bank` (same file) stamps out P = 16 copies with a generate-for, turning one
lookup per cycle into 16: parallelism on an FPGA *is* instance count, paid for in resources.
Lab 2 scaled *within* a module (unrolled `always_comb` loops over lanes); this scales *across*
modules. The hardware is equivalent — instantiation adds a reusable interface around each copy.

The measured cost is where it gets interesting (`TOP=silu_bank ./run_impl.sh`, KU5P, Vivado
2025.2): the naive prediction is 16 RAMB18s and 16 `out_valid` flip-flops, but the report says
**8 RAMB18E2, 1 LUT, 1 FF**. Two optimizations, both worth knowing:

- **Dual-port packing.** Every RAMB18 has two independent ports, and the 16 ROMs hold identical
  bits, so Vivado serves two lanes from each physical block — 8 primitives × 2 ports = 16
  lookups per cycle. The replicate-vs-share trade-off exists, but here the tool took the shared
  option for you.
- **Equivalent-register removal.** All 16 `out_valid` registers compute the same function of
  the same inputs, so synthesis keeps one and rewires the rest to it.

Write the natural RTL, then read the utilization report to learn what was actually built — the
same lesson as Lab 2's adder tree, with the opposite sign: there the tool quietly made the
design worse, here it quietly made it smaller.

**The signed-index trap.** `rom[x_q]` with a *signed* `x_q` would turn -1 into an out-of-range
index. `rom[x_q[7:0]]` uses the raw bits (a part-select is always unsigned), so entry 255 holds
SiLU(-1/16). Two's complement makes this mapping free.

**Where the error comes from.** The ROM entries are exact (rounded once, max error ½ LSB =
0.002). The measured max error of 0.036 is almost all **input quantization**: SiLU's slope
reaches ~1.1 (near x = 2.4), and the input grid step is 1/16, so rounding the input costs up to
~1.1 × 1/32 ≈ 0.034. If that matters, you widen the input, not the output. Error analysis tells you which.

## How this generalizes

| Function | Where in an LLM | Typical hardware |
|---|---|---|
| SiLU / GELU | MLP | LUT like this, or piecewise-linear segments |
| exp | softmax | LUT on the fractional part × shift for the integer part (`2^x` split) |
| 1/√x | RMSNorm | small LUT for a seed + 1-2 Newton iterations (2 multiplies each) |
| 1/x | softmax normalization | same Newton trick |
| RoPE sin/cos | attention | ROM indexed by position × frequency, or precomputed per position |

## Exercises

1. **exp for softmax.** In online softmax you compute `exp(s - max)` with `s - max ≤ 0`. Build
   an `exp_lut` for inputs in Q3.4 ∈ [-8, 0] and outputs in Q0.16 (unsigned). What fraction of the table
   rounds to 0? What does that tell you about the useful input range?
2. **Piecewise-linear SiLU.** Replace the 256-entry table with 16 segments (slope + intercept
   per segment, one multiply + one add). Compare max error and resources (`common/run_impl.sh`
   implements any module out of context).
3. **Wider input.** Make the input Q3.8 (12-bit index: 4K entries × 16 bits = 64 Kb, two 36 Kb
   block RAMs). How much does the max error drop?
4. **RMSNorm.** Sketch the datapath for `x / sqrt(mean(x²) + eps) * g`: which parts are a
   reduction over the vector (like Lab 2), which are once per vector (the 1/√), and which are
   per element?
5. **Break the sharing.** `TOP=silu_bank P=8 ./run_impl.sh` (and P=4, P=32): confirm RAMB18 =
   P/2 and FF = 1 throughout. Then give each lane its own `in_valid` (make it a `[P-1:0]` bus):
   which of the two optimizations survives, and what does the FF count become? Predict before
   running.
