# Lab 4 · SiLU as a lookup table: nonlinear functions in hardware

**Goal:** implement `SiLU(x) = x · sigmoid(x)` (the activation in Llama's SwiGLU MLP) the way
FPGA designs usually do it: precompute every answer and store it in block RAM.

## Run

```bash
./run_sim.sh      # regenerates silu_rom.hex + expected values, then simulates all 256 inputs
./run_impl.sh     # Vivado: did the 256 x 16 ROM become a block RAM, LUTs, or something else?
```

```
wrote silu_rom.hex + build/vectors/silu_expected.hex; vs float SiLU: max err 0.0361, mean 0.0086
256/256 inputs correct, latency 1 cycle
TEST PASSED
```

## Read

[`gen_silu_rom.py`](gen_silu_rom.py) (builds the table and is the golden model), then
[`rtl/silu_lut.sv`](rtl/silu_lut.sv) (34 lines), then [`tb/tb_silu.sv`](tb/tb_silu.sv), which
checks both the values and the one-cycle latency.

## Concepts

**Fixed-point Q formats.** Input `x_q` is int8 in Q3.4: the real value is `x_q / 16`, range
[-8, 7.94] in steps of 1/16. Output is int16 in Q7.8: `y_q / 256`. Choosing these formats *is*
the design: they set range, precision, and table size.

**A ROM is just a memory you never write.** 256 entries × 16 bits = 4 Kb, under a quarter of one
18 Kb block RAM. `$readmemh` loads the contents at elaboration; in an FPGA they become part of
the bitstream.

**Block RAM is synchronous.** Present the address at one edge, get data after the next. Writing
the read inside `always_ff` is what *allows* synthesis to use a block RAM (BRAMs can't do
asynchronous reads). That's why the unit has 1 cycle of latency and `out_valid` is `in_valid`
delayed by a register. Every RAM read in a pipeline costs a stage; designs are planned around
it. Whether the tool actually picks a BRAM is its call: Yosys turns this smooth table into ~50 LUTs
instead (see `extras/opensource_synth`). Check what Vivado chooses with `./run_impl.sh`, and
force a choice with `(* rom_style = "block" *)` or `"distributed"` on the `rom` array.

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
