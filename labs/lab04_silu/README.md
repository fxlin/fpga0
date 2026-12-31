# Lab 04 · SiLU as a lookup table: nonlinear functions in hardware

**Goal:** implement `SiLU(x) = x · sigmoid(x)` (the activation in Llama's SwiGLU MLP) the way FPGA
designs handle nonlinearities — by precomputing every output into a Block RAM lookup table — and
scale it to 16 parallel lanes by instantiating hardware copies.

## Overall design

```
  silu_lut (1 lane, 1-cycle latency):
    x_q (int8, Q3.4) ──► [ 256 × 16-bit ROM (BRAM) ] ──► y_q (int16, Q7.8)
    in_valid         ──► [         1-cycle FF       ] ──► out_valid

  silu_bank (P = 16 lanes):
    x_bus[127:0] ──► generate-for: 16 × silu_lut ──► y_bus[255:0]
```

With an 8-bit input there are only 256 possible inputs, so `gen_silu_rom.py` precomputes all 256
answers offline into `silu_rom.hex` (`256 × 16 = 4 Kb`, under a quarter of one 18 Kb Block RAM).
`silu_lut` performs one registered table lookup per cycle (`lut` here means an *algorithmic lookup
table*, physically stored in Block RAM rather than fabric `LUT6` logic cells); `silu_bank` stamps
out `P=16` copies with a `generate-for` loop for 16 parallel lookups per cycle.

## Fixed-point Q formats

A **Q format (`Qm.n`)** is an ordinary signed integer interpreted with a fixed binary point:
1 sign bit, `m` integer bits, and `n` fraction bits, representing `stored_integer / 2^n`.

`silu_lut` takes `int8` in **Q3.4** (`x_q / 16`):

```text
bit:      7    6    5    4  .  3    2    1    0
weight:  -8    4    2    1  .  1/2  1/4  1/8  1/16
```

Range is `[-8, +7.9375]` in steps of `1/16` (for example, `0x18 = 0001.1000 = 1.5`,
`-16 = 1111.0000 = -1.0`). The output is `int16` in **Q7.8** (`y_q / 256`), giving wider dynamic
range and `1/256` resolution.

SystemVerilog has no built-in fixed-point type — hardware operates on plain integers, so **tracking
and aligning the binary point is entirely the RTL code's responsibility** (unlike Vitis HLS C++
`ap_fixed<W, I>`, which tracks it for you): adding `Q3.4` to `Q7.8` requires an explicit left shift
by 4 first (`{x, 4'b0}`), and multiplying `Qa.b × Qc.d` produces `Q(a+c).(b+d)` that you shift
right (`>>>`) to rescale. Inside `silu_lut`, no shift is needed only because `gen_silu_rom.py`
bakes the `Q3.4 → Q7.8` conversion into `silu_rom.hex` offline; downstream logic must still treat
`y_q` as `Q7.8`. Compared to Lab 3's runtime group scales, a Q format freezes the scale to a
compile-time power of two so rescaling is a free bit shift.

**Range, precision, and memory are one decision.** Choosing Q3.4 fixes the table at 256 entries
covering `[-8, +8)` (where SiLU curves; outside that range it is nearly linear or zero). The
measured max error of `0.036` comes almost entirely from **input quantization**, not ROM rounding (i.e. ROM output quantization...):
SiLU's peak slope is ~1.1 (near $x = 2.4$), so rounding the input to a `1/16` grid costs up to
$1.1 \times \frac{1}{32} \approx 0.034$, versus just `0.002` ($\frac{1}{2}$ LSB) from Q7.8 output
rounding. Improving accuracy means widening the input index, not the output bits.

## Synchronous ROMs in Block RAM

- **A ROM is a memory you never write.** `$readmemh(ROM_FILE, rom)` initializes the array at
  elaboration; on an FPGA those bits are baked straight into the bitstream.
- **Block RAM reads are synchronous.** Present an address before one clock edge and read the data
  after the next. Putting the lookup inside `always_ff` is what allows Vivado to infer a hard
  `RAMB18E2` instead of fabric LUTs (see [docs/02-fpga-memory.md](../../docs/02-fpga-memory.md)) (fxl: fabric LUT is combinational, async);
  every BRAM read therefore adds 1 cycle of pipeline latency (`out_valid <= in_valid`). You can
  override the tool's choice with `(* rom_style = "block" *)` or `"distributed"`.

- **The signed-index trap.** Indexing `rom[x_q]` with a signed `x_q` turns negative inputs like
  `-1` into an out-of-range index. Using a part-select `rom[x_q[7:0]]` is always unsigned and maps
  the raw two's-complement byte directly (`-1/16` lands at entry `255`) at zero hardware cost.

## Replication by instantiation — and synthesis sharing

`module silu_lut` is a blueprint; hardware exists only where something instantiates it, and every
instantiation is a physical copy. Lab 2 scaled *within* one module (unrolled `always_comb` loops);
`silu_bank` scales *across* modules via `generate-for`.

Naively, 16 instances of `silu_lut` should cost 16 `RAMB18E2`s and 16 `out_valid` flip-flops.
Synthesis actually builds **8 `RAMB18E2`s and 1 flip-flop** via two optimizations:

- **Dual-port packing:** every `RAMB18E2` has two independent read ports (Port A and Port B) that
  read simultaneously on the same clock edge with zero contention or stalls, and all 16 ROMs hold
  identical contents, so Vivado serves two lanes out of each physical RAM block (`8 × 2 = 16`
  lookups/cycle, no waiting).
- **Equivalent-register removal:** all 16 `out_valid` registers compute the exact same function of
  the same inputs, so Vivado keeps one flip-flop and shares it.

This is the flip side of Lab 2's adder-tree story: there the tool quietly made the circuit worse,
here it quietly cut memory usage in half. Either way, reading the utilization report is the only
way to know what was actually built.

## How this generalizes to other LLM nonlinearities

| Function | Where in an LLM | Typical FPGA hardware |
|---|---|---|
| SiLU / GELU | MLP | BRAM lookup table like this, or piecewise-linear segments |
| `exp` | Softmax | Lookup table on fractional part × shift for integer part (`2^x` split) |
| `1/√x` | RMSNorm | Small seed ROM + 1–2 Newton-Raphson iterations |
| `1/x` | Softmax normalization | Seed ROM + Newton-Raphson |
| RoPE `sin`/`cos` | Attention | Precomputed ROM indexed by position × frequency |

## Code map

| File | Role |
|---|---|
| [`gen_silu_rom.py`](gen_silu_rom.py) | Generates `silu_rom.hex` and expected values; golden float-vs-fixed error check |
| [`rtl/silu_lut.sv`](rtl/silu_lut.sv) | Single-lane `silu_lut` ROM module and 16-lane `silu_bank` wrapper |
| [`tb/tb_silu.sv`](tb/tb_silu.sv) | Exhaustive test of all 256 inputs on `silu_lut` and all 16 `silu_bank` lanes + 1-cycle latency |
| [`test_silu.py`](test_silu.py) | Optional cocotb (Python/numpy) mirror of the testbench |

---

## How to run

```bash
./run_sim.sh                 # regenerates silu_rom.hex + expected values, tests all 256 inputs
./run_impl.sh                # Vivado OOC synth + P&R of single-lane silu_lut
TOP=silu_bank ./run_impl.sh  # Vivado OOC synth + P&R of 16-lane silu_bank (P=8, etc. to sweep)
pytest labs/lab04_silu        # optional cocotb test (from repo root)
```

## Results

Expected simulation output:

```text
wrote silu_rom.hex + build/vectors/silu_expected.hex; vs float SiLU: max err 0.0361, mean 0.0086
256/256 inputs correct on silu_lut and all 16 bank lanes, latency 1 cycle
TEST PASSED
```

Measured out-of-context implementation on the KU5P (Vivado 2025.2, 4.0 ns target):

| Module | RAMB18E2 | LUT | FF | WNS | Notes |
|---|---:|---:|---:|---:|---|
| `silu_lut` (1 lane) | 1 | 1 | 1 | `n/a` | 1 FF = `out_valid`; no reg-to-reg path in OOC |
| `silu_bank` (`P=16`) | 8 | 1 | 1 | `n/a` | Dual-port BRAM packing (`P/2`) + equivalent-FF merging |

`WNS=n/a` is expected here, not a failure: the address arrives directly from an input port and the
data leaves directly through an output port, so there is no internal register-to-register path for
static timing to measure until the module sits inside a larger pipeline. (For contrast, Yosys in
`extras/opensource_synth` maps the single-lane table to ~50 LUTs instead of a BRAM.)
