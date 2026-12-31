# Lab 01 · MAC: the atom of every matmul

**Goal:** build an INT8 multiply-accumulate (MAC) unit — the arithmetic atom inside every matrix
engine — and get signed arithmetic, bit growth, and FPGA DSP inference right.

## Overall design

```
               a (int8) ──┐
                          ├─► [ × ] ─► prod (int16) ─► sign-extend ─► prod_ext (int32)
               b (int8) ──┘                                                 │
                                                                            ▼
                                            clear ? 0 : acc ───────────► [ + ]
                                                   ▲                        │
                                                   │     ┌───────────┐      │
                                                   └─────┤ acc (FF)  │◄─────┘  (when in_valid)
                                                         └─────┬─────┘
                                                               ▼
                                                           acc (int32)
```

On every rising clock edge where `in_valid` is high, `mac_int8` updates its 32-bit signed
accumulator:

```text
acc <- (clear ? 0 : acc) + a * b
```

**Bubble-free `clear`.** Rather than taking a separate idle cycle to zero `acc`, `clear` arrives
*together with* the first `(a, b)` pair of a new dot product. The mux (`base = clear ? 32'sd0 : acc`)
substitutes `0` into the adder input, so a new dot product starts in the exact cycle the previous
one finishes with zero wasted cycles. Small control choices like this are the difference between
90% and 99% utilization in larger streaming pipelines.

## Signed arithmetic and bit growth

**Bit growth.** Multiplying two 8-bit signed integers has an asymmetric extreme:
`-128 × -128 = +16,384`, which requires **16 signed bits** (15 signed bits top out at `+16,383`).
Summing $N$ such products requires $16 + \lceil \log_2 N \rceil$ bits to guarantee no overflow. A
32-bit signed accumulator therefore holds up to $2^{31} / 2^{14} = 131{,}072$ worst-case terms
safely. Every datapath in this course sizes its widths the same way — in Lab 3, `int4 × int8`
products need 12 bits, group sums need 24 bits, and the scaled row sum needs 48 bits.

**Verilog signedness.** In SystemVerilog, an expression is signed *only* when every operand is
signed; mixing in a single unsigned vector silently turns the operation unsigned. `mac_int8`
declares `a`, `b`, `prod`, `prod_ext`, `base`, and `acc` explicitly `signed`, and widens `prod` to
32 bits with an explicit sign extension (`{{16{prod[15]}}, prod}`) that replicates the sign bit
`prod[15]` into the upper 16 bits.

## DSP slices vs. LUT fabric

An AMD UltraScale+ **DSP48E2** slice is a hard silicon block containing a `27 × 18` signed
multiplier, an adder, a 48-bit accumulator register, and clear/load muxes — almost a 1-to-1 match
for `mac_int8`.

Yet what the synthesizer *actually* maps to depends on its cost heuristics. By default, Vivado
treats an `8 × 8` multiply as too small to justify spending a `27 × 18` DSP slice and builds both
the multiplier and the 32-bit accumulator out of LUTs and carry chains (`CARRY8`). Only when
instructed explicitly with `(* use_dsp = "yes" *)` does it pack the entire module — accumulator
register included — into a single DSP48E2 with zero LUTs and zero fabric flip-flops.

Tools do not always pick the mapping you expect; checking utilization reports after synthesis is
mandatory in performance-critical RTL (a lesson that returns with bigger consequences in Labs 2, 4,
and 6).

## Code map

| File | Role |
|---|---|
| [`rtl/mac_int8.sv`](rtl/mac_int8.sv) | INT8 signed MAC with bubble-free `clear` and 32-bit accumulator |
| [`tb/tb_mac.sv`](tb/tb_mac.sv) | Streams 50 random dot products (lengths 1–300, 20% bubbles) + worst-case run against `longint` golden math |
| [`test_mac.py`](test_mac.py) | Optional cocotb (Python/numpy) mirror of the testbench |

---

## How to run

```bash
./run_sim.sh                 # 50 random dot products + worst-case corner run
./run_impl.sh                # Vivado OOC synthesis + P&R (default U55C, 4.0 ns)
pytest labs/lab01_mac         # optional cocotb test (from repo root)
```

After `./run_impl.sh`, inspect `build/impl/mac_int8/util.rpt` and `util_hier.rpt` to see whether
the multiplier and accumulator landed in LUTs/CARRY8 or in a `DSP48E2`. Adding
`(* use_dsp = "yes" *)` in front of `module mac_int8` reproduces the second row of the table below.

## Results

Expected simulation output:

```text
50 random dot products + worst case match
TEST PASSED
```

Measured resource mapping on the KU5P at a 4.0 ns target (Vivado 2025.2, with Yosys estimate for
comparison):

| Tool / setting | DSP48E2 | LUT | FF | CARRY8 | WNS |
|---|---:|---:|---:|---:|---:|
| Vivado, default (`./run_impl.sh`) | 0 | 93 | 32 | 12 | +3.153 ns |
| Vivado, `(* use_dsp = "yes" *)` on `mac_int8` | 1 | 0 | 0 | 0 | +3.173 ns |
| Yosys (`synth_xilinx`, estimate) | 1 | 32 | 32 | 8 | not measured |
