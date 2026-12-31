# Extra · Open-source synthesis and place & route (Yosys + nextpnr)

*This was Lab 6 in the first, open-source-only version of the course. The main course now does
this in Vivado ([Lab 5](../../labs/lab05_timing/README.md)). It's kept because it runs on any
laptop with `pip install`, and its ECP5 numbers are the reference quoted in Lab 6.*

**Goal:** stop treating the RTL as a program and see it as a circuit. How many DSPs and LUTs
does the GEMV engine become? How fast can it be clocked, and what limits it?

## Run

```bash
pip install yowasp-yosys yowasp-nextpnr-ecp5    # if not done (WebAssembly builds, any OS)
python extras/opensource_synth/run_synth.py           # ~1-2 min; results in build/results.md
python extras/opensource_synth/run_synth.py --quick   # P=16 only
```

## Part A: resources (Yosys → AMD UltraScale+ primitives)

`synth_xilinx -family xcup` maps the engine onto UltraScale+ cells: the family of the VU47P
in AWS F2. Measured:

| P (lanes) | DSP48E2 | LUT | LUTRAM/SRL | FF | CARRY |
|---|---|---|---|---|---|
| 8 | 9 | 300 | 23 | 414 | 30 |
| 16 | 17 | 473 | 28 | 607 | 30 |
| 32 | 33 | 817 | 37 | 992 | 31 |
| 64 | 65 | 1541 | 55 | 1761 | 31 |

P=16 with `-nodsp` (multipliers built from LUTs): **0 DSP, 2,120 LUT**, 607 FF, 89 CARRY.

How to read it:

- **DSPs = P + 1.** One DSP per int4×int8 lane, plus one for the group-scale multiply (S4).
  A DSP48E2 has a 27×18 multiplier; we use 4×8 of it, leaving ~93% of the multiplier array
  idle.
- **LUT multipliers cost ~100 LUTs per lane** ((2,120 − 473) / 16 ≈ 103). Real designs pick per
  lane: DSPs while they last, LUTs after, and tricks like packing two int4×int8 products into
  one DSP multiply (the sum of shifted operands trick).
- **LUTs grow ~linearly with P** (adder tree + pipeline registers), the act buffer lives in
  LUTRAM (`RAM32M16`), and the control logic (counters, flags) is a constant ~100 LUTs.
- **Scale it up.** To consume AWS F2's 460 GiB/s at 300 MHz you need P ≈ 3,300 lanes:
  ~3,300 DSPs of the VU47P's 9,024. For a V80 at 820 GB/s, P ≈ 5,500: within its 10,848 DSPs.
  The DSP budget is fine. The hard parts at that scale are elsewhere: routing 5,500 lanes'
  worth of adder tree, keeping every HBM channel busy, and timing closure (Part B).

*Caveat:* Yosys is an estimate, and Vivado maps this engine differently. Measured with Vivado
2025.2 on a KU5P (Lab 6): 1 DSP at every P, because the lane multipliers go into LUTs, and
414 / 743 / 1,395 / 2,707 LUTs for P = 8 / 16 / 32 / 64, about 41 LUTs per lane instead of the
~100 that `-nodsp` suggests here. Only place & route gives real timing for an AMD part.

## Part B: real timing (Yosys + nextpnr → Lattice ECP5-85K)

AMD timing needs Vivado, so we place and route on the most capable FPGA with an open-source
back end. [`rtl/timing_harness.sv`](rtl/timing_harness.sv) wraps the engine so it fits the
package's pins (an LFSR drives the inputs and an XOR-reduce collects the outputs: a standard
trick for measuring a core's Fmax in isolation).

| REG_PROD | Fmax (MHz) | critical path |
|---|---|---|
| 0 | **58.9** | act register → MULT18X18D → adder tree → `s2_sum` |
| 1 | **98.2** | product register → adder tree → `s2_sum` |

With `REG_PROD=0`, one clock period has to fit a hard multiplier (~3.9 ns on ECP5) **and** a
4-level adder tree with carry chains **and** the routing between them. One register stage
between them (`REG_PROD=1`, +211 flip-flops, +1 cycle latency, same throughput) gives a
**+67% clock**, and since throughput is 1 beat/cycle either way, +67% tokens/s. Lab 3's
tests pass for both variants: same function, different timing.

Read the critical path in `build/ecp5_P16_rp1_pnr.log` (search "Critical path report"). It now
starts at `prod_t` and goes through the tree. That's your next target (exercise 1).

ECP5 is a low-cost 40 nm-class part; the same RTL on UltraScale+ or Versal will clock several
times faster. Absolute numbers transfer poorly; *what limits the clock* transfers well.

## Things you'll see in the logs

- `Replacing memory \t with list of registers`: Yosys is telling you the adder-tree scratch
  array `t` became plain wires, which is what we want. Harmless.
- `FAIL at 200.00 MHz`: nextpnr was asked for 200 MHz to make it try hard; the reported Fmax
  is what it achieved. `--timing-allow-fail` lets the flow finish anyway.

## Exercises

1. **Pipeline the adder tree.** Register after the first two levels. Re-run: where does the
   critical path move now? Keep going until the multiplier itself is the critical path:
   that's the ceiling for this architecture on this device.
2. **Sweep P on ECP5** (edit `ecp5_fmax(16, rp)` in `run_synth.py`). The ECP5-85K has 156
   MULT18X18D. What happens at P = 128? At what P does Fmax start dropping, and why (routing)?
3. **Synthesize Lab 4's `silu_lut`** for xcup (copy the `.ys` pattern from `run_synth.py`).
   The "ROM" comes out as ~50 LUTs + 13 flip-flops, not a block RAM: the table is a constant,
   smooth function, so Yosys minimized it into logic. Fill the table with random values
   instead and re-run. What changes, and why? (Vivado lets you force the choice with
   `(* rom_style = "block" *)` on the array.)
4. **Two int4 multiplies per DSP.** Pack `(w0 << 18) + w1` into one DSP input and multiply by
   x: the two products come out in separate bit fields (watch the sign handling!). Halve the
   DSP count; check bit-exactness with Lab 3's tests.
