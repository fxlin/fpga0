# Lab 6 · Timing closure in Vivado: what limits the clock, and what scaling costs

**Goal:** read Vivado's timing and utilization reports fluently, see pipelining move the
critical path, and measure how the GEMV engine's cost grows with the number of lanes. This is
the part of FPGA work that simulation can't tell you anything about.

## Run

```bash
./run_sweep.sh                                # KU5P, 400 MHz target: REG_PROD 0 vs 1, then P = 8/32/64
PART=xcvu47p-fsvh2892-2-e ./run_sweep.sh      # on the AWS FPGA Developer AMI: F2's VU47P
PERIOD=2.0 ./run_sweep.sh                     # tighter target (500 MHz)
```

Each run is an out-of-context implementation (`common/vivado/impl_ooc.tcl`): synthesis, opt,
place, physical optimization, route. Expect a few minutes per run on these small designs. The
script collects one `RESULT` line per run into `build/results.md`. Measured with Vivado 2025.2 on
the KU5P at the default 2.5 ns target (2026-11-21); compare with your own run:

| run | WNS (ns) | Fmax est. | LUT | FF | DSP | logic levels | critical path starts at |
|---|---|---|---|---|---|---|---|
| P=16, REG_PROD=0 | −1.121 | 276 MHz | 782 | 332 | 1 | 15 | `s1_x_reg` (into the multiplier) |
| P=16, REG_PROD=1 | −0.143 | 378 MHz | 743 | 528 | 1 | 11 | `prod_t_reg` (into the adder tree) |
| P=8 | +0.297 | 454 MHz | 414 | 335 | 1 | 7 | `prod_t_reg` |
| P=32 | −0.440 | 340 MHz | 1,395 | 937 | 1 | 12 | `prod_t_reg` |
| P=64 | −1.471 | 252 MHz | 2,707 | 1,686 | 1 | 14 | `prod_t_reg` |

Only P=8 meets 400 MHz; the target is deliberately tight so that the reports have something to
show. The product register bought 276 → 378 MHz for 196 flip-flops, and moved the critical path
from "activation register through multiplier and adder tree" to "product register through adder
tree". Every critical path ends at `s2_sum_reg`, the register after the tree.

The Fmax column depends on the target, because Vivado stops optimizing once timing is met. The same
P=16, REG_PROD=1 engine reports 320 MHz at a 4 ns target (WNS +0.876 ns), and P=64 reports
239 MHz there (WNS −0.189 ns): on the KU5P, P=64 narrowly misses F2's 250 MHz clock.

For reference, the open-source flow on a slow Lattice ECP5 (`extras/opensource_synth`) measured
**58.9 MHz → 98.2 MHz** for REG_PROD 0 → 1, with the same move of the critical path. UltraScale+
is a much faster family, so the absolute numbers are several times higher. *What* limits the clock
is what transfers.

### The first run of this sweep was three times slower

Before `(* use_dsp = "no" *)` was added to the lane products in `gemv_w4a8.sv`, the same sweep
gave this (REG_PROD=1, 2.5 ns target):

| P | Fmax est. | logic levels on the critical path |
|---|---|---|
| 8 | 316 MHz | not recorded |
| 16 | 170 MHz | 31 (16 CARRY8 + 15 LUT2; counted in the 4 ns run) |
| 32 | 85 MHz | not recorded |
| 64 | 42 MHz | 128 (65 CARRY8 + 63 LUT2) |

Fmax halving each time P doubles means the path grows linearly with P, and the logic levels
confirm it: P−1 adders in a row, where a balanced tree has log2(P) levels. Simulation was
bit-exact throughout, so no testbench could have caught it. The cause is Vivado's DSP inference:
it reads "products feeding an adder tree" as a multiply-accumulate cascade (the way DSP slices
chain), then finds a 4×8 multiply too small for a DSP and builds the cascade from LUTs anyway.
Things that did **not** fix it: rewriting the tree with explicit levels or `generate` loops,
`-directive PerformanceOptimized`, `-max_dsp 0`, and giving synthesis the clock constraint.
Forcing DSPs with `use_dsp = "yes"` was worse (22 DSPs, 94 MHz, 15 DSP adders in series).
Remove the attribute and rerun to see it yourself.

## Reading the reports

All in `build/impl/<run>/`.

**`timing_summary.rpt`**: start at the "Design Timing Summary" table.
- **WNS** (worst negative slack, setup): the margin of the slowest register-to-register path.
  Positive = every path meets the target period. Negative = the design fails at that clock.
- **TNS**: the sum of all negative slacks. A small TNS with a negative WNS means a few bad paths
  (fixable locally); a huge TNS means a structural problem.
- **WHS / THS**: hold timing (data arriving *too early*). Rarely an issue in OOC runs, but a
  hold failure is a real failure, so read it.
- Our script's estimate: **Fmax ≈ 1 / (period − WNS)**. Good to within the noise of a single run.
  Real closure means running at your target period and getting WNS ≥ 0.

**`critical_paths.rpt`**: the worst five paths, cell by cell.
- *Source* / *Destination*: the two registers the path runs between. Map them back to RTL
  names (`u_gemv/s2_sum_reg[...]`, `prod_t_reg[...]`).
- *Data Path Delay* = *logic* + *route*. Mostly logic: too much work in one cycle, so pipeline.
  Mostly route: the cells are far apart, from congestion, high fan-out or a bad floorplan.
- *Logic Levels*: how many LUTs/CARRYs/DSPs the signal passes. A 4-level adder tree after a
  multiplier is a lot for 400 MHz.

**`util.rpt` / `util_hier.rpt`**: LUTs (logic vs memory), registers, CARRY8, DSPs, block RAM,
broken down by module in the hierarchical version.

## What to look for

1. **REG_PROD=0 vs 1.** Same function (Lab 3's testbench passes both), one extra pipeline stage.
   Where does the critical path start and end in each? How many flip-flops did the register cost,
   and how much clock did it buy?
2. **DSP mapping.** Vivado builds every 4×8-bit lane multiply from LUTs; putting each in its own
   DSP48E2 (a 27×18 multiplier) would leave ~93% of it idle. The single DSP is the 24×16-bit
   scale multiply with the row accumulator. Find it in `util_hier.rpt`, then try
   `SYNTH_OPTS="-max_dsp 0" ./run_sweep.sh` to push that one into LUTs too and compare LUT count
   and Fmax.
3. **Scaling with P.** DSPs stay at 1. LUTs and FFs grow with the lanes, the adder tree and the
   pipeline registers: about 41 LUTs and 24 FFs per lane between P=8 and P=64. Fmax falls as P
   grows because the tree gets one level deeper every time P doubles and the lanes spread out
   (routing is 61% of the P=64 critical path).
4. **The real target.** On F2 the shell gives you `clk_main_a0` at 250 MHz (4 ns). With
   `PART=xcvu47p-fsvh2892-2-e PERIOD=4.0`, how much margin does P=64 have? To keep up with HBM you'd
   need thousands of lanes (see [docs/03](../../docs/03-llm-on-fpga-math.md)). Extrapolate:
   which resource runs out first, and what would the adder tree's depth be?

## Exercises

1. **Pipeline the adder tree.** Register halfway through the tree in `gemv_w4a8.sv` (one more
   stage, like `REG_PROD`). Re-run Lab 3's testbench (it must still pass, since only latency
   changed) and then this sweep. Where does the critical path go next? Keep going until the
   DSP itself is the limit: that's the ceiling for this architecture on this device.
2. **Retiming.** Vivado synthesis can move registers across logic automatically. Check the
   option name in your version (`synth_design -help` in the Vivado Tcl shell, look for
   "retiming"), pass it via `SYNTH_OPTS`, and compare against your hand-pipelined version.
3. **Fail on purpose.** Run with `PERIOD=1.5`. Read the failing path: is it logic or routing?
   What would you change in the RTL?
4. **Two multiplies per DSP.** Pack two int4 weights into one DSP operand,
   `(w0 << 18) + w1`, multiply by x, and recover both products from separate bit fields (watch
   the sign handling!). Halve the DSP count, keep Lab 3's testbench passing, and compare timing.
