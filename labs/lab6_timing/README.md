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
script collects one `RESULT` line per run into `build/results.md`. Fill in your own table:

| run | WNS (ns) | Fmax est. | LUT | FF | DSP | critical path starts at |
|---|---|---|---|---|---|---|
| P=16, REG_PROD=0 | | | | | | |
| P=16, REG_PROD=1 | | | | | | |
| P=8 | | | | | | |
| P=32 | | | | | | |
| P=64 | | | | | | |

For reference, the open-source flow on a slow Lattice ECP5 (`extras/opensource_synth`) measured
**58.9 MHz → 98.2 MHz** for REG_PROD 0 → 1, with the critical path moving from "multiplier into
adder tree" to "product register through adder tree". UltraScale+ is a much faster family, so your
absolute numbers will be several times higher. *What* limits the clock is what transfers.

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
2. **DSP mapping.** Did Vivado put each 4×8-bit multiply in its own DSP48E2 (a 27×18 multiplier,
   ~93% idle), or build some in LUTs? Try `SYNTH_OPTS="-max_dsp 0" ./run_sweep.sh` to force LUT
   multipliers and compare LUT count and Fmax.
3. **Scaling with P.** DSPs should grow ~1 per lane. LUTs and FFs grow with the adder tree and
   pipeline registers. Does Fmax hold as P grows? The tree gets one level deeper every time P
   doubles.
4. **The real target.** On F2 the shell gives you `clk_main_a0` at 250 MHz (4 ns). With
   `PART=xcvu47p-fsvh2892-2-e PERIOD=4.0`, how much margin does P=64 have? To keep up with HBM you'd
   need thousands of lanes (see [docs/02](../../docs/02-llm-on-fpga-math.md)). Extrapolate:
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
