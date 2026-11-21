# Lab 0 · Counter: clocks, registers, and the simulation loop

**Goal:** get the toolchain working and internalize the one timing model every later lab uses.

## Run

```bash
./run_sim.sh       # xvlog -> xelab -> xsim: compile, elaborate, simulate (Vivado simulator)
./run_impl.sh      # Vivado: synthesize + place & route the counter on its own, print a summary
```

Expected simulation output (the wrap count varies with the random seed):

```
1000 cycles checked, counter wrapped 3 times
TEST PASSED
```

`run_impl.sh` ends with one `RESULT ...` line (timing slack, estimated Fmax, LUT/FF counts) and
writes full reports to `build/impl/counter/`. For an 8-bit counter, expect a handful of LUTs and
8 flip-flops; open `util.rpt` and find them. Then open `timing_summary.rpt` and find **WNS**
(worst negative slack): positive means every path fits in the 4 ns clock period.

## Read

1. [`rtl/counter.sv`](rtl/counter.sv): 8 flip-flops + an adder (`always_ff`) and a comparator
   (`assign`). Two kinds of logic, nothing else.
2. [`tb/tb_counter.sv`](tb/tb_counter.sv): a self-checking SystemVerilog testbench. It generates
   stimulus, keeps a one-line software model (`if (en) model = (model + 1) % 256`), and compares
   every cycle. It ends by printing `TEST PASSED` or calling `$fatal`, which is what the run
   script checks. Industry testbenches are bigger, but have this same shape.
3. [`../../common/run_tb.sh`](../../common/run_tb.sh): the three xsim steps. `xvlog` compiles
   each file, `xelab` elaborates the design hierarchy into a simulation snapshot, `xsim -R` runs it.

## The testbench timing rule (used in every lab)

Drive DUT inputs on the **falling** edge; the DUT samples them on the **rising** edge; check
outputs between edges. Inputs never change near a rising edge, so no simulator ever sees a race
between the testbench and the flip-flops. This is the simplest discipline that is always correct.

## Look at the waveform

In the Vivado GUI: `xsim tb_snap -gui` from the lab directory (after `./run_sim.sh`), or open
the snapshot from Vivado's Flow Navigator. Add `clk`, `en`, `count`, `wrap`. Find a cycle where `count == 255` and `en == 1`: `wrap` is
high *during* that cycle, and `count` is 0 after the next edge. `wrap` is combinational (no
clock), `count` is registered (changes only at edges). Seeing that difference in a waveform is
the whole point of this lab.

## Exercises

1. Add a `load` input and `load_value[WIDTH-1:0]`: when `load` is high, the counter takes the
   new value at the next edge. Extend the model and test. Which should win, `load` or `en`? Decide,
   document it, test it.
2. Add a `dir` input to count down. What should `wrap` mean now?
3. Change `WIDTH` to 4 (the `localparam` at the top of the testbench). Tests should still pass
   without touching the RTL. That's what parameters are for. Run `./run_impl.sh` with
   `"WIDTH=32"` in the script: where does the carry chain show up in the utilization report?
4. Break the RTL: replace `<=` with `=` in the `always_ff`. Does anything complain? (Verilator's
   lint does: `BLKSEQ`, try `SIM=verilator ./run_sim.sh`.) Why doesn't it matter *here* but would
   in a module with two registers that read each other?
