# Lab 7 · The GEMV engine in Vitis HLS

**Goal:** rebuild Lab 3's W4A8 GEMV engine in C++ with Vitis HLS and compare it with your
hand-written RTL on equal terms: same numerics, same beat format, same golden vectors. This is
how two of the three academic FPGA-LLM accelerators from the reading list were built.

## Run

```bash
./run_csim_gcc.sh          # C simulation with plain g++ (no Vitis needed): checks the algorithm
./run_hls.sh csim          # same, inside Vitis
./run_hls.sh csynth        # C++ -> RTL: latency, initiation interval (II), resource estimates
./run_hls.sh cosim         # C/RTL co-simulation: the C testbench drives the generated RTL in xsim
./run_hls.sh impl          # Vivado synthesis + P&R of the generated RTL: real timing
./run_hls.sh package       # export as a Vivado IP
PART=xcvu47p-fsvh2892-2-e ./run_hls.sh csynth    # on AWS: F2's device
```

C simulation output (verified with g++; Vitis csim prints the same):

```
test  0: N= 35 K=192 G=64  bit-exact
...
test 12: N=256 K=256 G=32  bit-exact
TEST PASSED
```

`run_hls.sh` uses the Vitis 2025.2 command-line flow: `v++ -c --mode hls` for synthesis and
`vitis-run --mode hls --csim/--cosim/--impl/--package` for the rest, driven by a config file
(`hls_config.cfg.in`, rendered to `build/hls_config.cfg` with your part and paths). Open that file
in the Vitis IDE if you prefer a GUI.

## The three stages: what actually executes

csim → csynth → cosim is a fidelity/speed ladder, and what a pass proves depends on what ran.

**csim — no RTL exists.** The C++ is compiled by an ordinary compiler and runs natively on your
CPU: `hls::stream` is a software queue, `ap_int<24>` is a class that wraps at 24 bits, and every
`#pragma HLS` is ignored — pragmas talk to the synthesizer, and no synthesizer is involved,
which is why `run_csim_gcc.sh` needs only g++. It's "simulation" in the hardware designer's
sense: the source describes a future circuit, and executing it predicts the circuit's *values*.
Because the `ap_*` types reproduce the hardware's exact widths and wraparound, a bit-exact pass
proves the algorithm and the fixed-point numerics — and nothing temporal: no cycles, no II, no
backpressure. (The "C" is historical, from the 2000s "hardware from C" era; the source is C++,
but the synthesizable subset — no heap, no virtual dispatch, no exceptions — is C-flavored once
the templates are expanded.)

**csynth — RTL is generated, nothing executes.** The one true compile step: C++ → Verilog, with
the pragmas applied (UNROLL becomes P multipliers, PIPELINE becomes the schedule, INTERFACE
becomes the ports). You get RTL plus reports — read them like `run_impl.sh`'s RESULT line.

**cosim — the generated RTL finally runs,** inside xsim, driven by the same C++ testbench. The
testbench is **not** synthesized: only the top function becomes RTL; `main()` keeps running
natively and may use any C++ (printf, files, STL). Vitis generates transactors that turn each
call to the top function into signal-level traffic on the generated ports — stream beats onto
TVALID/TDATA, scalars onto wires, a pulse on `ap_start` — and collect the RTL's outputs back for
checking. That one testbench serves both csim and cosim is the main productivity win of HLS
verification; the architecture is Lab 5's cocotb co-simulation with the adapters generated
instead of hand-written. One limit: the transactors decide the stimulus pacing, so adversarial
stall torture à la `tb_dot.sv`'s `VALID_PCT`/`READY_PCT` stays the job of hand-written RTL
testbenches.

## Read

1. [`src/gemv_hls.h`](src/gemv_hls.h), [`src/gemv_hls.cpp`](src/gemv_hls.cpp): **51 lines of code**,
   vs 161 for [`gemv_w4a8.sv`](../lab3_gemv/rtl/gemv_w4a8.sv).
2. [`tb/tb_gemv_hls.cpp`](tb/tb_gemv_hls.cpp): reads Lab 3's `.hex` vectors; never synthesized —
   it runs natively in csim and again in cosim (see above).

## How the RTL concepts map to HLS

| Lab 3 RTL | Here | Notes |
|---|---|---|
| pipeline stages S1–S5, one beat per clock | `#pragma HLS PIPELINE II=1` on the beat loop | HLS picks the stages; the csynth report shows how many |
| P multipliers + adder tree | `for p < P` with `#pragma HLS UNROLL` | the loop becomes P copies of hardware, as in RTL |
| `w_valid`/`w_ready`, `y_valid`/`y_ready` | `hls::stream` + `INTERFACE axis` | AXI-Stream: TDATA/TVALID/TREADY |
| `act_mem` + its read port | `act[MAX_KB]` + `INTERFACE ap_memory` | a RAM port (address, enable, data) |
| `kb_cnt`, `gb_cnt` counters | `b`, `g` variables | why one flat loop: see below |
| `cfg_kb`, `cfg_gb` inputs | scalar arguments, `ap_none` | |
| `clear` + "done when rows are out" | `ap_ctrl_hs`: `ap_start`, `ap_done`, `ap_idle` | HLS adds the block-level handshake |

**Why one flat loop, not `for row { for beat {...} }`?** A pipelined inner loop drains at the end
of every row before the next row starts. For the model's short rows (K/P = 4 beats) and a pipeline
depth of ~5 cycles, that would more than halve throughput. Writing it as one loop with counters is exactly what the RTL
does with `kb_cnt`/`gb_cnt`. (`#pragma HLS LOOP_FLATTEN` can sometimes do this for you; exercise 1.)

**Loop-carried dependencies.** `acc` and `psum` are read and written every iteration. II=1 is
possible because each update is a single add per cycle. If you wrote a long chain on them (say
a multiply *and* an add on `acc` every cycle), HLS would report II > 1 and tell you which
variable caused it. That message is the most important thing in a csynth log.

## What to look at in the reports

After `csynth`, find `*_csynth.rpt` under `build/hls/` (the script prints the path):
- **Performance**: the `BEATS` loop's achieved **II** (target 1), iteration latency (= pipeline
  depth), and trip count. If II isn't 1, find the "II violation" message in the log.
- **Resources**: DSP, LUT, FF, BRAM estimates. Compare with Lab 3's `run_impl.sh` numbers.
  csynth numbers are estimates; `./run_hls.sh impl` gives post-route truth.
- **Interfaces**: `w_in` as AXI-Stream with an 80-bit TDATA, `act` as a memory port, plus
  `ap_start/ap_done/ap_idle/ap_ready`.

After `cosim`, `*_cosim.rpt` holds the measured latency and II from the RTL run — the numbers
the csynth report only estimated.

The comparison, measured with Vivado/Vitis 2025.2 on the KU5P at a 4 ns target (2026-11-21; Lab 3
numbers from `../lab3_gemv/run_impl.sh`, HLS numbers from `./run_hls.sh csynth` and `impl`):

| | hand RTL (Lab 3) | HLS (this lab) |
|---|---|---|
| lines of code (non-comment) | 161 | 51 |
| pipeline depth (cycles) | 6 | 9 |
| II | 1 | 1 |
| DSP / LUT / FF (post-route) | 1 / 724 / 528 | 9 / 711 / 767 |
| WNS at 4 ns | +0.876 ns | +1.606 ns |

HLS met II=1 on its own, with a deeper pipeline (9 stages against 6), 45% more flip-flops and
eight more DSPs, and it ends up with more timing margin than the hand-written engine. The two
are not the same interface (the HLS block has `ap_ctrl` handshakes and no on-chip activation
buffer), so read the resource columns as a rough comparison. Co-simulation and `package` have
not been run yet.

## Exercises

1. **Nested loops.** Rewrite the beat loop as `for row` / `for beat` with `PIPELINE` on the inner
   loop. Re-run csynth and cosim: how many cycles does the 256×256 test take now? Then try
   `LOOP_FLATTEN` and see if HLS recovers.
2. **Clock target.** Change `clock=4` to `clock=2.5` in `hls_config.cfg.in`. What happens to the
   pipeline depth and the resource estimate? This is HLS doing Lab 6's pipelining for you.
3. **Remove the UNROLL.** What II does HLS achieve now, and why?
4. **Lab 2 in HLS.** Write the streaming dot product (`dot_stream.sv`) as an HLS function with
   `hls::stream` in and out, `last` handling included. Which RTL detail was hardest to express?
