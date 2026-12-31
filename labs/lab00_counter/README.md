# Lab 00 · Counter: clocks, registers, and the simulation loop

**Goal:** build the simplest possible synchronous circuit — a parameterized counter — to
internalize the two kinds of hardware logic and the simulation/synthesis split that every later
lab relies on.

## Overall design

```
               ┌──────────────────────────────────────┐
   clk ───────►│                                      │
   rst ───────►│  count[WIDTH-1:0]  (register, FF)    ├───► count
    en ───────►│   on rising clk:                     │
               │     rst ? 0 : (en ? count + 1)       │
               │                                      │
               │  wrap = en && (count == 2^WIDTH - 1) ├───► wrap
               └──────────────────────────────────────┘
```

`counter` has one piece of state — a `WIDTH`-bit register `count` (default 8 bits) — updated only
on the rising edge of `clk`. When `rst` is high it resets to zero; otherwise, when `en` is high, it
increments by one and wraps naturally from `255` back to `0`. `wrap` is a single-bit flag asserted
during the cycle in which the counter is about to roll over.

## Registers vs. combinational logic

Every synchronous FPGA design is built from just two kinds of hardware, and `counter.sv` has one
example of each:

- **Sequential logic (`always_ff @(posedge clk)`):** describes `WIDTH` flip-flops plus the `+1`
  adder feeding them. `count` changes *only* at rising clock edges, using non-blocking assignment
  (`<=`) so every flip-flop in a design samples its old inputs before any register updates.
- **Combinational logic (`assign`):** has no clock and no memory. `wrap = en && (count == {WIDTH{1'b1}})`
  is a comparator and an AND gate that react immediately to `en` and `count`. During the cycle
  where `count == 255` and `en == 1`, `wrap` is already `1`; after the next rising clock edge,
  `count` becomes `0` and `wrap` drops to `0`.

`WIDTH` is an elaboration-time `parameter` (like a C++ template argument): changing it resizes the
flip-flops, adder, and comparator without touching the RTL.

## What becomes hardware, and what doesn't

SystemVerilog is effectively two languages sharing one syntax, and every lab keeps them in separate
directories:

- **Synthesizable RTL (`rtl/`):** describes physical circuits using `always_ff`, `always_comb`, and
  `assign`. Vivado turns this into LUTs and flip-flops.
- **Testbench code (`tb/`):** is a software program for the simulator and never becomes hardware. It
  uses constructs with no physical meaning — `#5` time delays, `initial` loops spanning simulated
  time, `$urandom_range`, `$display`, and `$fatal`.

In software terms, `counter.sv` is the production code and `tb_counter.sv` is its unit test. The
testbench's `model`, `errors`, and `wraps` variables exist only inside the simulator process. On
real hardware (Lab 9), checking has to move to a host driver instead.

## Self-checking testbenches and the timing rule

`tb_counter.sv` drives randomized `en` and `rst` stimulus, maintains a one-line software golden
model (`if (en) model = (model + 1) % 256`), and checks `count` and `wrap` on every cycle. It ends
by printing `TEST PASSED` or aborting with `$fatal`.

Every testbench in this course follows one timing discipline:

> **Drive DUT inputs on the falling clock edge; the DUT samples them on the rising edge; check
> outputs between edges.**

Because inputs never change near a rising edge, there is never a race between the testbench and the
flip-flops in any simulator (`xsim`, Verilator, or cocotb).

## Code map

| File | Role |
|---|---|
| [`rtl/counter.sv`](rtl/counter.sv) | 8-bit parameterized counter (`always_ff` register + combinational `wrap`) |
| [`tb/tb_counter.sv`](tb/tb_counter.sv) | Self-checking SystemVerilog testbench with software golden model |
| [`test_counter.py`](test_counter.py) | Optional cocotb (Python) mirror of the testbench |
| [`../../common/run_tb.sh`](../../common/run_tb.sh) | Shared simulation runner (`xvlog` → `xelab` → `xsim`, or Verilator fallback) |

---

## How to run

```bash
./run_sim.sh                 # compile, elaborate, and simulate in Vivado xsim (Verilator if no xvlog)
./run_impl.sh                # Vivado out-of-context synthesis + place & route (default U55C, 4.0 ns)
SIM=verilator ./run_sim.sh   # force open-source Verilator + -Wall lint
pytest labs/lab00_counter     # optional cocotb test (from repo root)
```

- **Reports:** `./run_impl.sh` writes full Vivado reports under `build/impl/counter/`. Open
  `util.rpt` to locate the LUTs and flip-flops, and `timing_summary.rpt` to read **WNS** (worst
  negative slack — positive means every path meets the 4 ns clock period).
- **Waveforms:** after `./run_sim.sh` with xsim, launch `xsim tb_snap -gui`, add `clk`, `en`,
  `count`, and `wrap`, and zoom in on a cycle where `count == 255` and `en == 1` to see `wrap` go
  high *before* the clock edge that rolls `count` to `0`.

## Results

Expected simulation output (wrap count varies with seed):

```text
1000 cycles checked, counter wrapped 3 times
TEST PASSED
```

Measured out-of-context implementation (Vivado 2025.2, 4.0 ns / 250 MHz target):

| Target part | LUT | FF | WNS |
|---|---:|---:|---:|
| KU5P (`xcku5p-ffvb676-2-e`) | 6 | 8 | +3.380 ns |
| VU47P (`xcvu47p-fsvh2892-2-e`, AWS F2) | 6 | 8 | +2.813 ns |
