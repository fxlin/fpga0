# 06 · FPGA timing closure: static timing analysis, Fmax, and clock domains

Read alongside Lab 5 ([labs/lab05_timing/README.md](../labs/lab05_timing/README.md)).
Builds on [00-fpga-concepts.md](00-fpga-concepts.md).

Simulation verifies that RTL computes the right bits on every clock cycle; **timing closure**
verifies that electrical signals actually arrive in time for the clock edge on real silicon. Every
synchronous FPGA design must close timing before a bitstream can run reliably.

## 1. Synchronous paths and Static Timing Analysis (STA)

Every synchronous circuit is a graph of register-to-register paths between clocked **flip-flops
(FFs)**:

```text
  [Launch FF] ──► combinational logic + interconnect wiring ──► [Capture FF]
```

**Static Timing Analysis (STA)** checks every register-to-register path against a target clock
period (`T_period`) without running a single test vector. After place-and-route, Vivado sums
worst-case gate and wire delays using AMD's characterized silicon models across worst-case **PVT**
(*Process, Voltage, Temperature*) corners.

Two constraints govern every path:

- **Setup:** data launched on edge `N` must settle at the capture FF before edge `N + 1`:
  `T_clk_to_q + T_logic + T_route + T_setup + T_uncertainty ≤ T_period`
- **Hold:** data launched on edge `N` must not arrive *too early* and overwrite the capture FF's
  sampling of edge `N`:
  `T_clk_to_q + T_logic + T_route ≥ T_hold + T_skew`

Vivado's timing summary reports five core slack numbers (`slack = required − arrival`):

| Metric | Full name | What it checks | Sign-off rule |
|---|---|---|---|
| **WNS** | Worst Negative Slack | Margin on the single slowest setup path | `WNS ≥ 0` closes setup; `WNS < 0` fails |
| **TNS** | Total Negative Slack | Sum of all negative setup slacks | Small TNS = few local paths; huge TNS = structural bottleneck |
| **WHS** | Worst Hold Slack | Margin on the single fastest hold path | `WHS ≥ 0` mandatory; negative WHS is a hard failure (slowing the clock does **not** fix hold) |
| **THS** | Total Hold Slack | Sum of all negative hold slacks | Must be `0.000 ns` |
| **WPWS** | Worst Pulse Width Slack | Clock period/duty cycle vs. silicon primitive limits | `WPWS ≥ 0` mandatory (enforces hard Fmax ceilings of clock buffers, DSPs, BRAMs) |

## 2. Estimated Fmax, target dependence, and logic vs. route delay

### Target-dependent Fmax estimates

A single STA run gives an estimated maximum frequency:

`Fmax_est ≈ 1 / (T_period − WNS)`

This estimate depends on `T_period` because Vivado's placer and router stop working as soon as
`WNS ≥ 0`. The same 16-lane GEMV engine closes at `WNS = +0.876 ns` under a 4.0 ns target
(`1 / 3.124 ns ≈ 320 MHz` est.) and pushes to `WNS = −0.143 ns` under a 2.5 ns target
(`1 / 2.643 ns ≈ 378 MHz` est.). Real timing closure always means compiling at your actual
deployment clock period and achieving `WNS ≥ 0`.

### Logic delay vs. routing delay

Each path's *Data Path Delay* splits into two components:

- **Logic delay:** time spent inside physical cells — **LUTs** (*Look-Up Tables*), **CARRY8**
  fast carry chains, and **DSP** (*Digital Signal Processing*) slices — counted as **logic
  levels**.
- **Route delay:** time spent traversing programmable interconnect wires between placed **CLBs**
  (*Configurable Logic Blocks*).

The split dictates the fix:
- **Logic-dominated paths** (many logic levels) call for **pipelining** (inserting a register
  stage) or restructuring arithmetic (e.g., a balanced `log2 P` adder tree instead of a linear
  chain).
- **Route-dominated paths** (`> 50–60%` wire delay) point to high fan-out control nets, wide
  fan-in structures spreading across many CLBs, or local routing congestion.

## 3. What limits Fmax: from trivial RTL to full-chip designs

Even when RTL has almost no combinational logic, three physical ceilings bound achievable `Fmax`:

1. **Minimum register-to-register floor.** Every synchronous path pays `T_clk_to_q + T_lut +
   T_route + T_setup + T_uncertainty`. Lab 0's 8-bit counter (6 LUT, 8 FF;
   [lab00_counter](../labs/lab00_counter/README.md)) reports `WNS = +3.380 ns` at a 4.0 ns target on
   a Kintex UltraScale+ KU5P — a `0.62 ns` path floor.
2. **Hard silicon ceilings (`WPWS`).** A `0.62 ns` path does not run at `1 / 0.62 ns ≈ 1.6 GHz`.
   Before setup fails, `WPWS` enforces fixed datasheet limits on AMD UltraScale+ (`-2` speed
   grade, e.g., KU5P / VU47P):
   - **Global clock buffer (`BUFGCE`) and `MMCM` / `PLL`** (*Mixed-Mode Clock Manager* /
     *Phase-Locked Loop*): ~725–891 MHz ceiling.
   - **`DSP48E2` slice:** ~741 MHz max, only when internal input, multiply (`M`), and output (`P`)
     pipeline registers are enabled.
   - **`BRAM36` / `URAM`** (*Block RAM* / *UltraRAM*): ~650–737 MHz max, only with internal output
     registers enabled (unregistered RAM clock-to-out is substantially slower).
   - Practical ceiling for small, heavily pipelined fabric RTL on UltraScale+: **~600–800 MHz**.
3. **Full-chip system ceilings.** Outside isolated modules, three architectural factors usually
   cap `Fmax` well below silicon limits:
   - **Platform shell clock:** PCIe and HBM shells typically supply a fixed **200–300 MHz** clock
     (e.g., 250 MHz `clk_main_a0` on AWS F2).
   - **High fan-out control signals:** A single unpipelined `rst`, `clear`, or global stall enable
     fanning out to thousands of FFs turns into long routing trees.
   - **Multi-die (`SLR`) crossings:** Large devices (VU47P, U55C) stack multiple **SLRs** (*Super
     Logic Regions*) on an interposer; crossing between SLRs adds ~0.5–1 ns of wire delay even
     with zero logic in between.

## 4. Out-of-Context (OOC) STA vs. full-chip builds vs. board measurement

Vivado supports three distinct ways to evaluate timing:

| Method | What Vivado runs | Bitstream? | Typical runtime | What it tells you |
|---|---|---|---|---|
| **OOC implementation** (`-mode out_of_context`) | Full `synth → opt → place → phys_opt → route` + STA on one standalone module with floating ports | No | ~1–5 min | Fast, apples-to-apples architecture comparisons (pipelining, width scaling, resource usage) using real post-route delays |
| **Full-chip implementation** | Full place-and-route + STA of user logic + shell, I/O buffers, pin constraints, MMCMs | Yes (`.bit` / AFI) | 10 min – hours | Sign-off timing closure under real shell congestion and SLR crossings |
| **On-board clock sweep** | Sweep a dynamically reconfigurable MMCM (**DRP**, *Dynamic Reconfiguration Port*) on physical silicon until outputs fail | Yes (with test harness) | Hours | Empirical failure point for one die at one temperature/voltage and one stimulus pattern |

**Why OOC cannot run on a board:** `-mode out_of_context` omits I/O buffers, physical pin
assignments, clock oscillators/MMCMs, and the host shell. Module ports float unconnected inside the
fabric, so no downloadable bitstream can be generated from an OOC checkpoint.

**Why sign-off uses post-route STA rather than board overclocking:**
- **Data-dependent:** a board test pattern may never sensitize the worst-case carry chain, hiding
  a setup violation that corrupts a different workload.
- **PVT-dependent:** a single chip at 25 °C and nominal voltage commonly overclocks 20–40% past
  STA, then fails at 85 °C or on a slower silicon bin.
- **Layout-dependent:** adding a shell and self-test harness alters placement and routing compared
  to standalone OOC.

## 5. Multiple clock domains and Clock-Domain Crossing (CDC)

Different regions of an FPGA routinely run at different clock rates. On-chip **MMCM / PLL** blocks
synthesize multiple frequencies from a reference clock and distribute them on dedicated global
clock networks (`BUFGCE`).

For example, in AWS F2 HBM builds, the platform shell and accelerator kernel run on `clk_main_a0`
at **250 MHz**, while the hardened HBM2 controllers run at **450 MHz**
([05-hbm.md](05-hbm.md#3-bus-width-clock-domains-and-saturating-a-channel)). Two common shell vs.
core patterns:

- **Core faster than shell:** run compact, DSP-heavy compute pipelines at 400–500 MHz
  ("double-pumping") behind a 250 MHz PCIe/AXI shell to get ~2× compute per DSP.
- **Core slower than shell/HBM:** run wide, congested fabric datapaths at 200–250 MHz for clean
  timing closure, compensating with a wider bus (e.g., 512-bit AXI at 225 MHz saturates a
  256-bit @ 450 MHz HBM pseudo-channel).

### Crossing clock boundaries safely

Driving a flip-flop directly from a different asynchronous clock domain violates setup/hold and
causes **metastability** (unpredictable, corrupted logic levels). Every cross-domain boundary must
use dedicated **CDC** (*Clock-Domain Crossing*) hardware:

| Signal type | Standard CDC structure |
|---|---|
| Streaming data / AXI buses | **Async FIFO** (dual-clock BRAM with Gray-coded read/write pointers) or **AXI SmartConnect / Clock Converter** |
| Shared on-chip buffers | **True Dual-Port BRAM** with an independent clock on each port ([02-fpga-memory.md](02-fpga-memory.md#dual-ports-fifos-and-collisions)) |
| Single-bit control flags (`start`, `done`) | **2-FF or 3-FF synchronizer** chain (`ASYNC_REG = "TRUE"`), or handshake synchronizer for multi-bit values |

Keep the number of clock domains small (typically 2–4: shell/PCIe, HBM/DDR, and 1–2 core clocks)
to minimize CDC FIFO area, latency, and constraint complexity.

## 6. Reading Vivado reports and fixing timing violations

Standard Vivado implementation runs emit four key reports:
- `timing_summary.rpt` — top-level `WNS`, `TNS`, `WHS`, `THS`, and `WPWS` per clock domain.
- `critical_paths.rpt` — cell-by-cell breakdown of the worst paths (launch/capture FFs, logic
  levels, logic delay vs. route delay, fan-out).
- `util.rpt` / `util_hier.rpt` — flat and per-module `LUT`, `FF`, `CARRY8`, `DSP`, and `BRAM`
  counts.

Common failure signatures in `critical_paths.rpt` and their fixes:

| Signature in `critical_paths.rpt` | Root cause | Fix |
|---|---|---|
| High logic levels (`> 10–12`), logic delay dominant | Too much combinational work in one cycle | Insert a pipeline register (`FF`) to split the path |
| Long `CARRY8 + LUT2` chain instead of a tree | Synthesis inferred a linear MAC/adder cascade | Block cascade inference (e.g., `(* use_dsp = "no" *)`) or split tree with a register stage |
| Route delay `> 50–60%`, moderate logic levels | High fan-out control net or wide fan-in across many CLBs | Pipeline/replicate high-fan-out control nets; scale out with multiple smaller engines instead of widening one tree |
| Single net adding `0.5–1.0 ns` across die boundary | Unregistered **SLR** crossing | Insert register slice(s) at the SLR boundary or constrain placement with `pblocks` |
| Negative `WHS` | Clock skew, bad generated clock, or unconstrained CDC | Fix clock constraints (`create_clock`, `set_clock_groups`) and CDC synchronizers; do not just slow the clock |

## 7. When real silicon fails below STA Fmax

Post-route STA models worst-case PVT corners with on-chip variation and aging guardbands, so
compliant silicon normally runs *faster* than STA `Fmax`. When physical hardware fails below a
passing (`WNS ≥ 0`, `WHS ≥ 0`) post-route report, reality violated an assumption STA relied on:

| Cause | Why STA misses it |
|---|---|
| **Constraint bugs** | Misapplied `set_false_path` / `set_multicycle_path`, `set_clock_groups -asynchronous` masking broken multi-bit CDCs, or inaccurate `set_input_delay` / `set_output_delay`. |
| **Dynamic rail droop** | STA assumes core supply voltage (`VCCINT`) stays within spec (typically `±3%`). High-toggle bursts (e.g., wide MAC arrays waking from idle) cause resistive IR drop and inductive `L · di/dt` droop; lower voltage adds ~1–2% path delay per 10 mV at sub-1 V nodes. |
| **Clock jitter** | Noisy board oscillators or power-rail noise on `MMCM` / `PLL` supplies exceeding the configured `set_input_jitter` / `set_system_jitter`. |
| **Thermal exceedance** | Weak cooling or dense DSP/LUT hot spots push junction temperature (`T_J`) above the sign-off corner (typically 85 °C commercial / 100 °C extended), raising interconnect resistance and delay. |
| **Pre-route estimate used as sign-off** | **HLS** (*High-Level Synthesis*) and post-synthesis timing estimates guess wire delays and ignore routing congestion and SLR crossings; only **post-route** STA models the bitstream. |

### Symptoms and isolation on hardware

An internal setup violation raises no hardware exception or interrupt. A capture FF latches either
the previous cycle's stale bit or a metastable value resolving randomly to `0` or `1`, and the
circuit keeps clocking:

- **Datapath critical paths** (carry chains, DSP cascades, accumulators): **MSB** (*Most
  Significant Bit*) or sign-bit flips while lower bits remain exact, because carry chains ripple
  from **LSB** (*Least Significant Bit*) to MSB. Failures are data-dependent (sparse vectors pass;
  worst-case carry inputs fail) and often vary run-to-run near the `Fmax` knee.
- **Control / AXI critical paths** (state machines, burst counters, address generators): kernel
  hangs from illegal **FSM** (*Finite State Machine*) states or dropped AXI `valid`/`ready`/`last`
  handshakes, wedged **DMA** (*Direct Memory Access*) bursts requiring a card reset, or silent
  out-of-bounds writes when upper address bits corrupt.

Quick isolation checks against ordinary RTL bugs:
- **Disappears after a 10–20% clock reduction:** setup timing, jitter, thermal, or rail-droop
  failure.
- **Passes cold, fails after heating under load:** thermal exceedance (check `T_J` via on-die
  **SYSMON**, AMD's *System Monitor* voltage/temperature telemetry).
- **Passes light load, fails on simultaneous bursts:** `VCCINT` droop (check SYSMON rail readings
  or ramp workload activity).
- **Fails identically at every clock rate:** logic bug, broken CDC, or hold violation (`WHS < 0`).
