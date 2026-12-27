# Lab 6 · Timing closure in Vivado: what limits the clock, and what scaling costs

**Goal:** learn how static timing analysis models a synchronous circuit, see pipelining move the
critical path, and measure how area and clock speed scale as you widen Lab 3's GEMV engine — the
half of FPGA engineering that simulation cannot see.

## Overall design

This lab adds no new RTL module; instead it sweeps Lab 3's [`gemv_w4a8.sv`](../lab3_gemv/rtl/gemv_w4a8.sv)
through Vivado's out-of-context (OOC) implementation flow (`synth → opt → place → phys_opt → route`)
along two architectural axes against a deliberately tight **2.5 ns (400 MHz)** clock target:

```
  Axis 1 — Pipelining (P = 16):
    REG_PROD = 0:  [s1_x_reg] ──► multipliers ──► adder tree ──► [s2_sum_reg]   (1 cycle)
    REG_PROD = 1:  [s1_x_reg] ──► multipliers ──► [prod_t_reg] ──► adder tree ──► [s2_sum_reg]

  Axis 2 — Spatial scaling (REG_PROD = 1):
    P = 8  →  16  →  32  →  64  parallel int4×int8 lanes
```

Choosing an aggressive clock target forces Vivado to work hard and exposes failing or near-failing
paths cleanly in the timing reports.

## Static timing analysis fundamentals

Every synchronous circuit is a collection of register-to-register paths:

```text
  [Launch FF] ──► combinational logic + interconnect wiring ──► [Capture FF]
```

Static timing analysis checks every such path against the clock period without running a single
test vector:

- **Setup timing (WNS / TNS):** data leaving the launch flip-flop must arrive at the capture
  flip-flop before the next rising edge (minus setup time). **WNS** (*worst negative slack*) is the
  margin on the single slowest path: `WNS ≥ 0` means the circuit closes timing; `WNS < 0` means it
  fails. **TNS** (*total negative slack*) sums all negative slacks — a small TNS means a few local
  paths to fix, while a huge TNS signals a structural bottleneck.
- **Hold timing (WHS / THS):** data must not arrive *too early* and corrupt the previous cycle's
  capture. Hold failures are rarer in OOC runs, but a negative WHS is a hard hardware failure.
- **Estimated Fmax and target dependence:** `Fmax ≈ 1 / (period − WNS)` is a useful single-run
  estimate, but it depends on the target period because Vivado stops optimizing as soon as timing
  is met. The same `P=16, REG_PROD=1` engine closes at an estimated 320 MHz under a 4.0 ns target
  and pushes to 378 MHz under a 2.5 ns target. Real closure always means running at your actual
  target clock and obtaining `WNS ≥ 0`.
- **Logic delay vs. routing delay:** each path's *Data Path Delay* splits into **logic** (cells
  traversed: LUTs, CARRY8s, DSPs — counted as *logic levels*) and **route** (wire delay between
  placed sites). Logic-dominated paths call for pipelining; route-dominated paths point to
  high fan-out, wide buses spreading across the chip, or congestion.

## Pipelining, DSP mapping, and scaling with `P`

- **Pipelining moves the critical path (`REG_PROD=0 → 1`).** With `REG_PROD=0`, the critical path
  runs from `s1_x_reg` straight through the `4 × 8` multipliers *and* the 4-level adder tree to
  `s2_sum_reg` (15 logic levels, 276 MHz). Registering the products (`REG_PROD=1`) costs 196
  flip-flops and 1 cycle of latency, cuts the critical path down to `prod_t_reg → s2_sum_reg`
  (11 logic levels), and raises estimated Fmax to 378 MHz — with identical functional outputs.
- **DSP mapping.** Vivado keeps every `4 × 8` lane multiply in LUTs because spending a `27 × 18`
  `DSP48E2` on a `4 × 8` product would leave ~93% of the multiplier unused. The engine's single DSP
  is the `24 × 17` group-scale multiply and 48-bit accumulator (`S4`–`S5`).
- **Scaling with `P`.** Across `P = 8` to `P = 64`, DSPs stay at 1 while LUTs and FFs grow linearly
  at roughly **41 LUTs and 24 FFs per lane**. Fmax falls as `P` grows for two reasons: the adder
  tree adds one level every time `P` doubles, and wider lanes spread physically across more CLBs
  (at `P = 64`, routing accounts for 61% of the critical path delay).

## Case study: when synthesis quietly turns a tree into a chain

Before `(* use_dsp = "no" *)` was placed on the lane products in `gemv_w4a8.sv`, this exact sweep
ran **3–6× slower**, with Fmax halving every time `P` doubled (170 MHz at `P=16`, 42 MHz at
`P=64`). Simulation remained bit-exact throughout, so no testbench could ever have caught it.

`critical_paths.rpt` exposed the root cause: **128 logic levels** (`65 CARRY8 + 63 LUT2`) at
`P = 64` — a linear chain of `P − 1` adders instead of a 6-level balanced tree. Vivado's DSP
inference recognized "products feeding an adder tree" as a DSP multiply-accumulate cascade, then
decided `4 × 8` was too small for DSPs and rebuilt the cascade in LUTs anyway. Rewriting the tree
with explicit levels, passing `-directive PerformanceOptimized`, or setting `-max_dsp 0` did not
fix it, and forcing `use_dsp = "yes"` was worse (22 DSPs, 94 MHz, 15 DSP adders in series). Only
`(* use_dsp = "no" *)` disabled the cascade inference and restored the balanced tree.

## Code map

| File | Role |
|---|---|
| [`../lab3_gemv/rtl/gemv_w4a8.sv`](../lab3_gemv/rtl/gemv_w4a8.sv) | Parameterized GEMV engine under test (`P`, `REG_PROD`) |
| [`run_sweep.sh`](run_sweep.sh) | Drives Vivado OOC runs across `REG_PROD=0/1` and `P=8/16/32/64` |
| [`summarize.py`](summarize.py) | Parses `RESULT` lines into a Markdown comparison table (`build/results.md`) |
| [`../../common/vivado/impl_ooc.tcl`](../../common/vivado/impl_ooc.tcl) | Shared Vivado OOC synth/place/route script and report generator |

---

## How to run

```bash
./run_sweep.sh                                # default U55C, 2.5 ns (400 MHz): REG_PROD 0 vs 1, P=8/32/64
PART=xcvu47p-fsvh2892-2-e ./run_sweep.sh      # on AWS FPGA Developer AMI: F2's VU47P
PART=xcku5p-ffvb676-2-e ./run_sweep.sh        # smaller KU5P fallback (no Alveo license)
PERIOD=4.0 ./run_sweep.sh                     # check closure at F2's 250 MHz shell clock
SYNTH_OPTS="-max_dsp 0" ./run_sweep.sh        # force even the scale DSP into LUTs for comparison
```

Each run writes reports under `build/impl/<run>/`:
- `timing_summary.rpt` — Design Timing Summary (`WNS`, `TNS`, `WHS`, `THS`).
- `critical_paths.rpt` — cell-by-cell breakdown of the 5 worst paths (source/dest registers, logic
  vs. route delay, logic levels).
- `util.rpt` / `util_hier.rpt` — LUT, FF, CARRY8, DSP, and BRAM counts (flat and per-module).
- `build/results.md` — summary table generated by `summarize.py`.

## Results

Measured with Vivado 2025.2 on the KU5P at the default **2.5 ns (400 MHz)** target (2026-11-21);
every critical path ends at `s2_sum_reg`:

| Run | WNS (ns) | Fmax est. | LUT | FF | DSP | Logic levels | Critical path starts at |
|---|---:|---:|---:|---:|---:|---:|---|
| `P=16, REG_PROD=0` | −1.121 | 276 MHz | 782 | 332 | 1 | 15 | `s1_x_reg` (into multiplier) |
| `P=16, REG_PROD=1` | −0.143 | 378 MHz | 743 | 528 | 1 | 11 | `prod_t_reg` (into adder tree) |
| `P=8, REG_PROD=1` | +0.297 | 454 MHz | 414 | 335 | 1 | 7 | `prod_t_reg` |
| `P=32, REG_PROD=1` | −0.440 | 340 MHz | 1,395 | 937 | 1 | 12 | `prod_t_reg` |
| `P=64, REG_PROD=1` | −1.471 | 252 MHz | 2,707 | 1,686 | 1 | 14 | `prod_t_reg` |

- **At a 4.0 ns (250 MHz) target (KU5P):** `P=16, REG_PROD=1` closes with `WNS +0.876 ns` (320 MHz
  est.), while `P=64` narrowly misses at `WNS −0.189 ns` (239 MHz est.).
- **Before `(* use_dsp = "no" *)` (same KU5P 2.5 ns sweep, `REG_PROD=1`):**

| `P` | Fmax est. | Critical-path logic levels |
|---:|---:|---|
| 8 | 316 MHz | not recorded |
| 16 | 170 MHz | 31 (`16 CARRY8 + 15 LUT2`, 4 ns run) |
| 32 | 85 MHz | not recorded |
| 64 | 42 MHz | 128 (`65 CARRY8 + 63 LUT2`) |

- **Open-source reference (`extras/opensource_synth`, Lattice ECP5):** `REG_PROD=0 → 1` moved Fmax
  from **58.9 MHz → 98.2 MHz** with the same critical-path shift — smaller absolute frequency on an
  older fabric, identical architectural lesson.
