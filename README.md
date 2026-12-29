# FPGA Programming 101, for LLM people (AMD toolchain edition)

A hands-on course that goes from "what is a flip-flop" to **a small LLM running on a real FPGA
in AWS**, using the tools production FPGA teams use: AMD Vivado (simulation, synthesis,
place & route, timing), Vitis HLS (C++ to hardware), and the AWS F2 hardware development kit.

```
Part A · RTL in Vivado
  Lab 0  counter          clocks, registers, self-checking testbenches, first Vivado implementation
  Lab 1  MAC              signed arithmetic, bit growth, DSP slices
  Lab 2  dot product      P lanes, adder trees, pipelines, valid/ready streaming + backpressure
  Lab 3  W4A8 GEMV        the LLM decode workhorse: int4 weights, group scales, 48-bit accumulators
  Lab 4  SiLU LUT         nonlinear functions as ROMs, fixed point, block RAM
  Lab 5  timing closure   reading Vivado timing reports, pipelining for Fmax, resource scaling
Part B · HLS & Production AXI4 Kernel (Alveo U50)
  Lab 6  GEMV in HLS      same engine in ~60 lines of C++: csim, csynth, co-sim, compare with RTL
  Lab 7  AXI4 HBM kernel  production m_axi + s_axi_control kernel (HLS & RTL), replay 603-call LLM on Alveo U50
Part C · Cloud FPGA on AWS F2
  Lab 8  AWS F2 HBM2      port Lab 7's U50 kernel to F2 xdma_shell (16 GiB HBM2 + XDMA), AFI, Python host
Part D · Scaling up: multi-PC HBM decode & systolic prefill
  Lab 9  scaled HBM GEMV  dense 512b packing (4.125 b/w), 8×P=16 row bank, BRAM K<=8192, 4-PC HBM2
  Lab 10 systolic GEMM    N×N weight-stationary systolic array, skew/deskew wavefronts, tiling
```

The tiny LLM (115K parameters, trained on Shakespeare) generates
`'ROMEO:\nWhy, then the pardon the strangled and the strains,\nAnd then'`, and every one
of its matrix-vector products comes out of hardware you wrote, matching a numpy reference bit
for bit.

## Where to run it

| | Local x86 Linux machine | AWS |
|---|---|---|
| Tools | Vivado + Vitis **2025.2** (+ free Vivado-for-Alveo license for U55C) | FPGA Developer AMI 1.19 (Vivado/Vitis 2025.2 preinstalled, licensed for F2's FPGA) |
| Machine | ≥ 32 GB RAM (64 recommended), ~200 GB disk, Ubuntu/RHEL | `r6i.2xlarge` (8 vCPU, 64 GiB) at $0.504/h for Labs 0–9 builds |
| Target part for Labs 0–8 | `xcu55c-fsvh2892-2L-e` (**Alveo U55C**, default; `xcku5p-ffvb676-2-e` fallback without Alveo license) | `xcvu47p-fsvh2892-2-e` (F2's FPGA, same VU47P die as U55C) |
| Lab 9 hardware | needs AWS anyway | `f2.6xlarge` (1 FPGA) at $1.98/h, only while testing |
| Cost | $0 for tools | **≈ $25–40 for the whole course** if you stop instances when idle |

Setup for both paths: **[docs/PLAYBOOK-setup-amd-tools.md](docs/PLAYBOOK-setup-amd-tools.md)**.
AWS from zero (account, budget, quotas, IAM role, instances, teardown, plus the cost breakdown
and traps): **[docs/PLAYBOOK-aws-setup.md](docs/PLAYBOOK-aws-setup.md)**.

Why 2025.2 and not the newest release: it's the version on AWS's current FPGA Developer AMI, and
it's the last release under the old licensing. From 2026.1, Vivado's free tier limits the simulator
and excludes Virtex UltraScale+ parts like F2's.

## Run

Every lab has the same entry points:

```bash
cd labs/lab3_gemv
./run_sim.sh                 # self-checking testbench in Vivado's simulator (xsim)
./run_impl.sh                # Vivado OOC synth + P&R (default U55C: xcu55c-fsvh2892-2L-e)
PART=xcvu47p-fsvh2892-2-e ./run_impl.sh     # same, on AWS F2's VU47P (AWS AMI)
PART=xcku5p-ffvb676-2-e ./run_impl.sh       # smaller KU5P fallback (no Alveo license)
```

HLS labs: `./run_hls.sh [csim|csynth|cosim|impl|package|all]`. Lab 9: see its README.

No AMD tools yet? Everything that simulates also runs with open-source tools, which is how
this course was verified: `SIM=verilator ./run_sim.sh`, `./run_csim_gcc.sh` (HLS C simulation
with plain g++), and the original cocotb testbenches (`pytest`). See
[PLAYBOOK-setup-amd-tools](docs/PLAYBOOK-setup-amd-tools.md#open-source-fallback).

**cocotb** ([cocotb.org](https://www.cocotb.org)) is a Python library for writing testbenches. It
generates no RTL: the simulator (Verilator here) runs the SystemVerilog design and loads cocotb as
a plug-in, and your Python coroutines read and write the design's ports (`dut.in_valid.value = 1`)
and wait on clock edges (`await RisingEdge(dut.clk)`). The expected results come straight from
numpy. Eight labs (0–5, 9, and 10) have a `test_*.py`: in Labs 0–4 and 10 it mirrors the lab's
SystemVerilog testbench, in Lab 5 the Python model calls the simulated engine live, and in Lab 9
the host driver talks to the RTL. Run one with `pytest labs/lab2_dot`, or all with `pytest`. They
are optional and cannot run under xsim, so the SystemVerilog testbenches remain the reference.

### The two toolchains, stage by stage

Hardware goes through the same stages whichever tools you use. The course's scripts cover each
stage with AMD's tools, and most of them with open-source ones too:

| Stage | What happens | Open-source stack | AMD stack |
|---|---|---|---|
| Compile and elaborate | parse the SystemVerilog, resolve the module hierarchy and parameters, build a runnable model | Verilator (translates the design to C++, then g++/clang compiles it) | `xvlog` (compile), `xelab` (elaborate) |
| Simulate | run the testbench against the model | the binary Verilator built | `xsim` |
| Lint | static checks on the RTL | `verilator -Wall`, on every build | not used in this course |
| Python testbench | drive the simulator from Python | cocotb, on Verilator or Icarus | none: cocotb has no xsim backend |
| Synthesize | turn RTL into a netlist of FPGA cells (LUTs, flip-flops, DSPs, RAMs) | Yosys | Vivado synthesis |
| Place and route | assign cells to sites on the chip and wire them up | nextpnr, for Lattice ECP5 only | Vivado implementation |
| Timing analysis | check every path against the clock period, report Fmax | nextpnr's report, ECP5 only | Vivado timing reports (WNS) |
| HLS | compile C++ into RTL | none in this course: g++ only runs the C simulation (see below) | Vitis HLS (csim, csynth, co-sim) |
| Run on hardware | build a bitstream and load it | not used in this course | Vivado + the AWS HDK, as an AFI on F2 |
| Entry points | | `SIM=verilator ./run_sim.sh`, `pytest`, `./run_csim_gcc.sh`, `extras/opensource_synth/run_synth.py` | `./run_sim.sh`, `./run_impl.sh`, `./run_hls.sh` |

Where the open-source stack stops: Yosys can map the design onto UltraScale+ cells and count them,
but no open-source place and route in this course targets an AMD part, so real timing for the
U55C / F2's VU47P (or KU5P) needs Vivado. The open-source timing numbers are for a Lattice ECP5
([extras/opensource_synth](extras/opensource_synth/README.md)).

Open-source HLS compilers exist (Bambu, Google's XLS, EPFL's Dynamatic), but Labs 7–8 are written
in the Vitis HLS dialect: `#pragma HLS` directives, `ap_int<N>`, `hls::stream<>` and generated AXI
interfaces. Another tool would need the code rewritten and would produce different hardware, so
the course does not use one, and none was tried on these sources. AMD publishes the `ap_int`
headers as open source, which is what lets `run_csim_gcc.sh` run the same C++ as software and
check it bit for bit; that covers C simulation only and produces no RTL.

One difference between the simulators matters when a test disagrees: xsim is 4-state (0, 1, X, Z),
so an uninitialized register reads as X, while Verilator is 2-state for most logic and turns X
into 0 or 1.

## How to use this course

0. Going the AWS route? Do steps 1–5 of [docs/PLAYBOOK-aws-setup.md](docs/PLAYBOOK-aws-setup.md) first: the
   quota approvals can take days, and you can read docs/00–01 while you wait.
1. [docs/00-fpga-concepts.md](docs/00-fpga-concepts.md): the mental model (45 min)
2. [docs/01-systemverilog-crash-course.md](docs/01-systemverilog-crash-course.md): alongside Lab 0
3. Each lab's `README.md`, in order. Each starts with a short tutorial on the design and concepts,
   followed by a code map, `How to run`, and `Results`. Read the tutorial and the heavily commented
   source first, then run the lab and inspect the outputs. Breaking the RTL on purpose and watching
   the test catch it is the fastest way to learn.
4. [docs/02-fpga-memory.md](docs/02-fpga-memory.md): the chip's memory blocks, alongside Lab 4
5. [docs/03-llm-on-fpga-math.md](docs/03-llm-on-fpga-math.md): scaling the labs to real models and devices
6. [docs/04-axi.md](docs/04-axi.md): the AXI on-chip bus (AXI4, AXI4-Lite, AXI4-Stream), before Labs 8–9
7. [docs/05-hbm.md](docs/05-hbm.md): accessing HBM from an FPGA (U55C / AWS F2 and Alveo V80)
8. [docs/06-fpga-timing.md](docs/06-fpga-timing.md): static timing analysis, Fmax ceilings, OOC vs. silicon, and clock domains
9. [docs/07-aws-f2.md](docs/07-aws-f2.md): AWS EC2 F2 shell architecture, AFIs, control vs. DMA data plane, and cloud vs. local FPGAs (before Lab 8)
10. [docs/99-next-steps.md](docs/99-next-steps.md): where to go after the course

Playbooks & findings:
- Playbooks: [setup AMD tools](docs/PLAYBOOK-setup-amd-tools.md) · [AWS setup](docs/PLAYBOOK-aws-setup.md) · [buying hardware](docs/PLAYBOOK-buying-hardware.md)
- Findings: [F2 vs U50 comparison](docs/FINDING-f2-vs-u50-comparison.md) · [FPGA accelerator design space](docs/FINDING-fpga-accelerator-design-space.md) · [multi-FPGA interconnect](docs/FINDING-fpga-interconnect.md)

| Lab | Hardware concepts | AMD tool skills | Time |
|---|---|---|---|
| [0](labs/lab0_counter/README.md) | clock, reset, registers vs logic | xsim batch flow, first OOC implementation | 1 h |
| [1](labs/lab1_mac/README.md) | signed math, bit growth | DSP48E2 inference, utilization report | 1 h |
| [2](labs/lab2_dot/README.md) | lanes, adder trees, pipelining, valid/ready | random-stall testbenches | 2 h |
| [3](labs/lab3_gemv/README.md) | streaming datapath, multi-stage pipeline | golden-vector testbenches | 2 h |
| [4](labs/lab4_silu/README.md) | ROM/BRAM, fixed point | `$readmemh` in synthesis, RAM inference | 1 h |
| [5](labs/lab5_timing/README.md) | critical paths, Fmax, scaling | timing reports, WNS, sweeps | 2 h |
| [6](labs/lab6_hls_gemv/README.md) | same engine, higher level | Vitis HLS: csim, csynth, II, co-sim | 2 h |
| [7](labs/lab7_axi_kernel/README.md) | production AXI4 HBM kernel (HLS & RTL) | m_axi, s_axi_control, DATAFLOW, Vitis/XRT on Alveo U50 | 3 h |
| [8](labs/lab8_aws_f2/README.md) | AWS F2 HBM2 streaming + host XDMA, 128→512b bridge | AWS HDK `cl_dram_hbm_dma`, `xdma_shell`, AFI, runtime | 4 h + build waits |
| [9](labs/lab9_hbm_gemv/README.md) | dense 512b packing (4.125 b/w), `8×16` BRAM row bank, 4-PC HBM2 sharding (`K ≤ 8192`) | reusable 512b AXI4 DMA, 1-to-1 `HBM[0..4]` U50 link | 3 h |
| [10](labs/lab10_systolic_gemm/README.md) | 2D systolic array, wavefront skew/deskew, GEMM tiling | nearest-neighbor PEs, Fmax scaling vs. trees | 2 h |

## Layout

```
common/quant.py          W4A8 numerics: the hardware/software contract + bit-exact golden GEMV
common/run_tb.sh         build + run a testbench (SIM=xsim default, or verilator)
common/run_impl.sh       Vivado OOC synth + P&R (common/vivado/impl_ooc.tcl)
common/hls_tb/           C++ helpers for HLS testbenches
common/hls_csim_shim/    AMD's open-source ap_int headers + hls::stream stand-in, for g++ csim only
common/tinyllm/          tiny LLM (numpy), W4A8 "compiler", 603-call trace generator, JAX training script
docs/aws/                IAM policy for the instances' role (used in PLAYBOOK-aws-setup.md)
CLAUDE.md                context for Claude Code: commands, numerics contract, verification status
labs/labN_*/rtl, tb/     hardware and its SystemVerilog testbench
labs/lab7_axi_kernel/    production AXI4 HBM kernel (HLS + RTL tracks) + Alveo U50 XRT deployment
labs/lab8_aws_f2/        AWS F2 HBM2 streaming + XDMA CL (`cl_dram_hbm_dma`), 128→512b bridge, host driver
labs/lab9_hbm_gemv/      scaled-up BS=1 GEMV: dense 512b interleaved scales, 8×16 BRAM row bank, 4-PC HBM2
labs/lab10_systolic_gemm/ 2D weight-stationary systolic GEMM array for prefill/batching
extras/f2_axil_bram/     archived BAR0-only BRAM prototype (superseded by Lab 8 HBM2 + XDMA)
extras/opensource_synth/ the Yosys + nextpnr synthesis lab from the first version of this course
```

## What was verified, and what wasn't

Verified here (Verilator 5.054, g++ 13, Yosys, cocotb 2.1): every testbench passes, including the
full 603-call trace through Lab 5's SoC and through Lab 9's AXI-Lite core; the HLS sources of Labs 7
and 8 pass C simulation bit-exactly; the Lab 9 host driver generates text against the RTL; the Lab 9
patch script was run on AWS's real CL_TEMPLATE and the result lints against AWS's `cl_ports.vh`.

Verified with the AMD tools (Vivado/Vitis 2025.2 on a local x86 Linux machine, KU5P part,
2026-11-21): every testbench under xsim; `run_impl.sh` for Labs 0–4 and 9 and the Lab 6 sweep;
Vitis HLS C synthesis and implementation for Labs 7 and 8. At a 4 ns (250 MHz) target the P=16
engine closes with +0.876 ns of slack and the Lab 9 accelerator with +0.994 ns.

Verified on real FPGA hardware (2026-12-24, full report in
[`docs/FINDINGS-2026-12-24-aws-f2-run.md`](docs/FINDINGS-2026-12-24-aws-f2-run.md)): AWS `f2.6xlarge`
(`cl_llm` Lab 9 on `small_shell` at 250 MHz: 603/603 GEMVs, 0 mismatches, 27.9 µs/tok engine vs.
7.67 ms/tok wall; `cl_labs_0_4` workbench; and `cl_llm_hbm` running Lab 8's 33 HLS Verilog files
over HBM2 + XDMA at 2.156 ms/tok), plus Alveo U50 running the same Lab 8 HLS kernel at 200 MHz
(1.689 ms/tok).

**Not run:** local Vitis HLS co-simulation and IP packaging (Labs 7–8), and `extras/u50_bitstream`
(raw RTL U50 flow). The scripts use documented 2025.2 commands; treat the first run of each as a
shakedown.
