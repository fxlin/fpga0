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
  Lab 5  tiny LLM SoC     DMA + command interface; replay all 603 GEMVs of a 67-token generation
  Lab 6  timing closure   reading Vivado timing reports, pipelining for Fmax, resource scaling
Part B · HLS in Vitis
  Lab 7  GEMV in HLS      same engine in ~60 lines of C++: csim, csynth, co-sim, compare with RTL
  Lab 8  HLS kernel       AXI4 master + AXI-Lite interfaces, DATAFLOW, the full LLM trace
Part C · Real hardware on AWS F2
  Lab 9  F2 deployment    AXI-Lite accelerator in an F2 custom logic, AFI, Python host driver
```

The tiny LLM (115K parameters, trained on Shakespeare) generates
`'ROMEO:\nWhy, then the pardon the strangled and the strains,\nAnd then'`, and every one
of its matrix-vector products comes out of hardware you wrote, matching a numpy reference bit
for bit.

## Where to run it

| | Local x86 Linux machine | AWS |
|---|---|---|
| Tools | Vivado + Vitis **2025.2**, free edition | FPGA Developer AMI 1.19 (Vivado/Vitis 2025.2 preinstalled, licensed for F2's FPGA) |
| Machine | ≥ 32 GB RAM (64 recommended), ~200 GB disk, Ubuntu/RHEL | `r6i.2xlarge` (8 vCPU, 64 GiB) at $0.504/h for Labs 0–9 builds |
| Target part for Labs 0–8 | `xcku5p-ffvb676-2-e` (Kintex UltraScale+, free tier) | same, or `xcvu47p-fsvh2892-2-e` (F2's FPGA) |
| Lab 9 hardware | needs AWS anyway | `f2.6xlarge` (1 FPGA) at $1.98/h, only while testing |
| Cost | $0 for tools | **≈ $25–40 for the whole course** if you stop instances when idle |

Setup for both paths: **[docs/03-setup-amd-tools.md](docs/03-setup-amd-tools.md)**.
AWS from zero (account, budget, quotas, IAM role, instances, teardown): **[docs/04-aws-setup.md](docs/04-aws-setup.md)**.
Cost breakdown and traps: **[docs/05-aws-cost.md](docs/05-aws-cost.md)**.

Why 2025.2 and not the newest release: it's the version on AWS's current FPGA Developer AMI, and
it's the last release under the old licensing. From 2026.1, Vivado's free tier limits the simulator
and excludes Virtex UltraScale+ parts like F2's.

## Run

Every lab has the same entry points:

```bash
cd labs/lab3_gemv
./run_sim.sh                 # self-checking testbench in Vivado's simulator (xsim)
./run_impl.sh                # Vivado out-of-context synthesis + place & route -> timing/resource reports
PART=xcvu47p-fsvh2892-2-e ./run_impl.sh     # same, on F2's device (AWS AMI)
```

HLS labs: `./run_hls.sh [csim|csynth|cosim|impl|package|all]`. Lab 9: see its README.

No AMD tools yet? Everything that simulates also runs with open-source tools, which is how
this course was verified: `SIM=verilator ./run_sim.sh`, `./run_csim_gcc.sh` (HLS C simulation
with plain g++), and the original cocotb testbenches (`pytest`). See
[docs/03](docs/03-setup-amd-tools.md#open-source-fallback).

## How to use this course

0. Going the AWS route? Do steps 1–5 of [docs/04-aws-setup.md](docs/04-aws-setup.md) first: the
   quota approvals can take days, and you can read docs/00–01 while you wait.
1. [docs/00-fpga-concepts.md](docs/00-fpga-concepts.md): the mental model (45 min)
2. [docs/01-systemverilog-crash-course.md](docs/01-systemverilog-crash-course.md): alongside Lab 0
3. Each lab's `README.md`, in order. Read the README, read the source (heavily commented), run it,
   then do at least one exercise. Breaking the RTL on purpose and watching the test catch it is
   the fastest way to learn.
4. [docs/02-llm-on-fpga-math.md](docs/02-llm-on-fpga-math.md): scaling the labs to real models and devices
5. [docs/06-next-steps.md](docs/06-next-steps.md): where to go after the course

| Lab | Hardware concepts | AMD tool skills | Time |
|---|---|---|---|
| [0](labs/lab0_counter/README.md) | clock, reset, registers vs logic | xsim batch flow, first OOC implementation | 1 h |
| [1](labs/lab1_mac/README.md) | signed math, bit growth | DSP48E2 inference, utilization report | 1 h |
| [2](labs/lab2_dot/README.md) | lanes, adder trees, pipelining, valid/ready | random-stall testbenches | 2 h |
| [3](labs/lab3_gemv/README.md) | streaming datapath, multi-stage pipeline | golden-vector testbenches | 2 h |
| [4](labs/lab4_silu/README.md) | ROM/BRAM, fixed point | `$readmemh` in synthesis, RAM inference | 1 h |
| [5](labs/lab5_tinyllm/README.md) | SoC: DMA, commands, perf counters | trace-driven verification | 2 h |
| [6](labs/lab6_timing/README.md) | critical paths, Fmax, scaling | timing reports, WNS, sweeps | 2 h |
| [7](labs/lab7_hls_gemv/README.md) | same engine, higher level | Vitis HLS: csim, csynth, II, co-sim | 2 h |
| [8](labs/lab8_hls_kernel/README.md) | memory-mapped accelerators | m_axi, s_axilite, DATAFLOW, IP export | 2 h |
| [9](labs/lab9_aws_f2/README.md) | host ↔ FPGA, PCIe, the coprocessor boundary | AWS HDK, CL integration, AFI, runtime | 4 h + build waits |

## Layout

```
common/quant.py          W4A8 numerics: the hardware/software contract + bit-exact golden GEMV
common/run_tb.sh         build + run a testbench (SIM=xsim default, or verilator)
common/run_impl.sh       Vivado OOC synth + P&R (common/vivado/impl_ooc.tcl)
common/hls_tb/           C++ helpers for HLS testbenches
common/hls_csim_shim/    AMD's open-source ap_int headers + hls::stream stand-in, for g++ csim only
docs/aws/                IAM policy for the instances' role (used in docs/04)
CLAUDE.md                context for Claude Code: commands, numerics contract, verification status
labs/labN_*/rtl, tb/     hardware and its SystemVerilog testbench
labs/lab5_tinyllm/       the model (numpy), "compiler", trace generator, training script (JAX)
labs/lab9_aws_f2/        AXI-Lite accelerator, F2 CL integration, Python host driver
extras/opensource_synth/ the Yosys + nextpnr synthesis lab from the first version of this course
```

## What was verified, and what wasn't

Verified here (Verilator 5.054, g++ 13, Yosys, cocotb 2.1): every testbench passes, including the
full 603-call trace through Lab 5's SoC and through Lab 9's AXI-Lite core; the HLS sources of Labs 7
and 8 pass C simulation bit-exactly; the Lab 9 host driver generates text against the RTL; the Lab 9
patch script was run on AWS's real CL_TEMPLATE and the result lints against AWS's `cl_ports.vh`.

**Not run (no Vivado/Vitis license or F2 instance in my build environment):** the xsim runs, every
Vivado/Vitis report, HLS synthesis/co-simulation, and Lab 9's build, AFI and on-hardware run. The
scripts use documented 2025.2 commands, but treat the first run of each as a shakedown. Where a
README quotes numbers, they come from the open-source runs; the Vivado tables are for you to fill in.
