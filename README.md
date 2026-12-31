# FPGA Programming 101, for LLM people (AMD toolchain edition)

A hands-on course and accelerator codebase that goes from "what is a flip-flop" to **real LLM
decode and prefill accelerators running on AMD Alveo U50 and AWS EC2 F2 (`VU47P`) FPGAs**, using
AMD Vivado/Vitis (simulation, synthesis, place & route, timing, HLS), Vitis/XRT, and the AWS F2
Hardware Development Kit (HDK).

```
Track 1 · FPGA Basics (labs/lab00_* – labs/lab10_*, room up to lab19)
  Part A · RTL in Vivado
    Lab 00  counter          clocks, registers, self-checking testbenches, first Vivado implementation
    Lab 01  MAC              signed arithmetic, bit growth, DSP slices
    Lab 02  dot product      P lanes, adder trees, pipelines, valid/ready streaming + backpressure
    Lab 03  W4A8 GEMV        the LLM decode workhorse: int4 weights, group scales, 48-bit accumulators
    Lab 04  SiLU LUT         nonlinear functions as ROMs, fixed point, block RAM
    Lab 05  timing closure   reading Vivado timing reports, pipelining for Fmax, resource scaling
  Part B · HLS & Production AXI4 Kernel (Alveo U50)
    Lab 06  GEMV in HLS      same engine in ~60 lines of C++: csim, csynth, co-sim, compare with RTL
    Lab 07  AXI4 HBM kernel  production m_axi + s_axi_control kernel (HLS & RTL), 603-call LLM on Alveo U50
  Part C · Cloud FPGA on AWS F2
    Lab 08  AWS F2 HBM2      port Lab 07's U50 kernel to F2 xdma_shell (16 GiB HBM2 + XDMA), AFI, Python host
  Part D · Scaling up: multi-PC HBM decode & systolic prefill
    Lab 09  scaled HBM GEMV  dense 512b packing (4.125 b/w), 8×P=16 row bank, 4-PC HBM2 (52.2 GB/s U50 / 56.0 GB/s F2)
    Lab 10  systolic GEMM    build-time N×N W4A8 systolic kernel (URAM + HBM, LUT vs. DSP48E2, 322 MHz / 321 GOPS U50)

Track 2 · Mini-NPU Trajectory (labs/lab20_*+)
    Lab 20  MXU              double-buffered w_shadow + PIPE_CTRL + runtime W8A8 Attention (358 MHz, 625 GOPS U50)
    Lab 21  VPU + requant    6-op N-lane fixed-point VPU + MXU + cmd_sram sequencer (300 MHz U50, 1-launch MLP + Attn)
    Lab 22  sequencer + ISA  (planned) 256b descriptor sequencer + Python compiler, full TinyLLM in 1 ap_start
```

Forward Mini-NPU roadmap (`Lab 20` → `Lab 23`): **[PLAN-npu-roadmap.md](PLAN-npu-roadmap.md)**.

The tiny LLM (115K parameters, trained on Shakespeare) generates
`'ROMEO:\nWhy, then the pardon the strangled and the strains,\nAnd then'`, and every one of its
603 matrix-vector products runs bit-exactly on hardware (both Alveo U50 and AWS F2) against the
numpy reference in `common/quant.py`.

## Where to run it

| | Local x86 Linux machine | Local Alveo U50 (`akita-fpga-va`) | AWS EC2 F2 |
|---|---|---|---|
| Tools | Vivado + Vitis **2025.2** (+ free Vivado-for-Alveo license for U55C) | Vitis **2022.1** + XRT (`xilinx_u50_gen3x16_xdma_5_202210_1`) | FPGA Developer AMI ≥ 1.19.1 (Vivado/Vitis **2025.2**, VU47P license included) |
| Machine | ≥ 32 GB RAM (64 recommended), ~200 GB disk, Ubuntu/RHEL | Physical Alveo U50 (`xcu50-fsvh2104-2-e`, 8 GiB HBM2) | `r6i.2xlarge` / `r8a.4xlarge` for builds; `f2.6xlarge` ($1.98/h) to run AFIs |
| What runs | Labs 00–10, 20–21 sim + OOC P&R (`xcu55c-fsvh2892-2L-e` or `xcku5p-ffvb676-2-e`) | Labs 07, 09, 10, 20, 21 `.xo`/`.xclbin` builds & silicon benchmarks (`u50/`) | Labs 08–09, 20 `xdma_shell` HBM2 CL builds, AFIs, and silicon benchmarks (`f2/`) |
| Cost | $0 for tools | Owned card | **≈ $25–40** for the full course if instances are stopped when idle |

Setup for both paths: **[docs/PLAYBOOK-setup-amd-tools.md](docs/PLAYBOOK-setup-amd-tools.md)**.
AWS from zero (account, budget, quotas, IAM role, instances, teardown, plus the cost breakdown
and traps): **[docs/PLAYBOOK-aws-setup.md](docs/PLAYBOOK-aws-setup.md)**.

Why 2025.2 and not the newest release: it's the version on AWS's current FPGA Developer AMI, and
it's the last release under the old licensing. From 2026.1, Vivado's free tier limits the simulator
and excludes Virtex UltraScale+ parts like F2's.

## Run

Every lab has the same entry points:

```bash
cd labs/lab03_gemv
./run_sim.sh                 # self-checking testbench in Vivado's simulator (xsim)
./run_impl.sh                # Vivado OOC synth + P&R (default U55C: xcu55c-fsvh2892-2L-e)
PART=xcvu47p-fsvh2892-2-e ./run_impl.sh     # same, on AWS F2's VU47P (AWS AMI)
PART=xcku5p-ffvb676-2-e ./run_impl.sh       # smaller KU5P fallback (no Alveo license)
```

HLS labs (Labs 6–7): `./run_hls.sh [csim|csynth|cosim|impl|package|all]`. Full HBM/U50/F2
kernels (Labs 7–10): see each lab's `README.md`.

No AMD tools yet? Everything that simulates also runs with open-source tools, which is how
this course was verified: `SIM=verilator ./run_sim.sh` (and `./run_kernel_sim.sh` in Lab 10),
`./run_csim_gcc.sh` (HLS C simulation with plain g++), and the cocotb testbenches (`pytest`). See
[PLAYBOOK-setup-amd-tools](docs/PLAYBOOK-setup-amd-tools.md#open-source-fallback).

**cocotb** ([cocotb.org](https://www.cocotb.org)) is a Python library for writing testbenches. It
generates no RTL: the simulator (Verilator here) runs the SystemVerilog design and loads cocotb as
a plug-in, and your Python coroutines read and write the design's ports (`dut.in_valid.value = 1`)
and wait on clock edges (`await RisingEdge(dut.clk)`). The expected results come straight from
numpy. Eight suites have a `test_*.py`: Labs 0–4 and Lab 10 mirror each lab's SystemVerilog
testbench, and `extras/f2_axil_bram` / `extras/f2_labs_workbench` run the Python host drivers live
against the RTL. Run one with `pytest labs/lab02_dot`, or all with `pytest`. They are optional and
cannot run under xsim, so the SystemVerilog testbenches remain the reference.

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

Open-source HLS compilers exist (Bambu, Google's XLS, EPFL's Dynamatic), but Labs 6–7 are written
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
6. [docs/04-axi.md](docs/04-axi.md): the AXI on-chip bus (AXI4, AXI4-Lite, AXI4-Stream), before Labs 7–9
7. [docs/05-hbm.md](docs/05-hbm.md): accessing HBM from an FPGA (U55C / AWS F2 and Alveo V80)
8. [docs/06-fpga-timing.md](docs/06-fpga-timing.md): static timing analysis, Fmax ceilings, OOC vs. silicon, and clock domains
9. [docs/07-aws-f2.md](docs/07-aws-f2.md): AWS EC2 F2 shell architecture, AFIs, control vs. DMA data plane, and cloud vs. local FPGAs (before Lab 8)
10. [docs/08-systolic-arrays.md](docs/08-systolic-arrays.md): systolic array & MXU architecture (WS/OS/IS dataflows, square vs. rectangular sizing, double-buffering, W4A8/W8A8, FPGA physical timing) — alongside Labs 10 and 20
11. [docs/99-next-steps.md](docs/99-next-steps.md) & [PLAN-npu-roadmap.md](PLAN-npu-roadmap.md): post-course skills and the Lab 20–23 Mini-NPU architecture plan

Playbooks & findings:
- Playbooks: [setup AMD tools](docs/PLAYBOOK-setup-amd-tools.md) · [AWS setup](docs/PLAYBOOK-aws-setup.md) · [buying hardware](docs/PLAYBOOK-buying-hardware.md)
- Architecture & tutorials: [F2 vs U50 comparison](docs/FINDING-f2-vs-u50-comparison.md) · [DSP48E2 vs DSP58 deep dive](docs/FINDING-u55c-dsp-tutorial.md) · [FPGA accelerator design space](docs/FINDING-fpga-accelerator-design-space.md) · [multi-FPGA interconnect](docs/FINDING-fpga-interconnect.md)
- Hardware run reports: [AWS F2 & U50 bring-up (2026-12-24)](docs/FINDINGS-2026-12-24-aws-f2-run.md) · [U50 systolic GEMM LUT vs DSP & 322 MHz (2026-12-29)](docs/FINDINGS-2026-12-29-u50-systolic-gemm.md)

| Lab | Hardware concepts | AMD tool skills | Time |
|---|---|---|---|
| [0](labs/lab00_counter/README.md) | clock, reset, registers vs logic | xsim batch flow, first OOC implementation | 1 h |
| [1](labs/lab01_mac/README.md) | signed math, bit growth | DSP48E2 inference, utilization report | 1 h |
| [2](labs/lab02_dot/README.md) | lanes, adder trees, pipelining, valid/ready | random-stall testbenches | 2 h |
| [3](labs/lab03_gemv/README.md) | streaming datapath, multi-stage pipeline | golden-vector testbenches | 2 h |
| [4](labs/lab04_silu/README.md) | ROM/BRAM, fixed point | `$readmemh` in synthesis, RAM inference | 1 h |
| [5](labs/lab05_timing/README.md) | critical paths, Fmax, scaling | timing reports, WNS, sweeps | 2 h |
| [6](labs/lab06_hls_gemv/README.md) | same engine, higher level | Vitis HLS: csim, csynth, II, co-sim | 2 h |
| [7](labs/lab07_axi_kernel/README.md) | production AXI4 HBM kernel (HLS & RTL) | m_axi, s_axi_control, DATAFLOW, Vitis/XRT on Alveo U50 | 3 h |
| [8](labs/lab08_aws_f2/README.md) | AWS F2 HBM2 streaming + host XDMA, 128→512b bridge | AWS HDK `cl_dram_hbm_dma`, `xdma_shell`, AFI, runtime | 4 h + build waits |
| [9](labs/lab09_hbm_gemv/README.md) | dense 512b packing (`4.125 b/w`), `8×16` BRAM row bank, 4-PC HBM2 (`52.2 GB/s` U50 / `56.0 GB/s` F2) | reusable 512b AXI4 DMA, 1-to-1 `HBM[0..4]` U50 & 5-PC F2 link | 3 h |
| [10](labs/lab10_systolic_gemm/README.md) | build-time $N \times N$ W4A8 systolic GEMM kernel (`URAM288` + HBM2, LUT vs. `DSP48E2`, `322 MHz` U50) | `package_xo` parameter baking, SLR1 placement, boundary pipelining, thermal soak | 3 h |
| [20](labs/lab20_mxu/README.md) | double-buffered `w_shadow` MXU, column-skewed `load_w`, `PIPE_CTRL`, runtime `W8A8` (`358 MHz`, `625 GOPS` U50) | wave-pipelined swap, 2-level control fanout tree, mixed-precision `DSP48E2` | 3 h |
| [21](labs/lab21_vpu/README.md) | `N`-lane fixed-point VPU (`RMSNorm`, `SwiGLU`, `RoPE`, `Softmax`, `Add`, `Dequant/Req`), `tok_amax` on-chip scale tracking, `cmd_sram` sequencer (`300 MHz` U50) | LZC-normalized ROM LUTs, balanced 4-way reduction trees, 2-stage barrel shifters, 1-`ap_start` MXU+VPU | 4 h |

## Layout

```
common/quant.py          W4A8 numerics: the hardware/software contract + bit-exact golden GEMV
common/run_tb.sh         build + run a testbench (SIM=xsim default, or verilator)
common/run_impl.sh       Vivado OOC synth + P&R (common/vivado/impl_ooc.tcl)
common/hls_tb/           C++ helpers for HLS testbenches
common/hls_csim_shim/    AMD's open-source ap_int headers + hls::stream stand-in, for g++ csim only
common/tinyllm/          tiny LLM (numpy), W4A8 "compiler", 603-call trace generator, JAX training script
docs/aws/                IAM policy for the instances' role (used in PLAYBOOK-aws-setup.md)
AGENTS.md                agent guide: hosts, commands, numerics contract, verification status
PLAN-npu-roadmap.md      roadmap from Lab 20's MXU to a programmable LLM NPU (Labs 20–23)
labs/labN_*/rtl, tb/     hardware and its SystemVerilog testbench
labs/lab07_axi_kernel/   production AXI4 HBM kernel (HLS + RTL tracks) + Alveo U50 XRT deployment
labs/lab08_aws_f2/       AWS F2 HBM2 streaming + XDMA CL (`cl_dram_hbm_dma`), 128→512b bridge, host driver
labs/lab09_hbm_gemv/     scaled-up BS=1 GEMV: dense 512b interleaved scales, 8×16 BRAM row bank, 4-PC HBM2
labs/lab10_systolic_gemm/ build-time N×N W4A8 systolic GEMM kernel (URAM + HBM2, U50 Vitis + interactive demo)
labs/lab20_mxu/          double-buffered W4A8/W8A8 MXU (358 MHz, 625 GOPS U50 / 2,040 GOPS F2 N=64)
labs/lab21_vpu/          6-op N-lane fixed-point VPU + MXU + cmd_sram sequencer (300 MHz U50, 1-launch MLP + Attn)
extras/f2_axil_bram/     archived BAR0-only BRAM prototype (superseded by Lab 8 HBM2 + XDMA)
extras/opensource_synth/ the Yosys + nextpnr synthesis lab from the first version of this course
```

## What was verified, and what wasn't

- **Open-source (macOS / Linux, Verilator 5.054, g++, cocotb 2.1, Yosys):** all SV testbenches
  (Labs 00–05, 07–10, 20–21 across `N = 4..64` and `USE_DSP = 0|1`,
  `extras/f2_axil_bram`), Labs 06–07 g++ csim, all 10 cocotb suites (`pytest`), and Yosys synthesis of
  `llm_accel_axil`.
- **AMD tools (`minibox`, Vivado/Vitis 2025.2, KU5P):** Labs 0–4 xsim + OOC impl at `4.0 ns`, Lab 5
  timing sweep at `2.5 ns`, Lab 6 HLS `csim`/`csynth`/`impl` (`WNS +1.606 ns`), and Lab 7 HLS
  `csynth`/`impl` (`WNS +1.162 ns`).
- **Real Alveo U50 silicon (`akita-fpga-va`, Vitis 2022.1 + XRT, 0 mismatches across every run):**
  - **Lab 7** HLS 1× kernel (`200 MHz`, `WNS +0.055 ns`): 603/603 GEMVs, `1.689 ms/tok`.
  - **Lab 9** 4-PC 512b RTL kernel (`225 MHz`, `WNS +0.055 ns`, `33.5k` LUT): **`52.16 GB/s`**
    (`90.6%` of 4-PC peak @ `229,376 × 8,192`).
  - **Lab 10 / Lab 20** `N = 32` systolic GEMM / double-buffered MXU (`26` `URAM288`, `0` BRAM;
    [findings](docs/FINDINGS-2026-12-29-u50-systolic-gemm.md)): Lab 10 `USE_DSP=1` (`322 MHz`,
    `321.3 GOPS` 5-min soak @ `74 °C` / `19.6 W`); Lab 20 double-buf + `W8A8` (**`358 MHz`**,
    **`624.9 GOPS`** W4A8 / **`602.2 GOPS`** W8A8, `8,338` LUT / `1,061` `DSP48E2`).
  - **Lab 21** integrated MXU + 6-op VPU + `cmd_sram` sequencer (**`300 MHz`**, `WNS +0.010 ns`,
    `44,559` LUT / `1,284` `DSP48E2` / `26` `URAM288` / `21` `BRAM36`): 1-`ap_start` on-chip W4A8
    SwiGLU MLP (`0.163 ms` / `154.5 GOPS` @ `32×256×512`) + W8A8 Causal Attention (`0.066 ms`, `0`
    HBM spills, `0` mismatches).
- **Real AWS EC2 F2 silicon (`f2.6xlarge`, VU47P, Vivado 2025.2, 0 mismatches across every run):**
  - **`cl_labs_0_4`** (`agfi-0b7f90b2ffb3eb6cd`, `250 MHz`) and archived BAR0 **`cl_llm`**
    (`agfi-01fa4923685e667cd`, 603/603, `7.67 ms/tok`).
  - **Lab 8 `cl_llm_hbm`** (`agfi-02a56e2a548e5a798`, `xdma_shell`, 16 GiB HBM2): 603/603 GEMVs,
    `2.156 ms/tok` ([findings](docs/FINDINGS-2026-12-24-aws-f2-run.md)).
  - **Lab 9** 5-port HBM2 (`agfi-03816399797120efc`, `250/450 MHz`): **`56.00 GB/s`** (`97.2%` of
    4-PC peak @ `458,752 × 8,192` = 3.76B int4 weights, `8–10 W` `Vccint`).

**Not run:** Lab 6 `cosim`/`package`, Lab 7 Vitis `csim`/`cosim`/`package`, `extras/u50_bitstream`
(raw non-Vitis bitstream flow), and Windows PowerShell/.bat wrappers. Treat the first real run of
each as a shakedown.
