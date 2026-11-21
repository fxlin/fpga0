# CLAUDE.md — fpga-llm-101

Hands-on course: FPGA design for LLM coprocessors, built around AMD Vivado/Vitis 2025.2, with
AWS F2 (Virtex UltraScale+ VU47P) as the only real hardware. The learner is an AI-infra / LLM-serving
engineer, new to FPGAs, with no physical board. The READMEs and `docs/` are the teaching material:
keep them accurate and in sync with the code.

Arc: counter → int8 MAC → streaming dot product → W4A8 GEMV engine (Lab 3) → SiLU LUT → a tiny
char-level LLM whose every matmul runs on the engine in simulation (Lab 5) → timing closure → the same
engine in Vitis HLS (Labs 7–8) → AXI-Lite wrapper + host driver on AWS F2 (Lab 9).

## Where things run

| Environment | What works |
|---|---|
| macOS laptop | no Vivado/Vitis (AMD doesn't ship them for macOS). Python, `SIM=verilator ./run_sim.sh` (Verilator ≥ 5.036), `pytest` (cocotb), `run_csim_gcc.sh` (written for Linux g++; untested with Apple clang) |
| AWS `fpga-dev` (r6i.2xlarge, FPGA Developer AMI ≥ 1.19.1) | everything except loading an AFI; see `docs/04-aws-setup.md` |
| AWS `fpga-run` (f2.6xlarge) | Lab 9 step 6 only |
| local x86 Linux/Windows with Vivado 2025.2 | Labs 0–8 on the default KU5P part (free license); `docs/03` |

## Commands

```bash
labs/labN_*/run_sim.sh                # self-checking SV testbench; SIM=xsim (default) | verilator
labs/labN_*/run_impl.sh               # Vivado OOC synth+impl; env PART (default xcku5p-ffvb676-2-e;
                                      #   F2: xcvu47p-fsvh2892-2-e), PERIOD ns (default 4.0)
labs/lab3_gemv: REG_PROD=0|1 ./run_sim.sh
labs/lab6_timing/run_sweep.sh         # PERIOD default 2.5; summarize.py turns RESULT lines into a table
labs/lab7_hls_gemv/run_hls.sh [csim|csynth|cosim|impl|package|all]   # Vitis HLS (vitis-run / v++)
labs/lab7_hls_gemv/run_csim_gcc.sh    # same C++ with g++ + AMD's open ap_int headers, no Vitis
labs/lab8_hls_kernel/run_hls.sh ...   # MAX_CALLS (default 9) limits co-sim
labs/lab9_aws_f2/run_sim.sh           # N_RUN calls through the AXI-Lite core (default 27)
pytest                                # optional cocotb tests (test_*_runner in labs/)
```

The run scripts regenerate their inputs first (`gen_vectors.py`, `gen_silu_rom.py`,
`make_trace.py`) into `build/` (gitignored). Generators are deterministic. Never commit `build/`.

## The numerics contract (don't break it)

`common/quant.py` is the single source of truth. Every RTL, HLS and host path must match its
golden model bit-for-bit:
- weights: int4, groups of G=32 along K, per-group scale stored as a uint16 mantissa
  `m = round(s / S * 2^15)` (`SCALE_SHIFT=15`) plus one float per-tensor `S`
- activations: int8, one scale per vector
- datapath: per-group int psum (24-bit) × m, accumulated in 48 bits (`ACC_W=48`); P=16 lanes per beat
- packing: lane 0 in the LSBs; the group scale rides on the group's last beat

Lab 5 replays 603 GEMV calls (20 tokens). Any change to the engine must keep 0 mismatches there,
in Lab 9's AXI-Lite replay, and in Lab 8's g++ csim (463,372 beats).

## Verification status

- **Run and passing (open-source tools):** all SV testbenches under Verilator 5.054, Labs 7–8 g++
  csim, 7 cocotb tests (incl. the Lab 9 host driver against the RTL), Yosys synthesis of
  `llm_accel_axil`, and `apply_to_cl.py` on AWS's real CL_TEMPLATE plus a lint against `cl_ports.vh`.
- **Never run:** xsim, every Vivado/Vitis step, the AWS CL build, AFI creation, and the F2 run.
  The first real run of each is a shakedown. When one runs, fix what breaks, replace the "not run"
  notes, and fill the READMEs' Vivado tables with measured numbers.

## Conventions

- Testbenches self-check and must print `TEST PASSED`; `common/run_tb.sh` greps for it.
- SystemVerilog TB trap: a declaration *with initializer* inside a loop in an `initial` block is
  static (evaluated once). Declare, then assign. Use `task automatic`. Already bit us twice.
- `common/vivado/impl_ooc.tcl` prints one `RESULT key=value ...` line (`Fmax=`, not `Fmax~`);
  `lab6_timing/summarize.py` parses it.
- Vitis HLS `.cfg` files: comments on their own lines, never trailing.
- RTL must also pass Verilator lint (`-Wall`) and stay Yosys-compatible (no `parameter string`).
- Docs are numbered `docs/00–06`; cross-links use GitHub heading anchors. Keep them valid.
- Prose: concise, technically precise, concrete numbers. Recompute any arithmetic (costs,
  throughput, bit widths) before writing it. AWS/AMD facts (prices, quotas, versions, licenses)
  change: cite the source and date, and say plainly what wasn't verified.

## Known gotchas

- Verilator UNOPTFLAT on packed-array adder trees: use an `always_comb` in-place reduction.
- Signed ROM index: index with `x_q[7:0]`, not a signed `x_q`.
- Ubuntu 24.04 (the AMI) rejects `pip install --user`: use `apt install python3-numpy`.
- AWS: new accounts need the Paid plan; default vCPU quotas are Standard 5 and F 0;
  `create_afi.py` needs `ec2:DescribeInstanceTypeOfferings` (`docs/aws/fpga-dev-role-policy.json`).
- Vivado 2025.2 xsim needs AMD patch AR000039913; the FPGA Developer AMI ships it from 1.19.1 on.
- Licensing: ≤ 2025.2 the free edition covers KU5P; 2026.1+ free tier (BASIC) excludes Virtex
  UltraScale+, so VU47P builds happen on the AWS AMI.

## Open items

- First real runs of the AMD/AWS flows (see Verification status).
- Offered but not done: PowerShell/.bat versions of the run scripts for native Windows.
