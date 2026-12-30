# CLAUDE.md — fpga-llm-101

Hands-on course: FPGA design for LLM coprocessors, built around AMD Vivado/Vitis 2025.2, with
AWS F2 (Virtex UltraScale+ VU47P) as the only real hardware. The learner is an AI-infra / LLM-serving
engineer, new to FPGAs, with no physical board. The READMEs and `docs/` are the teaching material:
keep them accurate and in sync with the code.

Arc: counter → int8 MAC → streaming dot product → W4A8 GEMV engine (Lab 3) → SiLU LUT → a tiny
char-level LLM whose every matmul runs on the engine in simulation (Lab 5) → timing closure → the same
engine in Vitis HLS (Labs 7–8) → AXI-Lite wrapper + host driver on AWS F2 (Lab 9) → 2D
weight-stationary systolic GEMM array for prefill/batching (Lab 10).

## Where things run

| Environment | What works |
|---|---|
| macOS laptop | no Vivado/Vitis (AMD doesn't ship them for macOS). Verilator 5.054 (Homebrew) and a venv at `.venv/` (`source .venv/bin/activate`): `./run_sim.sh` (falls back to Verilator when `xvlog` is absent), `pytest` (cocotb), `run_csim_gcc.sh` (passes with Apple clang 16), `extras/opensource_synth` |
| `minibox` (local x86 Linux, `ssh minibox`) | Labs 0–8 with Vivado/Vitis 2025.2 (currently has KU5P device files installed; pass `PART=xcku5p-ffvb676-2-e`), plus Verilator 5.054; see "minibox" below |
| AWS `fpga-dev` (r6i.2xlarge, FPGA Developer AMI ≥ 1.19.1) | everything except loading an AFI (`PART=xcvu47p-fsvh2892-2-e`); see `docs/PLAYBOOK-aws-setup.md` |
| AWS `fpga-run` (f2.6xlarge) | Lab 9 step 6 only |
| local x86 Linux/Windows with Vivado 2025.2 | Labs 0–8 on the default **Alveo U55C** (`xcu55c-fsvh2892-2L-e`, free Vivado-for-Alveo license) or KU5P fallback (`PART=xcku5p-ffvb676-2-e`); `docs/PLAYBOOK-setup-amd-tools.md` |

## minibox (the local AMD-tools machine)

Ubuntu 22.04.5, 40 threads, 62 GB RAM. Set up 2026-11-21. Reach it with `ssh minibox`.

- **AMD tools:** Vivado + Vitis 2025.2 (free edition, Kintex UltraScale+ devices only, 76 GB) at
  `/tools/Xilinx/2025.2`. `/tools/Xilinx` is a symlink to `/mnt/data/Xilinx` (the NVMe data disk;
  `/` is too small). No VU47P: F2 builds stay on AWS. The AR000039913 xsim patch is not applied
  and no testbench has needed it.
- **Open-source tools:** Verilator 5.054 built from source into `/usr/local` (source in
  `~/build_tools/verilator`); Python venv at `~/workspace-fpga/venv` (numpy, cocotb, pytest, yowasp).
- **Environment:** `source ~/workspace-fpga/env.sh` activates the venv and sources both
  `settings64.sh` files. `~/.bashrc` is untouched, so every new shell needs it.
- **Repo:** `~/workspace-fpga/fpga0` is a plain rsync copy of the Mac's working tree, not a git
  remote. Push edits before running:
  `rsync -a --exclude build/ --exclude sim_build/ --exclude .venv/ ./ minibox:workspace-fpga/fpga0/`
- **Run from the Mac:**
  `ssh minibox 'source ~/workspace-fpga/env.sh && cd ~/workspace-fpga/fpga0/labs/lab0_counter && ./run_impl.sh'`
  Lab 0's `run_impl.sh` takes about 2 minutes, nearly all fixed Vivado overhead.
- **Viewing results:** the Vivado GUI needs a display (minibox's desktop, or a Windows Vivado
  2025.2 opening a copied `build/impl/<top>/routed.dcp`). X11 forwarding from the Mac is not set up.
- **Do not rerun AMD's `installLibs.sh`:** its `libc6-dev-i386` step pulls in `gcc-multilib`, which
  makes apt remove the machine's aarch64 cross compilers (`gcc`/`g++-aarch64-linux-gnu` 11 and 7).
  It has already run once and the compilers were restored afterwards.
- **Installer leftovers:** `/mnt/data/Xilinx-installer/` (unpacked web installer and the batch
  config `vitis_ku5p.cfg`, reusable to add devices with `xsetup -b Add`).

## Commands

```bash
labs/labN_*/run_sim.sh                # self-checking SV testbench; SIM=xsim (default; Verilator if no xvlog) | verilator
labs/labN_*/run_impl.sh               # Vivado OOC synth+impl; env PART (default U55C: xcu55c-fsvh2892-2L-e;
                                      #   AWS F2: xcvu47p-fsvh2892-2-e; KU5P fallback: xcku5p-ffvb676-2-e), PERIOD ns (default 4.0)
labs/lab3_gemv: REG_PROD=0|1 ./run_sim.sh
labs/lab5_timing/run_sweep.sh         # PERIOD default 2.5; summarize.py turns RESULT lines into a table
labs/lab6_hls_gemv/run_hls.sh [csim|csynth|cosim|impl|package|all]   # Vitis HLS (vitis-run / v++)
labs/lab6_hls_gemv/run_csim_gcc.sh    # same C++ with g++ + AMD's open ap_int headers, no Vitis
labs/lab7_axi_kernel/run_rtl_sim.sh   # 603-call AXI4 sim of 1x RTL kernel (run_rtl_4x_sim.sh for 4x 512b)
labs/lab7_axi_kernel/run_csim_4x_gcc.sh # 603-call g++ csim of 4x row-parallel 512b HLS kernel
labs/lab7_axi_kernel/run_hls.sh ...   # HLS kernel; MAX_CALLS (default 9) limits co-sim
labs/lab8_aws_f2/run_sim.sh           # 128->512b bridge + Lab 7 1x kernel (KERNEL=hls|rtl) vs. 512b HBM model
labs/lab8_aws_f2/run_sim_4x.sh        # bridgeless 512b F2 wrapper + Lab 7 4x RTL kernel (603 calls)
labs/lab9_hbm_gemv/run_sim.sh         # 4-PC 512b dense-packed HBM GEMV (LARGE=1 adds 4096x4096 Llama proj)
labs/lab10_systolic_gemm/run_sim.sh   # NxN weight-stationary systolic GEMM (GENERICS="N=8")
labs/lab10_systolic_gemm/run_kernel_sim.sh # W4A8 HBM+SRAM systolic kernel (N=4|8|16|32|64, USE_DSP=0|1)
extras/f2_axil_bram/run_sim.sh        # archived BAR0-only BRAM prototype (N_RUN default 27)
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

- **Run and passing (open-source tools):** all SV testbenches under Verilator 5.054 (Labs 0–5, 9,
  and Lab 10 `N=4`/`N=8`), Labs 7–8 g++ csim, 8 cocotb tests (incl. the Lab 9 host driver against
  the RTL and Lab 10 systolic GEMM), Yosys synthesis of `llm_accel_axil`, and `apply_to_cl.py` on
  AWS's real CL_TEMPLATE plus a lint against `cl_ports.vh`.
- **Run and passing (AMD tools, 2026-11-21, Vivado/Vitis 2025.2 on minibox, KU5P, without the
  AR000039913 xsim patch):** all SV testbenches under xsim (Labs 0–5, 9, and Lab 3 with
  `REG_PROD=1` and `0`); `run_impl.sh` for Labs 0–4 and 9 at 4.0 ns (Lab 0: WNS 3.380 ns, 6 LUT,
  8 FF; Lab 3 P=16: WNS 0.876 ns, 724 LUT, 528 FF, 1 DSP; Lab 9 `llm_accel_axil`: WNS 0.994 ns,
  1,053 LUT, 1,124 FF, 19 RAMB36, 1 DSP); the Lab 6 sweep at 2.5 ns (table in its README); Lab 7
  `run_hls.sh csim`, `csynth` and `impl` (WNS 1.606 ns); Lab 8 `csynth` and `impl` (WNS 1.162 ns).
  The measured numbers live in the lab READMEs; rerun and update them if the RTL changes.
- **Run and passing (AWS `fpga-dev` r8a.4xlarge, FPGA Developer AMI 1.19.2, Vivado 2025.2,
  2026-12-12):** VU47P OOC builds at 4.0 ns (Lab 0: WNS 2.813 ns; Lab 9 `llm_accel_axil`:
  WNS 0.632 ns, 1,052 LUT, 19 RAMB36, 1 DSP; the `extras/impl_bench` N-sweep, table in its
  README); `cl_llm_smoke_test` in AWS's sim environment (aws-fpga v2.4.1, TEST PASSED first
  try); the CL DCP build (`--mode small_shell`, 8 min 41 s on that box, post-route slack
  +0.683 ns on the 250 MHz `clk_main_a0`); AFI creation (**afi-0afc42f10b8283a7f** /
  **agfi-0ba479ccc6db0c540**, state `available`, S3 bucket `fpga-llm-101-afi-356648481585`).
- **Run and passing (AWS `projectx` `us-west-2`, AMI 1.19.4 / Vivado 2025.2, 2026-12-24 — full report in
  [`docs/FINDINGS-2026-12-24-aws-f2-run.md`](docs/FINDINGS-2026-12-24-aws-f2-run.md)):**
  - **Real `f2.6xlarge` — `cl_llm` (Lab 9, `small_shell`, BRAM + OCL @ 250 MHz):**
    `afi-07660c25047c9812d` / **`agfi-01fa4923685e667cd`** (build 600 s, WNS `+0.683 ns`, AFI 13m10s,
    load 6.405 s). **603/603 GEMV calls, 0 mismatches**, exact Shakespeare text, engine 6,979 cycles
    (`27.9 µs/tok`), wall `7.67 ms/tok`; Exercise 1 PCIe benchmark: `peek=2.025 µs`, `poke=0.997 µs`.
  - **Real `f2.6xlarge` — `cl_labs_0_4` (Labs 0/1/2/4 workbench, `small_shell`):**
    `afi-099cc680d0e5d33d2` / **`agfi-0b7f90b2ffb3eb6cd`** (build 582 s, WNS `+0.711 ns`, AFI 13m06s,
    load 6.386 s). **ALL LABS 0/1/2/4 PASSED**, measured `clk_main_a0 = 250.00 MHz`.
  - **Real `f2.6xlarge` — `cl_llm_hbm` (Lab 8 HLS kernel, `xdma_shell`, 16 GiB HBM2 + XDMA @ 250 MHz):**
    `afi-0ca21aca75fb2f4b5` / **`agfi-02a56e2a548e5a798`** (build 33m30s, WNS `+0.018 ns`, WHS
    `+0.006 ns`, AFI 19m28s, load 28.193 s). **603/603 GEMV calls, 0 mismatches**, `dbg=0x00000000`,
    weights `0.08 ms` warm / `0.18 ms` cold, engine 82,461 cyc (`329.8 µs/tok`), kernel wait
    `0.480 ms/tok` pure (`53.3 µs/call`), wall `2.156 ms/tok` pure / `2.434 ms/tok` verified.
  - **Real Alveo U50 (`akita-fpga-va`, Vitis 2022.1, 200 MHz) — `labs/lab7_axi_kernel/u50/`:**
    exact same 33 Lab 8 HLS Verilog files (build 46m21s, WNS `+0.055 ns`). **603/603 GEMV calls,
    0 mismatches**, kernel wait `0.618 ms/tok` pure (`68.7 µs/call`), wall `1.689 ms/tok` pure /
    `2.066 ms/tok` verified.
  - **Real Alveo U50 (`akita-fpga-va`, Vitis 2022.1, 225 MHz, 2026-12-28) — `labs/lab9_hbm_gemv/u50/`:**
    4-PC 512-bit dense-packed RTL kernel (`gemv_hbm_kernel.xclbin`, `HBM[0..4]`, build `50m57s`,
    `WNS +0.055 ns`, `WHS +0.009 ns`, 0 failing endpoints; kernel-only `33,524` LUT / `16,944` FF /
    `8` RAMB36 / `32` DSP48E2). **0 mismatches** across `256×4096` through `229376×8192`:
    `4096×4096` in `215.9 µs` (**40.08 GB/s**), `131072×8192` in `10.702 ms` (**51.73 GB/s**),
    `229376×8192` (968.9 MB) in `18.574 ms` (**52.16 GB/s** = **90.6%** of 4-PC HBM2 peak).
  - **Real `f2.6xlarge` (VU47P, Vivado 2025.2, 250 MHz, 2026-12-29) — `labs/lab9_hbm_gemv/f2/`:**
    5-port HBM2 `xdma_shell` CL (`PC15` I/O + `PC14..PC11` weights, `cl_lab9_hbm_smoke_test` passed
    in HDK `xsim` in `16m24s` with 0 errors), **`afi-0352de4d7f40a3384`** /
    **`agfi-03816399797120efc`** (build `54m44s`, `clk_main_a0` `WNS +0.038 ns`, 450 MHz HBM2
    `WNS +0.005 ns`, `WHS +0.000 ns`, 0 failing endpoints; AFI `22m51s`, load `31.187 s`). **0
    mismatches** and 0 AXI errors across all 10 shapes (`256×4096` through `458752×8192` = 1.94 GB,
    `Vccint` `8–10 W`): `4096×4096` in `158 µs` HW / `163 µs` wall (**54.81 / 53.16 GB/s**),
    `229376×8192` in `17.305 ms` (**55.99 GB/s**), `458752×8192` (3.76B weights, 1,937.8 MB) in
    `34.603 ms` HW / `34.609 ms` wall (**56.00 / 55.99 GB/s** = **97.2%** of 4-PC 57.6 GB/s peak).
  - **Real Alveo U50 (`akita-fpga-va`, Vitis 2022.1, 225–322 MHz, 2026-12-29) — `labs/lab10_systolic_gemm/u50/`:**
    build-time-parameterized `N=32, SRAM_DEPTH=4096` W4A8 systolic GEMM kernel (`HBM[0]` weights +
    `HBM[1]` staging into `26` `URAM288`s, `0` BRAM; full report in
    `docs/FINDINGS-2026-12-29-u50-systolic-gemm.md`), verified **0 mismatches** across
    `16×8192×8192`, `32×4096×4096`, `64×2048×2048`, `128×1024×1024` in both `0x7` and pure-SRAM
    `0x1→0x2→0x4` modes:
    - `USE_DSP=1` @ **322 MHz** (pipelined `OREG`+`S3`+`sys_w_in_q`, `SLR0`, `61m12s`): **`5,380` LUT** /
      `14,255` FF / `84` CARRY8 / `26` URAM / **`1,060` DSP48E2**, `17.04 W` board (`5.94 W` `Vccint`);
      `32×4096×4096` in `7.14 ms` (`150.3 GOPS`), `128×1024×1024` in `0.837 ms` (**`320.6 GOPS`**).
    - `USE_DSP=1` @ 225 MHz (`SLR0`, `52m49s`): `WNS +0.071 ns` kernel, `5,413` LUT / `1,060` DSP48E2, `236.8 GOPS` @ `T=128`.
    - `USE_DSP=0` @ 225 MHz (`SLR1`, `49m11s`): `WNS +0.252 ns` kernel, `56,004` LUT / `7,068` CARRY8 / `36` DSP48E2, `236.2 GOPS` @ `T=128`.
  - **`akita-fpga-va` AWS HDK `xsim` offload:** all 4 Shell-BFM tests PASSED (`cl_llm` cold 81 s,
    `cl_labs_0_4` warm 20 s, `cl_llm` warm 20 s, `cl_llm_hbm` 2-stack HBM2+XDMA 16m04s vs 14m00s AWS).
- **Never run:** Lab 7 cosim/package, Lab 8 Vitis csim/cosim/package, and `extras/u50_bitstream`
  (raw RTL bitstream flow; Lab 8 Vitis `.xclbin` flow is verified above).
  The first real run of each is a shakedown. When one runs, fix what breaks, replace the "not run"
  notes, and fill the READMEs' Vivado tables with measured numbers.

## Conventions

- Testbenches self-check and must print `TEST PASSED`; `common/run_tb.sh` greps for it.
- SystemVerilog TB trap: a declaration *with initializer* inside a loop in an `initial` block is
  static (evaluated once). Declare, then assign. Use `task automatic`. Already bit us twice.
- `common/vivado/impl_ooc.tcl` prints one `RESULT key=value ...` line (`Fmax=`, not `Fmax~`).
  Its resource counts are read from `report_utilization` so they match `util.rpt` (counting cells
  reported 9 "DSPs" per DSP48E2); `WNS=n/a` means no register-to-register path (Lab 4);
  `lab5_timing/summarize.py` parses it.
- Vitis HLS `.cfg` files: comments on their own lines, never trailing.
- RTL must also pass Verilator lint (`-Wall`) and stay Yosys-compatible (no `parameter string`).
- Docs are split into curriculum tutorials (`docs/00–07`, `docs/99-next-steps.md`), playbooks (`docs/PLAYBOOK-*`), and findings (`docs/FINDING-*`); cross-links use GitHub heading anchors. Keep them valid.
- Lab READMEs (`labs/labN_*/README.md`): short tutorial first (overall design, new ideas/concepts with natural topic headings, code map — no run commands mixed in), then `---`, then `## How to run`, then `## Results`. No `## Exercises` section.
- Prose: concise, technically precise, concrete numbers. Recompute any arithmetic (costs,
  throughput, bit widths) before writing it. AWS/AMD facts (prices, quotas, versions, licenses)
  change: cite the source and date, and say plainly what wasn't verified.

## Known gotchas

- Verilator UNOPTFLAT on packed-array adder trees: use an `always_comb` in-place reduction.
- Vivado turns "small products into an adder tree" into a chain of P−1 adders (its DSP
  multiply-accumulate inference, then LUT fallback): 163 MHz instead of 320 MHz at P=16. Keep
  `(* use_dsp = "no" *)` on the lane products in `dot_stream.sv` and `gemv_w4a8.sv`. Recoding the
  tree, `-directive PerformanceOptimized` and `-max_dsp 0` do not help. Check logic levels in
  `critical_paths.rpt` after any change to that datapath.
- Signed ROM index: index with `x_q[7:0]`, not a signed `x_q`.
- Ubuntu 24.04 (the AMI) rejects `pip install --user`: use `apt install python3-numpy`.
- AWS: new accounts need the Paid plan; default vCPU quotas are Standard 5 and F 0;
  `create_afi.py` needs `ec2:DescribeInstanceTypeOfferings` (`docs/aws/fpga-dev-role-policy.json`).
- Vivado 2025.2 xsim needs AMD patch AR000039913; the FPGA Developer AMI ships it from 1.19.1 on.
- Licensing: ≤ 2025.2 the free edition covers KU5P; 2026.1+ free tier (BASIC) excludes Virtex
  UltraScale+, so VU47P builds happen on the AWS AMI.

## Open items

- Remaining first real runs of the AMD/AWS flows (see Verification status).
- Offered but not done: PowerShell/.bat versions of the run scripts for native Windows.
