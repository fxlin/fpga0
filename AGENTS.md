# AGENTS.md — fpga-llm-101

Single instruction file for all AI agents.

Hands-on course and accelerator codebase for FPGA LLM inference built around **AMD Vivado/Vitis
2025.2** (plus Vitis 2022.1 on Alveo U50), verified on **local Alveo U50** (`akita-fpga-va`) and
**AWS EC2 F2** (`VU47P`). The READMEs and `docs/` are the primary teaching material — keep them
accurate and in sync with the code.

**Curriculum arc:**
- **FPGA Basics (`lab00`–`lab10`, room up to `lab19`):** `Lab 00` counter → `Lab 01` int8 MAC →
  `Lab 02` streaming dot product → `Lab 03` W4A8 GEMV engine → `Lab 04` SiLU BRAM LUT → `Lab 05`
  timing closure & sweeps → `Lab 06` same engine in Vitis HLS → `Lab 07` AXI4 HBM kernel (HLS &
  RTL, 603-call TinyLLM on Alveo U50) → `Lab 08` AWS F2 `xdma_shell` HBM2 deployment → `Lab 09`
  4-PC 512-bit dense-packed HBM2 GEMV (`52.2 GB/s` U50 / `56.0 GB/s` F2) → `Lab 10` parameterized
  $N \times N$ W4A8 weight-stationary systolic GEMM kernel (`322 MHz`, `321 GOPS` on U50).
- **Mini-NPU Track (`lab20`+):** `Lab 20` double-buffered `W4A8`/`W8A8` MXU (`labs/lab20_mxu`,
  `358 MHz`, `625 GOPS` W4A8 / `602 GOPS` W8A8 on U50) → `Lab 21` 6-op fixed-point VPU + on-chip
  requantization + `cmd_sram` sequencer (`labs/lab21_vpu`, `300 MHz` `WNS +0.010 ns` on U50,
  1-`ap_start` on-chip SwiGLU MLP + Causal Attention) → planned `Lab 22` async sequencer + compiler +
  `TinyLLM` → `Lab 23` FlashAttention & SLM scaling ([PLAN-npu-roadmap.md](PLAN-npu-roadmap.md)).

---

## 1. Environments & Hosts

| Host / Environment | Hardware & Toolchain | What runs here |
|---|---|---|
| **macOS laptop** (this workspace) | Verilator 5.054 (Homebrew), Python venv `.venv/` (`source .venv/bin/activate`), Apple clang 16; no Vivado/Vitis | `./run_sim.sh` (auto-falls back to Verilator), `./run_kernel_sim.sh`, `pytest` (cocotb), `run_csim*_gcc.sh`, `extras/opensource_synth` |
| **`minibox`** (`ssh minibox`) | Ubuntu 22.04.5, 40 threads, 62 GB RAM; Vivado/Vitis 2025.2 (free tier, KU5P only) at `/tools/Xilinx/2025.2` → `/mnt/data/Xilinx`; Verilator 5.054 | Labs 00–10, 20 xsim + OOC impl (`PART=xcku5p-ffvb676-2-e`), Vitis HLS `csynth`/`impl` |
| **`akita-fpga-va`** (`ssh ido@akita-fpga-va`) | 32 threads, 188 GB RAM, `/data00` NVMe (464 GB free); physical **Alveo U50** (`xcu50-fsvh2104-2-e`), Vitis 2022.1 + XRT (`xilinx_u50_gen3x16_xdma_5_202210_1`), Vivado 2025.2 + AWS HDK | Labs 07/09/10/20 U50 `.xo`/`.xclbin` builds & silicon benchmarks (`u50/`), `~/u50mon.sh` thermal monitor, AWS HDK `xsim` offload |
| **AWS `fpga-dev`** (`r6i.2xlarge` / `r8a.4xlarge`) | FPGA Developer AMI ≥ 1.19.1, Vivado/Vitis 2025.2 (`xcvu47p-fsvh2892-2-e`) | VU47P OOC builds, AWS HDK sim, CL DCP builds, AFI creation ([docs/PLAYBOOK-aws-setup.md](docs/PLAYBOOK-aws-setup.md)) |
| **AWS `fpga-run`** (`f2.6xlarge`) | Physical VU47P (16 GiB HBM2) | Loading AFIs & running F2 silicon benchmarks (Labs 8–9) |

### Host operational rules

- **`minibox`:**
  - Always `source ~/workspace-fpga/env.sh` in each new shell (`~/.bashrc` is untouched).
  - Sync before running: `rsync -a --exclude build/ --exclude sim_build/ --exclude .venv/ ./ minibox:workspace-fpga/fpga0/`
  - **Never rerun AMD's `installLibs.sh`** (its `libc6-dev-i386` pulls `gcc-multilib` and removes the machine's aarch64 cross-compilers).
- **`akita-fpga-va`:**
  - Repo copy lives at `/data00/scratch/ido/fpga0`; bulky `.xo`/`.xclbin` build dirs live under `/data00/scratch/ido/` (never on `/`).
  - Sync before running: `rsync -a --exclude build/ --exclude sim_build/ --exclude .venv/ --exclude .git/ ./ ido@akita-fpga-va:/data00/scratch/ido/fpga0/`
  - Only **one** physical Alveo U50 card (`0000:41:00.1`): never run two `pyxrt` benchmarks concurrently; parallel `v++ -l` builds are fine (`JOBS=16` each).
  - U50 thermal limits (`~/u50mon.sh`, DS965): **`88 °C`** warning, `97 °C` critical, `107 °C` fatal cutoff. Keep `--max-temp 88` during soaks.
- **Parallel design exploration (`akita-fpga-va` & AWS):**
  - To experiment with alternative FPGA design options, it is OK to launch parallel synthesis / implementation sessions on `akita-fpga-va` (in separate build dirs under `/data00/scratch/ido/`) or launch additional AWS `fpga-dev` build instances.
  - It is also OK to launch parallel AWS F2 (`fpga-run`) instances when needed.

---

## 2. Commands

```bash
# Unit & kernel simulations (SIM=xsim default; auto-falls back to verilator if xvlog absent)
labs/labN_*/run_sim.sh                    # self-checking SV testbench
labs/lab03_gemv: REG_PROD=0|1 ./run_sim.sh
labs/lab06_hls_gemv/run_hls.sh [csim|csynth|cosim|impl|package|all]
labs/lab06_hls_gemv/run_csim_gcc.sh        # g++ + open ap_int headers (no Vitis)
labs/lab07_axi_kernel/run_rtl_sim.sh       # 603-call AXI4 sim of 1x RTL kernel (run_rtl_4x_sim.sh for 4x 512b)
labs/lab07_axi_kernel/run_csim_4x_gcc.sh   # 603-call g++ csim of 4x 512b HLS kernel
labs/lab07_axi_kernel/run_hls.sh           # HLS kernel; MAX_CALLS (default 9) limits co-sim
labs/lab08_aws_f2/run_sim.sh               # 128->512b bridge + Lab 7 1x kernel (KERNEL=hls|rtl); run_sim_4x.sh for 4x
labs/lab09_hbm_gemv/run_sim.sh             # 4-PC 512b HBM GEMV (LARGE=1 adds 4096x4096)
labs/lab10_systolic_gemm/run_sim.sh       # NxN systolic tile engine (GENERICS="N=8")
labs/lab10_systolic_gemm/run_kernel_sim.sh # single-buf W4A8 HBM+SRAM kernel (N=4|8|16|32|64, USE_DSP=0|1)
labs/lab20_mxu/run_kernel_sim.sh         # double-buf W4A8/W8A8 MXU kernel (N=4|8|16|32|64, USE_DSP=0|1)
labs/lab21_vpu/run_sim.sh                # standalone 6-op N-lane VPU (N=4|8|16|32)
labs/lab21_vpu/run_mlp_sim.sh            # integrated MXU+VPU on-chip MLP + Causal Attention (N=8|32)
extras/f2_axil_bram/run_sim.sh            # archived BAR0-only BRAM prototype (N_RUN default 27)
pytest                                    # cocotb suites across labs/

# Vivado OOC synth + P&R (PART default U55C: xcu55c-fsvh2892-2L-e; F2: xcvu47p-fsvh2892-2-e; KU5P: xcku5p-ffvb676-2-e)
labs/labN_*/run_impl.sh                   # PERIOD default 4.0 ns
labs/lab05_timing/run_sweep.sh             # PERIOD default 2.5 ns; summarize.py formats RESULT lines
```

Run scripts regenerate deterministic inputs into `build/` (gitignored). **Never commit `build/`,
`sim_build/`, or `.DS_Store`.**

---

## 3. Numerics Contract (`common/quant.py` — Do Not Break)

`common/quant.py` is the single source of truth; every RTL, HLS, and host path must match
`gemv_w4a8_golden` bit-for-bit:

- **Weights:** signed `int4` (`[-8, 7]`), grouped every `G` elements along `K` (`G = 32` in Labs
  3–8, `G = 128` in Labs 9–10); per-group scale stored as `uint16` mantissa
  `m = round(s / S * 2^15)` (`SCALE_SHIFT = 15`) plus one float per-tensor `S`.
- **Activations:** symmetric signed `int8` (`[-127, 127]`), one float scale `sx` per token vector.
- **Datapath:** per-group exact integer partial sum (`24`-bit) × `uint16` `m`, accumulated in
  signed `48` bits (`ACC_W = 48`, exported sign-extended as `int64`). Lane 0 sits in the LSBs.
- **Regression bar:** any engine change must keep **0 mismatches** on the 603-call TinyLLM trace
  (Labs 3/6/7/8), Lab 9's multi-PC GEMV, and Lab 10's W4A8 systolic GEMM.

---

## 4. Repository Layout & Documentation Style

### Where files belong

- **Repo root (entry-point & meta files only):** `README.md`, `AGENTS.md`, `PLAN-npu-roadmap.md`,
  `pytest.ini`, `requirements.txt`, `conftest.py`.
- **`docs/` (all cross-lab docs, operational guides, and reports — never at repo root):**
  - Curriculum tutorials: `NN-*.md` (`00-fpga-concepts.md`–`99-next-steps.md`)
  - Playbooks: `PLAYBOOK-*.md` + supporting configs (`docs/aws/`)
  - Findings & run reports: `FINDING-*.md` and dated `FINDINGS-YYYY-MM-DD-*.md`
  - Course-level drafts/proposals: e.g., `fpga_ai_challenge_draft.md`
- **Per-lab tutorials & code:** `labs/labN_*/README.md` (and `extras/*/README.md` for archived/optional targets).

### Writing style (applies to `docs/`, `README.md`, `PLAN-npu-roadmap.md`, `labs/*/README.md`)

- **Audience:** practicing AI-infra / systems engineers new to FPGAs — write like a crisp
  engineering tutorial, never a chatty textbook.
- **No unexplained forward references:** order sections bottom-up and define every hardware term or
  acronym (`RTL`, `LUT6`, `FF`, `BRAM`, `URAM`, `SDP`, `AXI4`, `SLR`) on or before first use.
- **Direct, tight sentences:** lead with the fact, not throat-clearing. Cut filler, rhetorical
  questions, meta-narration (*"Before looking at…"*, *"Let's count…"*), and redundant outros.
- **High signal density:** prefer compact comparison tables, concrete numbers, ASCII timing
  diagrams, and 2-line bug-vs.-fix snippets over prose paragraphs.
- **Lab README structure:** short tutorial first (overall design, new concepts, code map — no run
  commands mixed in), then `---`, then `## How to run`, then `## Results`. No `## Exercises` section.
- **Verify math, facts, and links:** recompute bit widths, bandwidth, throughput, and cost
  arithmetic before writing. Cite date/source for changing AWS/AMD facts, state plainly what was
  not verified, and keep all relative links and GitHub heading anchors valid.

---

## 5. RTL, Toolchain & Verification Gotchas

- **Testbench contract:** self-checking TBs must print `TEST PASSED` (`common/run_tb.sh` greps for
  it) and pass `verilator -Wall` with 0 warnings. Keep RTL Yosys-compatible (no `parameter string`).
- **SV loop-initializer trap:** a declaration *with initializer* inside a loop in an `initial` block
  is static (evaluated once). Always declare first, then assign; use `task automatic`.
- **Verilator `UNOPTFLAT` on packed adder trees:** use an `always_comb` in-place reduction.
- **Vivado DSP-chain trap on small adder trees:** Vivado turns `P` small products into a serial
  chain of `P−1` adders (`163 MHz` vs. `320 MHz` at `P=16`). Keep `(* use_dsp = "no" *)` on lane
  products in `dot_stream.sv`, `gemv_w4a8.sv`, and `gemv_row_bank.sv` (`-max_dsp 0` does not help).
- **Signed ROM index:** index LUT ROMs with unsigned slices (`x_q[7:0]`), not signed `x_q`.
- **OOC report parsing:** `common/vivado/impl_ooc.tcl` prints one `RESULT key=value ...` line
  (`Fmax=`, parsed by `lab05_timing/summarize.py`); resource counts come from `report_utilization`.
- **Vitis HLS `.cfg` files:** comments on their own lines only, never trailing.
- **Alveo U50 SLR congestion:** large LUT/CARRY8 arrays (`Lab 10/20 USE_DSP=0, N≥32`) congest SLR0's
  HBM/shell `axi_regslice` corridor; pin them to `SLR1` (`slr=<cu>:SLR1`), whereas DSP-heavy
  kernels (`USE_DSP=1`) fit cleanly in `SLR0`.
- **AWS / AMI notes:** Ubuntu 24.04 AMI rejects `pip install --user` (use `apt install
  python3-numpy`); new AWS accounts need the Paid plan and Standard/F vCPU quota increases;
  `create_afi.py` needs `ec2:DescribeInstanceTypeOfferings` (`docs/aws/fpga-dev-role-policy.json`).
  Vivado 2025.2 xsim needs patch AR000039913 (shipped in FPGA Developer AMI ≥ 1.19.1). Free Vivado
  tier covers KU5P up to 2025.2; VU47P builds run on the AWS AMI.

---

## 6. Verification Status

| Track / Target | What is verified (all 0 mismatches) |
|---|---|
| **Open-source (macOS / Linux)** | All SV TBs in Verilator 5.054 (Labs 00–05, 07, 08, 09, 10, 20, 21 unit + kernel/MLP `N=4..64`, `USE_DSP=0\|1`, `extras/f2_axil_bram`); Labs 06–07 g++ csim; 10 cocotb suites (`pytest`); Yosys synth of `llm_accel_axil` |
| **AMD tools (`minibox`, KU5P, Vivado/Vitis 2025.2)** | Labs 00–04 xsim + OOC impl @ 4.0 ns; Lab 05 sweep @ 2.5 ns; Lab 06 HLS `csim`/`csynth`/`impl` (`WNS +1.606 ns`); Lab 07 HLS `csynth`/`impl` (`WNS +1.162 ns`); `extras/f2_axil_bram` (`WNS +0.994 ns`) |
| **Alveo U50 silicon (`akita-fpga-va`, Vitis 2022.1)** | **Lab 07** HLS 1× (`200 MHz`, `WNS +0.055 ns`, 603/603 GEMVs, `1.689 ms/tok`); **Lab 09** 4-PC 512b RTL (`225 MHz`, `WNS +0.055 ns`, **`52.16 GB/s`** = `90.6%` peak @ `229376×8192`); **Lab 10 / Lab 20** `N=32` systolic (`USE_DSP=0` SLR1 @ `225 MHz`; `USE_DSP=1` SLR0 @ `225 MHz`, pipelined `322 MHz` 5-min soak `321.3 GOPS` @ `74 °C` / `19.6 W`; **Lab 20** double-buf + `W8A8` @ **`358 MHz`**, **`624.9 GOPS`** W4A8 / **`602.2 GOPS`** W8A8, `8,338` LUT / `1,061` DSP, `docs/FINDINGS-2026-12-29-u50-systolic-gemm.md`); **Lab 21** integrated MXU + 6-op VPU + `cmd_sram` sequencer (**`300 MHz`**, `WNS +0.010 ns`, `44,559` LUT / `1,284` DSP / `26` URAM / `21` BRAM, 1-`ap_start` on-chip W4A8 SwiGLU MLP `0.163 ms` / `154.5 GOPS` @ `32×256×512` + W8A8 Causal Attention `0.066 ms` @ `32×256×128`, `0` HBM spills, `0` mismatches) |
| **AWS EC2 F2 silicon (`f2.6xlarge`, VU47P, Vivado 2025.2)** | **`cl_labs_0_4`** (`agfi-0b7f90b2ffb3eb6cd`, `250 MHz`, all labs pass); **`cl_llm`** archived BAR0 (`agfi-01fa4923685e667cd`, 603/603, `7.67 ms/tok`); **Lab 8 `cl_llm_hbm`** (`agfi-02a56e2a548e5a798`, 603/603, `2.156 ms/tok`, `docs/FINDINGS-2026-12-24-aws-f2-run.md`); **Lab 9** 5-port HBM2 (`agfi-03816399797120efc`, `250/450 MHz`, **`56.00 GB/s`** = `97.2%` of 4-PC peak @ `458752×8192`, `8–10 W` `Vccint`); **Lab 10/20 `N=64, USE_DSP=1`** double-buf W4A8/W8A8 MXU (`agfi-0c611ff1328992c4d`, `250/450 MHz`, `14,123` LUT / `51` URAM / `4,164` DSP across 3 SLRs, **`2,040.0 GOPS` HW / `1,981–1,983 GOPS` wall (`99.6%` peak)** in W4A8 & W8A8, `10–12 W` `Vccint`, `docs/FINDINGS-2026-12-30-f2-n64-mxu.md`) |
| **AWS HDK `xsim` (`akita-fpga-va`)** | All 6 Shell-BFM smoke tests (`cl_llm`, `cl_labs_0_4`, `cl_llm_hbm`, `cl_llm_hbm_4x`, `cl_lab9_hbm_smoke_test`, `cl_lab10_systolic_smoke_test`) |

**Never run (treat first real run as a shakedown):** Lab 6 `cosim`/`package`, Lab 7 Vitis
`csim`/`cosim`/`package`, `extras/u50_bitstream` (raw non-Vitis bitstream flow), and Windows
PowerShell/.bat wrappers.
