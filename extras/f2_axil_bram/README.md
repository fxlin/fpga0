# Archive · AWS F2 AXI4-Lite BRAM Baseline (`cl_llm`, BAR0-only)

*(Archived experiment — not part of the main course track. Kept for reference only; the active
AWS F2 deployment lab is [Lab 8](../../labs/lab08_aws_f2/README.md), which streams weights from
16 GiB HBM2 and loads HBM2 over XDMA.)*

**Goal:** put the W4A8 accelerator onto a real AMD Virtex UltraScale+ VU47P FPGA in an AWS
`f2.6xlarge`, drive it from Python over PCIe, and measure the real-world cost of the host–FPGA
coprocessor boundary.

## Overall design

```
 f2.6xlarge host (x86)                           VU47P FPGA
 ┌──────────────────────────┐   PCIe   ┌──────────────────────────────────────────────────────┐
 │ run_on_f2.py             │  BAR0    │ AWS Shell ── OCL (AXI4-Lite) ──► llm_accel_axil      │
 │  └ accel_driver.py       │ ───────► │  (PCIe, clocks,                  ├ register file      │
 │     └ f2_bar.py          │  poke /  │   management)                    ├ weight BRAM (DMA)  │
 │        (libfpga_mgmt)    │  peek    │                                  ├ GEMV engine (Lab 3)│
 └──────────────────────────┘          │  your "custom logic" (CL) ──────►└ result BRAM        │
                                       └──────────────────────────────────────────────────────┘
```

`llm_accel_axil.sv` adapts Lab 5's `gemv_coprocessor.sv` into a synthesizable, host-drivable peripheral
behind a single 32-bit AXI4-Lite slave (see [docs/04-axi.md](../../docs/04-axi.md) for the AXI protocol overview):

- **Host-loaded weight BRAM with synchronous reads:** Lab 5's `$readmemh` weight array works only
  in simulation. Here weights live in on-chip Block RAM written by the host over AXI-Lite and read
  synchronously (1-cycle latency) by the DMA.
- **32-bit register map (`0x00`–`0x68`):** exposes `ID` (`0x4C4C4D31` = `"LLM1"`), `CFG`, `CTRL`
  (start), `STATUS` (busy/done), `PERF` (cycle counter), `CMD_*` (base/beats/rows/kb/gb), and
  auto-incrementing data portals for weights, activations, and results.
- **Wide-word packing over 32-bit registers:** one 80-bit weight beat loads as three writes
  (`W_D0`, `W_D1`, then `W_D2` which commits and increments `W_ADDR`), one 128-bit activation word
  as four writes (`A_D0`..`A_D3`), and each 48-bit result row as two reads (`R_LO`, then `R_HI`
  which advances `R_ADDR` automatically so no address writes are needed between rows).

## Cloud FPGA architecture: Shell, Custom Logic, and AFI

AWS F2 partitions every FPGA into two halves across a partial-reconfiguration boundary:

- **The Shell (AWS-managed, fixed):** contains the PCIe endpoint and its BARs, DMA engines,
  card-DRAM/HBM memory controllers, clocks/resets (`clk_main_a0` at 250 MHz), and the management
  plane. You never see its source or touch PCIe directly; instead the shell exposes everything as
  standard AXI ports in `cl_ports.vh`:
  - **OCL** — AXI4-Lite master carrying host BAR0 register pokes/peeks (used by this lab).
  - **PCIS** — full AXI4 master for bulk host-to-card transfers (BAR4).
  - **PCIM** — full AXI4 slave allowing your logic to master DMA bursts into host memory.
  - **DDR/HBM** — AXI4 slaves fronting the card's off-chip memory.
- **The Custom Logic / CL (yours):** `llm_accel_axil` spliced into AWS's `CL_TEMPLATE` on `OCL`
  by `apply_to_cl.py`, with all unused shell interfaces tied off.

This split makes cloud FPGAs practical and safe: you build only the CL into a design checkpoint
(DCP), AWS packages it into an **AFI** (*Amazon FPGA Image*), and `fpga-load-local-image` drops
your CL into a live card in seconds without dropping the PCIe link. A buggy CL cannot crash the
host bus or touch another tenant's resources — the shell is both a convenience and the hardware
isolation boundary.

*(Note: AWS currently supports the Vitis flow on F2 for hardware emulation only, so real F2
hardware uses this RTL HDK flow; see [Lab 8](../../labs/lab08_aws_f2/README.md)
for wrapping Lab 7's AXI4 kernel into an F2 HBM2 + XDMA CL.)*

## The verification ladder

Real F2 instances cost $1.98/h and full builds take minutes to tens of minutes, so verification is
staged so each rung isolates a single layer:

1. **Local SV trace replay (`tb_axil.sv`)** — proves the AXI-Lite slave, BRAM DMA, and engine match
   Lab 5's 603-call trace with 0 mismatches.
2. **Local cocotb driver co-sim (`test_driver.py`)** — runs the exact Python `accel_driver.py`
   against the simulated RTL to generate Shakespeare text.
3. **Local OOC implementation (`run_impl.sh`)** — confirms the block itself meets 250 MHz with margin.
4. **AWS Shell-BFM simulation (`cl_llm_smoke_test`)** — verifies the `CL_TEMPLATE` hookup against
   AWS's own shell simulation model.
5. **Full-shell DCP build + timing check** — closes timing at 250 MHz with the real AWS shell
   before creating an AFI.

If rungs 1–5 pass, any remaining issue on F2 is strictly in AFI loading or the PCIe host layer.

## The coprocessor boundary lesson

Simulation counts **4,991 register transactions per token** after weights are loaded (activation
writes, commands, status polls, and two reads per output row). Over PCIe BAR0, every register
*read* (`peek`) pays a full non-posted round trip (~2 µs), while each *write* (`poke`) is posted
and roughly half the cost (~1 µs):

```text
predicted wall time / token  ≈  (#reads × peek latency) + (#writes × poke latency)
```

On real `f2.6xlarge` silicon, those 4,991 register accesses turn **27.9 µs** of FPGA compute into
**7.67 ms** of host wall time — a **275× gap**, predicted to within 1.6% from raw `peek`/`poke`
microbenchmarks. That gap is the exact cost of drawing the coprocessor boundary at "one GEMV over
AXI-Lite": per-op register offload loses to bulk DMA (`PCIS`/`PCIM` + HBM, which cuts wall time
to 2.16 ms/tok in [Lab 8](../../labs/lab08_aws_f2/README.md)) and ultimately to keeping the entire decode step on
chip.

## Code map

| File | Role |
|---|---|
| [`rtl/llm_accel_axil.sv`](rtl/llm_accel_axil.sv) | Synthesizable accelerator with AXI4-Lite slave, host-loaded weight BRAM, and sync DMA |
| [`tb/tb_axil.sv`](tb/tb_axil.sv) | Local SV AXI-Lite master testbench replaying Lab 5's trace |
| [`test_driver.py`](test_driver.py) | Cocotb co-simulation: runs `accel_driver.py` live against the RTL |
| [`host/accel_driver.py`](host/accel_driver.py) | Register-level driver and `TinyLLM` backend |
| [`host/f2_bar.py`](host/f2_bar.py) | `ctypes` wrapper around AWS's `libfpga_mgmt` (`poke`/`peek` over BAR0) |
| [`host/run_on_f2.py`](host/run_on_f2.py) | End-to-end F2 runner: loads weights, generates text, checks against golden |
| [`host/bench_pcie.py`](host/bench_pcie.py) | PCIe BAR0 microbenchmark timing 100k `peek(ID)` and `poke(W_D0)` calls |
| [`cl/apply_to_cl.py`](cl/apply_to_cl.py) + [`cl/cl_llm_hookup.svh`](cl/cl_llm_hookup.svh) | Splices `llm_accel_axil` onto `OCL` in AWS's `CL_TEMPLATE` |
| [`cl/cl_llm_smoke_test.sv`](cl/cl_llm_smoke_test.sv) | Smoke test for AWS's HDK shell simulation environment |

---

## How to run

### Step 0: verify locally (any machine)

```bash
./run_sim.sh                       # xsim (or SIM=verilator): AXI-Lite replay (first 27 calls)
N_RUN=0 ./run_sim.sh               # full 603-call trace through AXI-Lite
python3 test_driver.py             # cocotb + Verilator: Python driver generates text via RTL
./run_impl.sh                      # Vivado OOC synth + P&R of llm_accel_axil at 250 MHz
```

### Step 1: development instance

Set up AWS with [PLAYBOOK-aws-setup](../../docs/PLAYBOOK-aws-setup.md): the `fpga-dev` instance
(FPGA Developer AMI ≥ 1.19.1, Vivado 2025.2, `r6i.2xlarge`) with the `fpga-dev-role` IAM role
attached, the S3 bucket `fpga-llm-101-afi-<account-id>`, `aws-fpga` cloned on the `f2` branch, and
`source ~/aws-fpga/hdk_setup.sh` in your shell. Request the F-instance vCPU quota (24) early
([PLAYBOOK-aws-setup step 5](../../docs/PLAYBOOK-aws-setup.md#5-request-vcpu-quotas-start-now))
and run long builds inside `tmux`.

### Step 2: create the CL

```bash
cd $AWS_FPGA_REPO_DIR/hdk/cl/examples
./create_new_cl.py --new_cl_name cl_llm
export CL_DIR=$PWD/cl_llm
python3 ~/fpga-llm-101/extras/f2_axil_bram/cl/apply_to_cl.py
```

`apply_to_cl.py` copies the RTL into `$CL_DIR/design/`, replaces the template's OCL tie-off blocks
in `cl_llm.sv` with an `include` of `cl_llm_hookup.svh`, and registers `cl_llm_smoke_test`.

### Step 3: simulate in AWS's environment

```bash
cd $CL_DIR/verif/scripts
make cl_llm_smoke_test             # add XSIM=1 if your HDK version requires it
```

Reads `ID` and `CFG` and runs a 1-row, `K=32` sanity GEMV through `tb.poke_ocl`/`tb.peek_ocl`.

### Step 4: build the design checkpoint

```bash
cd $CL_DIR/build/scripts
./aws_build_dcp_from_cl.py -c cl_llm --mode small_shell
```

Check timing reports under `$CL_DIR/build/` for `clk_main_a0` (250 MHz). Never proceed to AFI
creation with negative WNS (fix the critical path or choose a slower clock recipe via
`--clock_recipe_a`).

### Step 5: create the AFI

```bash
source $AWS_FPGA_REPO_DIR/hdk/scripts/start_venv.sh
python3 $AWS_FPGA_REPO_DIR/hdk/scripts/create_afi.py \
    --non-interactive --region us-east-1 \
    --name cl_llm --description "fpga-llm-101 lab 9" \
    --dcp-path $(ls -t $CL_DIR/build/checkpoints/*.Developer_CL.tar | head -1) \
    --bucket fpga-llm-101-afi-<account-id> --dcp-s3-path dcp --logs-s3-path logs
deactivate
```

Record the printed **AFI ID** (`afi-...`, for `describe-fpga-images`) and **AGFI ID** (`agfi-...`,
for loading). AFI creation runs on AWS's side, so you may Ctrl-C polling, stop the build instance,
and check status later:

```bash
aws ec2 describe-fpga-images --fpga-image-ids afi-XXXXXXXX --query 'FpgaImages[0].State'
```

### Step 6: run on F2

Launch an **`f2.6xlarge`** with the same FPGA Developer AMI in the same region
([PLAYBOOK-aws-setup step 13](../../docs/PLAYBOOK-aws-setup.md#13-the-f2-instance-lab-9-step-6-only)).
On the instance:

```bash
git clone -b f2 https://github.com/aws/aws-fpga.git ~/aws-fpga
source ~/aws-fpga/sdk_setup.sh
sudo fpga-load-local-image -S 0 -I agfi-XXXXXXXX
sudo fpga-describe-local-image -S 0 -H

# copy the repo over, then:
sudo apt-get update && sudo apt-get install -y python3-numpy unzip
cd ~/fpga-llm-101
python3 common/tinyllm/compile_model.py
sudo -E env PATH=$PATH python3 extras/f2_axil_bram/host/run_on_f2.py --prompt "ROMEO:" --n-new 60
sudo -E env PATH=$PATH python3 extras/f2_axil_bram/host/bench_pcie.py
```

**Terminate or stop the `f2.6xlarge` immediately when finished** ($1.98/h; total lab compute cost
is roughly $8 — ~4 h of `r6i.2xlarge` ≈ $2 plus ~3 h of `f2.6xlarge` ≈ $6; see
[PLAYBOOK-aws-setup](../../docs/PLAYBOOK-aws-setup.md#what-this-course-costs)).

### Troubleshooting

| Symptom | Likely cause |
|---|---|
| `unexpected ID register 0xffffffff` / `0x00000000` | AFI not loaded in slot 0, or wrong AFI; check `fpga-describe-local-image` |
| `fpga_pci_attach failed` | Not root (`sudo`), or SDK not installed (`source sdk_setup.sh`) |
| `create_afi.py` S3 error | Bucket in wrong region, or bucket name mismatch in IAM role policy |
| `create_afi.py`: region doesn't support F2 | Instance role missing `ec2:DescribeInstanceTypeOfferings` ([step 7](../../docs/PLAYBOOK-aws-setup.md#7-iam-role-for-the-instances)) |
| `.VIOLATED.dcp` or flaky AFI behavior | Timing failed (`WNS < 0`); `aws_build_dcp_from_cl.py` still emits a tarball with a warning |
| Instance launch quota error | Request F-instance vCPU quota ([step 5](../../docs/PLAYBOOK-aws-setup.md#5-request-vcpu-quotas-start-now)) |
| `cl_llm_smoke_test` missing | `apply_to_cl.py` not run on this CL, or `Makefile.tests` regenerated |

## Results

### Local verification and implementation

- **Local SV trace (`N_RUN=0 ./run_sim.sh`):** 603 GEMV calls (~67 tokens), **0 mismatches**,
  `engine cycles/token = 6,979`, `total cycles/token incl. register traffic = 19,964`.
- **Local cocotb driver (`python3 test_driver.py`):** 180 GEMV calls, **0 mismatches**,
  120,571 register transactions (`4,991` per token after weight load), exact Shakespeare output.
- **Vivado 2025.2 builds at 250 MHz (4.0 ns):**

| Build | Target | LUT | FF | RAMB36 | DSP48E2 | WNS | Build time |
|---|---|---:|---:|---:|---:|---:|---:|
| OOC (`./run_impl.sh`) | KU5P | 1,053 | 1,124 | 19 | 1 | +0.994 ns | ~2 min |
| OOC (`PART=xcvu47p-...`) | VU47P | 1,052 | 1,124 | 19 | 1 | +0.632 ns | ~2 min |
| Full CL (`small_shell`) | VU47P (F2) | — | — | — | — | +0.683 ns | 8m41s–10m00s |

### Real AWS `f2.6xlarge` silicon

Measured on `f2.6xlarge` (`us-west-2c`, `afi-07660c25047c9812d` / `agfi-01fa4923685e667cd`,
2026-12-24; AFI creation 13m10s, `fpga-load-local-image` **6.405 s**, `f2_bar.py` unmodified):

```text
loaded 6916 weight beats in 0.02 s
FPGA   : 'ROMEO:\nWhy, then the pardon the strangled and the strains,\nAnd then'
golden : 'ROMEO:\nWhy, then the pardon the strangled and the strains,\nAnd then'
603 GEMV calls, 0 mismatches vs golden
engine time / token  : 6,979 cycles = 27.9 us at 250 MHz
wall time / token    : 7.67 ms  (dominated by PCIe register round trips)
```

PCIe BAR0 microbenchmark (`host/bench_pcie.py`, `N = 100,000`) on the same instance:

```text
peek(ID)   : 2.025 us/call  (493.7 kops/s)
poke(W_D0) : 0.997 us/call  (1002.7 kops/s)
ratio peek/poke: 2.03x
predicted Lab 9 wall/token (4,991 txns/token): ~7.55 ms (bounds: 4.98..10.11 ms)
```
