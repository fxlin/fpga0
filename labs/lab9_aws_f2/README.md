# Lab 9 · Run the tiny LLM on a real FPGA (AWS EC2 F2)

**Goal:** put the accelerator on the AMD Virtex UltraScale+ VU47P in an `f2.6xlarge`, drive it
from Python over PCIe, and see the coprocessor boundary from the first conversation in real numbers.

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

F2's development kit splits each FPGA into two partitions. The **Shell** is AWS's fixed,
pre-built half: the PCIe endpoint and its BARs, DMA engines, the card-DRAM memory controllers,
clocks and resets, and the management plane that `libfpga_mgmt` and the AFI loader talk to. You
never see its source and can't modify it; to your half it presents everything pre-translated
into AXI, at a frozen port list (`cl_ports.vh`, what `apply_to_cl.py`'s output is linted
against): **OCL**, an AXI-Lite master delivering host register pokes — the one interface this
lab uses; **PCIS**, a full AXI4 master for bulk host-initiated data (BAR4; Lab 8 exercise 4);
**PCIM**, the reverse, your logic mastering into host memory; and AXI slaves fronting the card's
DRAM. PCIe itself never reaches your design — the shell is the translator, and a host `poke`
arrives as an ordinary AXI-Lite write (Lab 8's "AXI in one page").

The **Custom Logic (CL)** is the other partition: everything you build. Here that's
`llm_accel_axil` hanging off OCL, spliced into AWS's CL_TEMPLATE by `apply_to_cl.py`, unused
shell interfaces left tied off. The Shell/CL split is a partial-reconfiguration boundary, which
is what makes the cloud FPGA model work: you build only the CL into a design checkpoint, AWS
turns it into an **AFI** (Amazon FPGA Image), and `fpga-load-local-image` drops it into the
running card in seconds while the shell keeps the PCIe link up. A buggy CL therefore can't knock
the card off the bus, and your logic physically cannot reach PCIe config space, flash, or
another tenant's resources — the shell is both a convenience (nobody wants to re-verify a PCIe
endpoint) and the multi-tenant safety boundary, the same role virtual hardware plays for a VM.

Real F2 hardware uses the RTL "HDK" flow; AWS currently supports the Vitis flow on F2 for
hardware emulation only. So this lab takes the hand-written RTL route and keeps Lab 8's HLS
kernel as an advanced integration exercise.

## What's in this lab

| File | Role | Verified here? |
|---|---|---|
| [`rtl/llm_accel_axil.sv`](rtl/llm_accel_axil.sv) | the accelerator with an AXI4-Lite register interface; weights in block RAM | yes: full 603-call trace through AXI-Lite (`run_sim.sh`); placed and routed on its own in Vivado (`run_impl.sh`, numbers in Step 0) |
| [`host/accel_driver.py`](host/accel_driver.py) | register-level driver + model backend | yes: generates text against the RTL (`test_driver.py`) |
| [`host/f2_bar.py`](host/f2_bar.py) | poke/peek through AWS's `libfpga_mgmt` (ctypes) | yes: verified unmodified on `f2.6xlarge` (2026-12-24) |
| [`host/run_on_f2.py`](host/run_on_f2.py) | loads weights, generates, checks against golden | yes: verified on `f2.6xlarge` (2026-12-24, 0 mismatches) |
| [`host/bench_pcie.py`](host/bench_pcie.py) | Exercise 1: times 100k `peek(ID)` and `poke(W_D0)` calls | yes: measured on `f2.6xlarge` (2026-12-24) |
| [`cl/apply_to_cl.py`](cl/apply_to_cl.py) + [`cl/cl_llm_hookup.svh`](cl/cl_llm_hookup.svh) | turn AWS's CL_TEMPLATE into this CL | yes: ran on real CL_TEMPLATE (`aws-fpga` f2 branch) |
| [`cl/cl_llm_smoke_test.sv`](cl/cl_llm_smoke_test.sv) | test in AWS's own simulation environment | yes: `TEST PASSED` in AWS HDK `xsim` (2026-12-12, 2026-12-24) |

Register map: see the header of `llm_accel_axil.sv`. Weights load as 3 writes per beat — a beat
being Lab 3's 80-bit stream word (16 int4 weights + 16-bit scale field), so three 32-bit
AXI-Lite writes carry it with 16 bits spare — activations as 4 writes per 128-bit word, results
as 2 reads per row. Reading `R_HI` advances
the read pointer, so no address writes are needed between rows.

## Step 0: verify locally (any machine)

```bash
./run_sim.sh                       # xsim (or SIM=verilator): AXI-Lite master replays the Lab 5 trace
N_RUN=0 ./run_sim.sh               # all 603 calls instead of the first 27
python3 test_driver.py             # cocotb + Verilator: the Python driver generates text via the RTL
```

```
603 GEMV calls (~67 tokens) through AXI-Lite, 0 mismatches
engine cycles / token: 6979   total cycles / token incl. register traffic: 19964
...
driver over AXI-Lite : 'ROMEO:\nWhy, then the'
180 GEMV calls, 0 mismatches, 120,571 register transactions (4,991 per token after weight load)
```

If these pass, a later failure on F2 is in the CL glue, the build, or the PCIe layer, not in the
accelerator or the driver.

```bash
./run_impl.sh                      # Vivado: the accelerator alone, out of context, at 250 MHz
```

Measured with Vivado 2025.2 on the KU5P at the 4 ns target (2026-11-21): **1,053 LUTs, 1,124 FFs,
19 RAMB36, 1 DSP48E2, WNS +0.994 ns** (Fmax est. 333 MHz). The critical path is the engine's adder
tree, as in Lab 6. This is a different device from F2's VU47P and leaves out the AWS shell, so it
shows the block has margin at 250 MHz; it does not replace the timing check in Step 4. (Yosys
estimates 17 DSPs for the same RTL because it gives every lane multiplier a DSP.)

## Step 1: development instance

Set up AWS with [PLAYBOOK-aws-setup](../../docs/PLAYBOOK-aws-setup.md): the `fpga-dev` instance (FPGA Developer
AMI ≥ 1.19.1, Vivado 2025.2, `r6i.2xlarge`) with the `fpga-dev-role` IAM role attached, the S3
bucket `fpga-llm-101-afi-<account-id>`, aws-fpga cloned on the `f2` branch, and
`source ~/aws-fpga/hdk_setup.sh` in your shell. Request the F-instance vCPU quota (24) now if you
haven't yet ([PLAYBOOK-aws-setup step 5](../../docs/PLAYBOOK-aws-setup.md#5-request-vcpu-quotas-start-now)).
Run the long steps below inside `tmux`.

## Step 2: create the CL

```bash
cd $AWS_FPGA_REPO_DIR/hdk/cl/examples
./create_new_cl.py --new_cl_name cl_llm
export CL_DIR=$PWD/cl_llm
python3 ~/fpga-llm-101/labs/lab9_aws_f2/cl/apply_to_cl.py
```

`apply_to_cl.py` copies the RTL into `$CL_DIR/design/`, replaces the template's OCL tie-off blocks
in `cl_llm.sv` with an `include` of `cl_llm_hookup.svh`, and adds the smoke test. Open
`$CL_DIR/design/cl_llm.sv` and find the change. Everything else (DDR, PCIS, PCIM, SDA, interrupts)
stays tied off, as in the template.

## Step 3: simulate in AWS's environment

```bash
cd $CL_DIR/verif/scripts
make cl_llm_smoke_test            # AWS shell model + your CL in xsim
```

It reads `ID` and `CFG`, runs one tiny GEMV through `tb.poke_ocl`/`tb.peek_ocl` (1 row, K = 32,
all weights +1, activations +2, so the result must be 64), and ends with AWS's pass/fail report.
If your HDK version wants the simulator named explicitly, add `XSIM=1`.

## Step 4: build the design checkpoint

```bash
cd $CL_DIR/build/scripts
./aws_build_dcp_from_cl.py -c cl_llm --mode small_shell
```

This runs Vivado synthesis and implementation of your CL together with the shell. Measured
2026-12-12 (aws-fpga v2.4.1, `small_shell`, Vivado 2025.2 on an `r8a.4xlarge`): **8 min 41 s**,
post-route slack +0.683 ns on `clk_main_a0` — this CL is tiny; budget more as yours grows. Then check the
reports under `$CL_DIR/build/` for **timing**: the accelerator runs on `clk_main_a0`, 250 MHz by
default. A negative WNS there must be fixed before going further: look at the failing path (Lab 6),
or pick a slower clock recipe (see AWS's F2 Clock Recipes guide and `--clock_recipe_a`).

## Step 5: create the AFI

The build leaves a tarball `$CL_DIR/build/checkpoints/<timestamp>.Developer_CL.tar`.
`create_afi.py` uploads it to your bucket and asks AWS to turn it into an AFI. It authenticates
with the instance's role, so no keys are involved.

```bash
source $AWS_FPGA_REPO_DIR/hdk/scripts/start_venv.sh     # venv with boto3, pydantic, ... (first time: a minute)
python3 $AWS_FPGA_REPO_DIR/hdk/scripts/create_afi.py \
    --non-interactive --region us-east-1 \
    --name cl_llm --description "fpga-llm-101 lab 9" \
    --dcp-path $(ls -t $CL_DIR/build/checkpoints/*.Developer_CL.tar | head -1) \
    --bucket fpga-llm-101-afi-<account-id> --dcp-s3-path dcp --logs-s3-path logs
deactivate                                               # back to the system python (numpy)
```

Without `--non-interactive` the script asks for each value and offers the DCPs it finds under
`hdk/cl/examples/*/build/checkpoints/`. It prints two IDs, then polls every 5 minutes until the AFI
is ready:
- the **AFI ID** (`afi-...`) is for `describe-fpga-images`;
- the **AGFI ID** (`agfi-...`) is for loading.

AFI generation runs on AWS's side. You can Ctrl-C the polling and stop the build instance;
check later with:

```bash
aws ec2 describe-fpga-images --fpga-image-ids afi-XXXXXXXX --query 'FpgaImages[0].State'
```

If it ends in `failed`, the reason is in the `logs/` folder of your bucket.

## Step 6: run on F2

Launch an **`f2.6xlarge`** with the same FPGA Developer AMI, in the same region
([PLAYBOOK-aws-setup step 13](../../docs/PLAYBOOK-aws-setup.md#13-the-f2-instance-lab-9-step-6-only)). On it:

```bash
git clone -b f2 https://github.com/aws/aws-fpga.git ~/aws-fpga
source ~/aws-fpga/sdk_setup.sh                          # builds/installs libfpga_mgmt + tools
sudo fpga-load-local-image -S 0 -I agfi-XXXXXXXX        # load your AFI into slot 0 (seconds)
sudo fpga-describe-local-image -S 0 -H                  # should show your AGFI, "loaded"

# copy the course over, then:
sudo apt-get update && sudo apt-get install -y python3-numpy unzip
cd ~/fpga-llm-101
python3 labs/lab5_tinyllm/compile_model.py              # writes the weights image + manifest
sudo -E env PATH=$PATH python3 labs/lab9_aws_f2/host/run_on_f2.py --prompt "ROMEO:" --n-new 60
```

Expected: the FPGA's text equals the golden text, with `0 mismatches`. The program prints:
- **engine time per token**: from the hardware's own cycle counter. Simulation predicts ~6,980
  cycles, i.e. ~28 µs at 250 MHz.
- **wall time per token**: what you actually get from Python over PCIe.

Measured on real **`f2.6xlarge`** hardware (`us-west-2c`, `agfi-01fa4923685e667cd`, 2026-12-24;
loaded in **6.405 s**, `f2_bar.py` unmodified):

```
loaded 6916 weight beats in 0.02 s
FPGA   : 'ROMEO:\nWhy, then the pardon the strangled and the strains,\nAnd then'
golden : 'ROMEO:\nWhy, then the pardon the strangled and the strains,\nAnd then'
603 GEMV calls, 0 mismatches vs golden
engine time / token  : 6,979 cycles = 27.9 us at 250 MHz
wall time / token    : 7.67 ms  (dominated by PCIe register round trips)
```

`host/bench_pcie.py` (Exercise 1, `N = 100,000`) on the same box:

```
peek(ID)   : 2.025 us/call  (493.7 kops/s)
poke(W_D0) : 0.997 us/call  (1002.7 kops/s)
ratio peek/poke: 2.03x
predicted Lab 9 wall/token (4,991 txns/token): ~7.55 ms (bounds: 4.98..10.11 ms)
```

The 275× gap between **27.9 µs** of FPGA compute and **7.67 ms** of host wall time — predicted to
within 1.6% from raw `peek`/`poke` latencies — is the cost of drawing the coprocessor boundary at
"one GEMV" over AXI-Lite.

**Terminate (or at least stop) the F2 instance as soon as you're done**: $1.98/h.

## The lesson: measure the boundary

Simulation counted **4,991 register transactions per token** (activation writes, commands,
status polls, and two reads per output row). Each register *read* over PCIe is a full round trip.
Each write is posted and cheaper. Before you run, write down your prediction:

```
predicted wall time / token  ≈  (#reads × read latency) + (#writes × write cost) + Python overhead
```

Then compare with the measured number (exercise 1 measures the per-access cost directly). The
gap to the ~28 µs of engine time is the cost of drawing the coprocessor boundary at "one GEMV",
as discussed in the very first answer: per-op offload loses to keeping the whole decode step on
the card. Lab 5's exercises 3–5 and Lab 8's exercises are the way out.

## Cost of this lab

About $8 of compute: ~4 h of `r6i.2xlarge` (CL sim + build) ≈ $2, and ~3 h of `f2.6xlarge` ≈ $6.
Plus storage while volumes exist. Details: [PLAYBOOK-aws-setup's cost section](../../docs/PLAYBOOK-aws-setup.md#what-this-course-costs).

## Troubleshooting

| Symptom | Likely cause |
|---|---|
| `unexpected ID register 0xffffffff` / `0x00000000` | AFI not loaded in that slot, or a different AFI; check `fpga-describe-local-image` |
| `fpga_pci_attach failed` | not root (use `sudo`), or the SDK isn't installed (`source sdk_setup.sh`) |
| `create_afi.py` errors on S3 | bucket in another region, or the bucket name in the role policy doesn't match ([PLAYBOOK-aws-setup step 7](../../docs/PLAYBOOK-aws-setup.md#7-iam-role-for-the-instances)) |
| `create_afi.py`: "Region 'us-east-1' does not support F2" or `--region: invalid choice` | the role lacks `ec2:DescribeInstanceTypeOfferings`, or the instance has no role ([PLAYBOOK-aws-setup step 7](../../docs/PLAYBOOK-aws-setup.md#7-iam-role-for-the-instances)) |
| build reports a `.VIOLATED.dcp` / AFI behaves randomly | timing failed; `aws_build_dcp_from_cl.py` still packages it, with only a warning |
| build finishes with negative WNS | fix timing first: an AFI that fails timing can misbehave in silent, random ways |
| launch fails with a quota error | the F-instance vCPU quota ([PLAYBOOK-aws-setup step 5](../../docs/PLAYBOOK-aws-setup.md#5-request-vcpu-quotas-start-now)) |
| `cl_llm_smoke_test` doesn't exist | `apply_to_cl.py` wasn't run on this CL, or `Makefile.tests` was regenerated |

## Exercises

1. **Measure PCIe.** Time 100,000 `peek(ID)` calls and 100,000 `poke(W_D0)` calls in Python.
   Divide. Then predict tokens/s from the transaction counts above and compare with what
   `run_on_f2.py` reports.
2. **Fewer round trips.** Results are 48 bits but cost two 32-bit reads. Add registers that
   return three results packed in four reads, or better, a "results ready" interrupt instead of
   polling (`cl_sh_apppf_irq_req`; see AWS's MSI-X example). Measure again.
3. **Let the FPGA write to host memory.** Use the shell's PCIM interface (AXI4 master toward host
   memory) to copy the whole result buffer to a host buffer in one burst. This is a real DMA
   design task; AWS's `cl_dram_hbm_dma` and `cl_mem_perf` examples show the interfaces.
4. **Weights in HBM.** Move the weight memory from block RAM to the FPGA's 16 GiB HBM: the host
   writes weights through the PCIS window (BAR4), and the DMA becomes an AXI4 master reading HBM.
   This is where Lab 5's exercise 2 (latency + outstanding requests) becomes real. `cl_mem_perf`
   shows HBM bandwidth tuning.
5. **Lab 8's kernel on F2.** Rebuild the CL with AWS's IP Integrator flow (`hello_world_hlx`),
   with Lab 8's packaged IP on OCL and its `m_axi` ports on DDR.
