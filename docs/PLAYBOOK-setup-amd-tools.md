# Playbook · Setting up the AMD tools: local x86 machine or AWS

Pick one path for Labs 0–8. Lab 9 needs AWS either way (it runs on an F2 FPGA).

| | Path A: your own x86 Linux machine | Path B: AWS |
|---|---|---|
| Good if | you have a Linux workstation with RAM and disk to spare | you don't, or you'll do Lab 9 anyway |
| Tools | Vivado + Vitis 2025.2, self-installed (+ free Vivado-for-Alveo license for U55C) | preinstalled on the FPGA Developer AMI |
| Device for Labs 0–8 | **Alveo U55C** (`xcu55c-fsvh2892-2L-e`, default); `KU5P` (`xcku5p-ffvb676-2-e`) fallback without Alveo license | **AWS F2 VU47P** (`xcvu47p-fsvh2892-2-e`, same die as U55C) |
| Setup time | 2–4 h (mostly downloading ~100 GB) | ~1 h, plus waiting for quota approvals ([PLAYBOOK-aws-setup](PLAYBOOK-aws-setup.md)) |
| Cost | $0 | ≈ $0.50/h while the instance runs, see [PLAYBOOK-aws-setup's cost section](PLAYBOOK-aws-setup.md#what-this-course-costs) |

An Apple Silicon Mac can't run Vivado. Use Path B, or the open-source fallback at the end.

---

## Which version, and why 2025.2

AWS's current FPGA Developer AMI (v1.19, Ubuntu 24.04 or Rocky Linux 8.10) ships **Vivado/Vitis
2025.2**. Using the same version locally means scripts and results transfer one-to-one.

Licensing also changed after 2025.2:

- **Alveo U55C (`xcu55c-fsvh2892-2L-e`, course default):** the Vitis/XRT flow needs no license,
  and raw Vivado RTL synthesis is covered by AMD's free annual
  [Vivado-for-Alveo license](https://www.amd.com/en/products/accelerators/alveo/vivado-for-alveo.html).
- **≤ 2025.2 (no Alveo license):** the free *ML Standard* edition needs no license and covers small
  and mid-size parts such as Kintex UltraScale+ **KU5P** (`PART=xcku5p-ffvb676-2-e`). Its simulator
  (xsim) has no size limits.
- **2026.1 and later:** tiered subscriptions. The free **BASIC** tier covers 7-series, Spartan/Artix
  UltraScale+, Kintex UltraScale+ KU3P/KU5P, Zynq UltraScale+ ZU1–ZU7 and Kria, but with *limited*
  simulation and debug features. Generic Virtex UltraScale+ (F2's VU47P) needs the paid CORE tier or
  above ($1,200/year node-locked). Vitis flows that call Vivado also need a valid tier license.
- **On AWS:** the FPGA Developer AMI includes a full Vivado license for F2's VU47P
  (`PART=xcvu47p-fsvh2892-2-e`), at no extra charge.

So: locally, target the default **Alveo U55C** (with the free Alveo license) or override
`PART=xcku5p-ffvb676-2-e` for no-license ML Standard; on AWS, pass `PART=xcvu47p-fsvh2892-2-e`.

Vitis HLS needs a free license only for some IDE reporting features (Code Analyzer, Dataflow
viewer). The command-line flow in Labs 7–8 doesn't use them.

---

## Path A: local x86 Linux

**Machine.** x86-64 Linux; check UG973 (Vivado) and UG1742 (Vitis) 2025.2 for the exact supported
Ubuntu/RHEL versions. AMD's minimum for HLS work is 32 GB RAM (64 GB recommended). Plan ~200 GB of
disk for a full Vitis install. Installing only the device families you need cuts this a lot.

**Install.**
1. Create a free AMD account and download the **AMD Unified Installer 2025.2** (web installer,
   or the ~96 GB single-file download for offline installs) from AMD's FPGA tools download page.
2. Run the installer and choose **Vitis** (it includes Vivado and Vitis HLS). Under devices,
   select **Alveo / Virtex UltraScale+ HBM** (for the default U55C) and optionally **Kintex
   UltraScale+** (for the no-license KU5P fallback).
3. On Ubuntu, run the `installLibs.sh` script from the install directory as root (it installs
   required system libraries).
4. Apply AMD's patch for **AR000039913**, which fixes an xsim compilation bug in 2025.2 (the
   course's simulations use xsim). AWS's FPGA Developer AMIs from 1.19.1 on ship with it.
5. Python: `sudo apt-get install python3-numpy`, or a venv (`python3 -m venv ~/venv`, then
   `pip install numpy`). Ubuntu 24.04 refuses `pip install --user` into the system Python.

**Environment** (add to `~/.bashrc`; adjust the install path):
```bash
source /tools/Xilinx/2025.2/Vivado/settings64.sh
source /tools/Xilinx/2025.2/Vitis/settings64.sh
```

**Check:**
```bash
vivado -version          # Vivado v2025.2 ...
which xvlog xelab xsim   # the simulator, used by run_sim.sh
v++ --version            # used by run_hls.sh
cd labs/lab00_counter && ./run_sim.sh && ./run_impl.sh
```

---

## Path B: AWS

**Step-by-step guide: [PLAYBOOK-aws-setup.md](PLAYBOOK-aws-setup.md)** (account, budget, quotas, key pair,
IAM role, S3 bucket, instances, daily routine, teardown). The short version:

- Account on the **Paid** plan (the Free plan blocks the AMI and these instance types), MFA,
  a $50 budget alert, everything in **us-east-1**.
- Quotas, requested on day one: Standard vCPUs ≥ 8 (the default is 5, and `r6i.2xlarge` has
  8) and F vCPUs = 24 (one `f2.6xlarge`; the default is 0).
- Development instance: **FPGA Developer AMI (Ubuntu) ≥ 1.19.1** (Vivado/Vitis 2025.2, with
  AMD's xsim patch) on **`r6i.2xlarge`** (8 vCPU, 64 GiB, $0.504/h), 200 GiB gp3, role
  `fpga-dev-role` attached. AWS's guidance is at least 4 vCPU and 32 GiB, with compute- or
  memory-optimized types for synthesis. `m6i.2xlarge` (32 GiB, $0.384/h) is the budget option.
- F2 instance (`f2.6xlarge`, $1.98/h): Lab 9 hardware runs only.

On the development instance:
```bash
sudo apt-get update && sudo apt-get install -y python3-numpy python3-venv unzip
git clone -b f2 https://github.com/aws/aws-fpga.git ~/aws-fpga   # AWS HDK/SDK (Lab 9)
source ~/aws-fpga/hdk_setup.sh                                    # sets up Vivado for the HDK
# copy this course over (scp/rsync), then:
cd ~/fpga-llm-101/labs/lab00_counter && ./run_sim.sh
PART=xcvu47p-fsvh2892-2-e ./run_impl.sh                           # F2's actual FPGA (U55C twin)
```

**Stop the instance whenever you stop working.** Stopped instances cost only their EBS storage.

---

## Open-source fallback

Everything that simulates in this course also runs on a laptop (including Apple Silicon) with
open-source tools. That's how it was verified before shipping:

```bash
brew install verilator              # >= 5.036
pip install cocotb numpy pytest
SIM=verilator ./run_sim.sh          # any lab: same SystemVerilog testbench, Verilator instead of xsim
./run_csim_gcc.sh                   # Labs 7-8: HLS C simulation with plain g++ (AMD's ap_int headers)
pytest                              # the original cocotb testbenches (Labs 0-5, 9)
```

What you can't do this way: synthesis, place & route and timing for AMD parts, HLS synthesis, or
anything on F2. For open-source synthesis and timing on a Lattice ECP5, see `extras/opensource_synth`.
