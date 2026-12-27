# FINDINGS · 2026-12-12 · first AWS shakedown: VU47P builds, CL flow, AFI, impl benchmark

One session on a fresh `r8a.4xlarge` (`fpga-dev-r8a`, i-06e64fe67b8e4d45a, us-east-1c, FPGA
Developer AMI 1.19.2 / Ubuntu 24.04 / Vivado 2025.2, $1.278/h). Everything below was a first
real run unless noted. Account 356648481585, CLI profile `course`.

## Lab 9 is done through step 5

| Step | Result |
|---|---|
| VU47P OOC, Lab 0 | WNS +2.813 ns @ 4 ns (Fmax ~842 MHz), 6 LUT / 8 FF |
| VU47P OOC, `llm_accel_axil` | WNS +0.632 ns @ 4 ns (Fmax 297 MHz), 1,052 LUT, 1,124 FF, 19 RAMB36, 1 DSP, 76 LUTRAM — margin at the shell's 250 MHz confirmed on the real part |
| aws-fpga HDK | f2 branch v2.4.1 (2026-12-09); `hdk_setup.sh` clean; `create_new_cl.py` + `apply_to_cl.py` applied cleanly to the current template (written against Oct 2026's — no drift) |
| CL smoke test (AWS sim env, xsim) | **TEST PASSED first try**: ID/CFG reads OK, 1-row GEMV = 64 as predicted, 0 protocol errors |
| CL DCP build (`small_shell`) | **8 min 41 s** wall (README budgeted 1–2 h — F2 small_shell with a tiny CL is 10× cheaper than that), post-route slack **+0.683 ns** on `clk_main_a0` (250 MHz), no `.VIOLATED` artifacts |
| AFI | **afi-0afc42f10b8283a7f** / **agfi-0ba479ccc6db0c540**, state `available` ~25 min after submission; DCP + logs in `s3://fpga-llm-101-afi-356648481585/` |

Remaining: step 6 only — `sudo fpga-load-local-image -S 0 -I agfi-0ba479ccc6db0c540` on an
f2.6xlarge. Blocked by the F vCPU quota: granted 8 of the requested 24 (case still open);
the smallest F2 needs 24.

## Instance-sizing findings (now in `docs/PLAYBOOK-aws-setup.md` and `extras/impl_bench`)

- **Vivado used one core at ~100% nearly throughout** synthesis and P&R on the 16-vCPU box.
  Buy clock, not cores: `r8a.2xlarge` (4.5 GHz, 64 GiB, ~$0.64/h) is the sweet spot;
  `r6i.2xlarge` (3.5 GHz) trades ~22% clock for $0.14/h.
- **Memory, not CPU, sizes the instance** — but the cliff is farther than folklore: the CL+shell
  build and a 190k-LUT OOC build both peaked under 9 GB.
- RTL simulation: xsim is strictly single-threaded; Verilator parallelizes modestly
  (`--threads`) and its C++ build scales with `-j`. Multicore pays off only for regression
  fan-out (many tests/seeds/sweep points at once).
- The AMI's Vivado has **only F2-class Virtex US+ parts** — no KU5P (labs' default part fails
  there with `Invalid option value for '-part'`; use `PART=xcvu47p-fsvh2892-2-e`), no xcu50.

## extras/impl_bench (new): Vivado compile-time benchmark

N copies of the Lab 3 GEMV engine, LFSR-fed, XOR-fold chained (nothing constant-folds or
trims; harness adds no long paths). On this box, VU47P @ 4 ns:

| N | wall | peak mem | WNS | Fmax | LUT |
|---|---|---|---|---|---|
| 16 | 166 s | 6.4 GB | +0.690 ns | 302 MHz | 11,927 |
| 64 | 320 s | 6.7 GB | +0.596 ns | 294 MHz | 47,667 |
| 256 | 1,222 s | 8.6 GB | +0.357 ns | 274 MHz | 190,674 (~14% of device) |

~140 s fixed overhead; incremental cost grows superlinearly (3.2 → 4.7 s/engine); Fmax erodes
gently with fill; critical path stayed inside the engines at every N.

## extras/u50_bitstream (new, never built): the accelerator on a local Alveo U50

Raw-Vivado flow (XDMA AXI-Lite bridge → `llm_accel_axil`, same register map as F2). Facts
established (AMD docs, checked 2026-12-12): **Vivado-for-Alveo license is free** (annual, via
a web form); **JTAG is not required** — program QSPI flash over PCIe from the golden/base
image (`xbflash2`), cold-reboot, done; JTAG (maintenance port + Alveo Debug Kit) is the
recovery path. Blockers: no reachable Vivado install has xcu50 device support (AMI = F2 parts
only; minibox = KU5P only — add via `/mnt/data/Xilinx-installer` `xsetup -b Add`), and the
license form needs a human.

## Addendum: open-source suite on l2x01 (Xeon 6761P, 128 CPUs, 251 GiB) vs the Mac

Environment brought up on l2x01 (same layout as minibox: Verilator 5.054 from source in
`~/opt/verilator` — NFS home, so l2x02 inherits it — venv at `~/workspace-fpga/venv`, repo at
`~/workspace-fpga/fpga0`; no Vivado — installer is behind the AMD account). All tests pass on
both machines; times in seconds:

| test | Mac (M-series) | l2x01 (3.9 GHz Xeon) |
|---|---|---|
| per-lab Verilator sims (7 labs) | 4–8 each | 7–9 each |
| Lab 7/8 g++ csim | 2 / 3 | 3 / 4 |
| pytest (7 cocotb tests) | **25.5** | **174.5** (local disk; 188 on NFS) |
| pytest -n 7 (xdist) | — | 127 |

The gap is dominated by one test: lab9 `test_driver` (120,571 register transactions, the most
Python⇄VPI-chatty sim) — 8.75 s Mac vs 128 s l2x01 (~14×); the other six tests are 2.5–4×.
Explanations tested and **rejected**: NFS (local disk −7%), slow Xeon cores (a pure-Python
microbench ties the Mac: 66.6 vs 71.6 ms), Python version (a 3.13 venv via uv: 119 s vs 128 s
— no change; aside: uv-python + Verilator needs the venv's `bin` first on PATH, else
`verilator_includer` runs the system 3.10 against cocotb's 3.13 `PYTHONHOME` and dies at
`init_import_site`). Explanation that **held**: `scaling_governor=powersave` pins every core
at the 2.5 GHz base clock — confirmed mid-run — costing ~1.6× outright (fix needs sudo:
`cpupower frequency-set -g performance`); the rest is M-series IPC on the callback/branch-heavy
VPI boundary, which a flat arithmetic loop doesn't expose (the non-cocotb Verilator sims differ
by only ~1.5×). Parallelism floor: pytest `-n 7` = 127 s, the longest single test. 128 cores
pay for regression fan-out, not single sims; the laptop stays the interactive-sim machine.

## Account state after today

- Quotas (us-east-1): Standard 16 (granted), F **8** (24 requested, case open), G/VT **0**
  (16 requested 2026-12-06, case open), everything else 0.
- `fpga-dev-ssh` SG allows 172.92.8.78/32 and 176.122.130.163/32 on 22.
- Cost of the day: ~3.5 h of r8a.4xlarge ≈ **$4.50**, plus pennies of S3/EBS. AFI generation
  itself is free.
