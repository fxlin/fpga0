# 05 · What this course costs on AWS

Prices are **us-east-1 on-demand, Linux**, as published in November 2026. Check the EC2 pricing
page before you start; other regions are a little higher.

## Unit prices

| Item | What it's for | Price |
|---|---|---|
| `r6i.2xlarge` (8 vCPU, 64 GiB) | development + all builds (recommended) | $0.504 / h |
| `m6i.2xlarge` (8 vCPU, 32 GiB) | budget development instance | $0.384 / h |
| `f2.6xlarge` (1 × VU47P FPGA, 24 vCPU, 256 GiB) | Lab 9 hardware runs only | $1.98 / h on-demand; spot ~$0.70 / h (can be interrupted) |
| `f2.12xlarge` / `f2.48xlarge` (2 / 8 FPGAs) | not needed | $3.96 / h, $15.84 / h |
| FPGA Developer AMI (incl. Vivado license for VU47P) | tools | $0 |
| EBS gp3 storage | the instances' disks | ~$0.08 per GB-month, billed even while stopped |
| AFI creation, S3 for design checkpoints | Lab 9 | no AFI fee found in AWS's docs; S3 for a few tarballs ≈ cents |
| public IPv4 address | every running instance gets one | $0.005 / h while running; an Elastic IP costs the same even while stopped |
| CloudWatch auto-stop alarm ([04](04-aws-setup.md#11-daily-routine-start-work-stop)) | guard against forgotten instances | ~$0.10 per alarm-month |
| AWS Budgets alert, CloudShell | guardrails, CLI | $0 |

## Estimate for the whole course

| Activity | Instance | Hours (estimate) | Cost |
|---|---|---|---|
| Labs 0–8: sims, Vivado implementations, HLS runs | r6i.2xlarge | 20 | $10.08 |
| Lab 9: AWS sim + 2 CL builds (DCP) | r6i.2xlarge | 4 | $2.02 |
| Lab 9: load AFI, run, experiment | f2.6xlarge | 3 | $5.94 |
| Storage: one 200 GB volume for a month | EBS gp3 | — | $16.00 |
| Public IPv4 while instances run | — | 27 | $0.14 |
| **Total** | | | **≈ $34** |

How the numbers were chosen:
- **20 h for Labs 0–8** is active working time with the instance running. Each simulation takes
  seconds to minutes. Each out-of-context Vivado run on these small modules should take minutes,
  not hours. If you leave the instance up while reading, scale accordingly: $0.50/h adds up slowly.
- **CL build time** is an estimate. The F2 shell and CL go through full implementation on a
  large device. AWS reports one design that built in 30 minutes on F2's flow (vs 2.5 h on F1), and
  our CL is small. Budget 1–2 h per build, plus waiting for AFI generation, which runs on AWS's
  side and doesn't bill your instance.
- **3 h of F2** is enough to load the AFI, run the host program a few times, and try a variation.
  Building happens on the cheap instance; launch the F2 instance only after `describe-fpga-images`
  says the AFI is `available`.
- **Storage dominates** if you keep a volume for a month. Delete volumes (and old snapshots) when
  you're done, or the course keeps costing ~$0.50/day after you've finished.

Local x86 machine instead: the tools cost $0, so the AWS bill drops to Lab 9 only (≈ $8 compute
+ prorated storage). You still need AWS for Lab 9's builds, because a local Vivado 2025.2 free
edition (or 2026.1 BASIC) has no license for the VU47P.

## How it goes wrong (and how to avoid it)

| Mistake | Cost | Guard |
|---|---|---|
| `f2.6xlarge` left running over a weekend | ~$143 (72 h) | budget alarm; stop it the moment a run ends |
| `f2.6xlarge` forgotten for a week | ~$333 | same; a CloudWatch alarm on low CPU that stops the instance |
| launching `f2.48xlarge` by mistake | $15.84/h | double-check the instance type; the quota of 24 vCPUs also blocks it |
| dev instance running 24/7 for a month | ~$368 | stop it at the end of each session |
| stopping instead of terminating, forever | ~$16/month per 200 GB | terminate + delete volumes when finished |
| Elastic IP kept after the course | ~$3.60/month | release it ([04](04-aws-setup.md#14-when-youre-done-with-the-course-teardown), teardown) |

Setup steps, guardrails and teardown: [04-aws-setup.md](04-aws-setup.md).

Sources: AWS public IPv4 pricing announcement ($0.005/IP-hour); AWS EC2 F2 product page and FPGA Developer AMI documentation (AMI is free, includes the
VU47P Vivado license); EC2 on-demand prices for f2/r6i/m6i in us-east-1 as listed by third-party
price trackers (Vantage, DoiT, Holori) in November 2026; AWS HPC blog on F2 build times.
