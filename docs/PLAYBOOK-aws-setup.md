# Playbook · AWS from zero: account, guardrails, instances, cost

This guide takes you from no AWS account to the setup the course uses:

```
 your laptop ──ssh──► fpga-dev   (r6i.2xlarge, FPGA Developer AMI)   Labs 0–9: sims, Vivado, HLS, CL builds
                         │  create_afi.py (instance role, no keys)
                         ▼
                     S3 bucket ──► AWS builds the AFI (afi-… / agfi-…)
                                                   │ fpga-load-local-image
 your laptop ──ssh──► fpga-run   (f2.6xlarge) ◄────┘                       Lab 9 hardware runs only
```

**Time:** about an hour of console work, plus waiting for the two quota approvals (hours to a
few days). Start steps 1–5 before you need them.
**Cost of the setup itself:** $0. You pay only for running instances and storage
([what this course costs](#what-this-course-costs), at the end of this guide: ≈ $34 total).

| Step | What | Needed for | Wait |
|---|---|---|---|
| 1 | account on the **Paid** plan | everything | minutes |
| 2 | MFA on root, an admin user | everything | — |
| 3 | budget alert | everything | — |
| 4 | one region: `us-east-1` | everything | — |
| 5 | vCPU quotas: Standard ≥ 8, F = 24 | Labs 0–9 / Lab 9 step 6 | hours to days |
| 6 | key pair + security group | connecting | — |
| 7 | IAM role for the instances | Lab 9 AFI creation | — |
| 8 | S3 bucket | Lab 9 AFI creation | — |
| 9–11 | launch, connect, daily routine | Labs 0–9 | — |
| 12 | optional GUI (Amazon DCV) | nothing required | — |
| 13 | F2 instance | Lab 9 step 6 | — |
| 14 | teardown | end of course | — |

Names used throughout: key pair `fpga-dev`, security group `fpga-dev-ssh`, role `fpga-dev-role`,
bucket `fpga-llm-101-afi-<account-id>`, instances `fpga-dev` and `fpga-run`.

---

## AWS concepts used in this guide

Skip this if you already work in AWS. If you come from GCP or Azure, read at least the
"project" row: AWS has no such object.

This guide assumes a personal, standalone account that you create yourself in step 1.

### Who you are: the account and three kinds of login

AWS has separate identity systems, and their sign-in pages look alike.

| Identity | What it is | Signs in with | Used here |
|---|---|---|---|
| **AWS account** | The container: it owns every resource, gets the bill, and has a 12-digit ID (`123456789012`). It is not a person | — | step 1 |
| **Root user** | The account's owner identity, created with it. Can do everything, including closing the account, and can't be restricted by IAM policies | the account's email + password | steps 1–2, then never again |
| **IAM user** | A named identity *inside one account*, with long-lived credentials: a password for the console and, optionally, access keys for the CLI. Has no permissions until a policy grants them | account ID (or alias) + user name + password | `admin`, step 2 |
| **AWS Builder ID** | A *personal* profile for AWS's developer services: Kiro / Amazon Q Developer, CodeCatalyst, Skill Builder, re:Post, the AWS Community. It is free, belongs to you and not to an employer, and **is not attached to any AWS account** | email + password at `profile.aws.amazon.com` | not used |

One account holds many identities, and each IAM user or role belongs to exactly one account:

```
AWS account 123456789012
├── root user                 exactly 1: the account's email
├── IAM user  admin           ┐
├── IAM user  alice           ├ 0..many, each with its own password/keys and policies
├── IAM user  ci-bot          ┘
└── IAM role  fpga-dev-role   0..many, no credentials, assumed when needed
```

They all share the account's resources, bill and quotas; what differs is what each one's
policies allow. An IAM user name is unique only within its account, which is why the IAM-user
sign-in page asks for the account ID first. This guide creates only `admin` and
`fpga-dev-role`; `alice` and `ci-bot` are examples.

Two consequences:

- A Builder ID can't launch an instance, see a bill or request a quota. If you made one for an
  AI coding tool or an AWS training course, you still have to create an AWS account in step 1.
  The same email address can be used for both; they stay separate logins with separate passwords.
- On the console sign-in page, choose **Root user** (email) or **IAM user** (account ID + user
  name) deliberately. "Wrong password" often means the wrong kind of login was picked.

### What you're allowed to do: policies and roles

| Concept | What it is | Used here |
|---|---|---|
| **Policy** | A JSON document listing allowed (or denied) API actions on resources, e.g. `s3:PutObject` on one bucket. Everything is denied unless a policy allows it. *Managed* policies are reusable (AWS ships `AdministratorAccess`); *inline* policies belong to one user or role | steps 2, 7 |
| **IAM role** | An identity with policies but **no password or keys**. Something trusted *assumes* it and receives temporary credentials that expire and rotate automatically. The role's *trust policy* says who may assume it | `fpga-dev-role`, step 7 |
| **Instance profile** | The wrapper that attaches a role to an EC2 instance. Programs on the instance (the AWS CLI, `create_afi.py`) then get the role's credentials with no configuration | step 9 |
| **Access key** | A long-lived ID + secret pair for an IAM user, for use outside the console. A leaked key is the usual way accounts get abused for crypto mining, so this guide creates none | — |
| **ARN** | The full name of any resource: `arn:aws:s3:::my-bucket/*`, `arn:aws:iam::123456789012:role/fpga-dev-role`. Policies refer to resources by ARN | step 7 |

A user is for a person and has standing credentials. A role is for a machine or a temporary
task and has none. That is why the instances get a role and you get a user.

### Where things live, and what bounds them

| Concept | What it is | Used here |
|---|---|---|
| **"Project"** | Doesn't exist in AWS. GCP's project (and Azure's subscription) maps to the **AWS account**: it is the unit of isolation, billing and quotas. Inside one account, resources sit in flat per-region lists; you group them only by naming convention or by **tags** (key/value labels that can also split the bill). Teams that want separate projects create separate accounts | names starting with `fpga-` |
| **Region / Availability Zone** | A region (`us-east-1`) is an independent copy of AWS in one geographic area; almost every resource belongs to exactly one. An AZ (`us-east-1a`) is one data-center group inside it; a subnet picks the AZ | steps 4, 13 |
| **Service quota** | A per-account, per-region ceiling on a resource, here vCPUs of running instances. New accounts start low and F instances start at 0 | step 5 |
| **Console / CLI / CloudShell** | Three front ends to the same APIs: the web console, the `aws` command, and a browser terminal inside the console with `aws` already authenticated as you | throughout |

---

## 1. Create the account, on the Paid plan

Go to aws.amazon.com → **Create an AWS account**. You need an email address (it becomes the
root user's login), a credit or debit card, and a phone for verification. Support plan: **Basic**
(free); quota increases don't need paid support.

**Choose the Paid plan.** Since July 2025, new accounts choose between a *Free plan* and a
*Paid plan*. The Free plan blocks some AWS Marketplace products and limits EC2 to small instance
types, so the FPGA Developer AMI, `r6i.2xlarge` and `f2.6xlarge` are out of reach. New-account
credits still apply on the Paid plan. If you already picked Free: Billing and Cost Management →
**Upgrade plan**.

## 2. Lock down the root user, then stop using it

Signed in as root:

1. Account menu (top right) → **Security credentials** → **Assign MFA device**
   (authenticator app or passkey).
2. Account menu → **Account** → *IAM user and role access to Billing information* → **Edit** →
   **Activate**. Without this, the admin user below can't see bills or budgets.
3. **IAM → Users → Create user**, e.g. `admin`. Tick *Provide user access to the AWS Management
   Console*. The console suggests IAM Identity Center; for a one-person learning account a plain
   IAM user is fine. Permissions: **Attach policies directly → `AdministratorAccess`**.
   Save the account-specific sign-in URL it shows.
4. Sign out, sign in as `admin`, and add MFA to `admin` too (IAM → Users → admin →
   Security credentials).

**Create no access keys.** Command-line work against your account happens in **CloudShell** (the
`>_` icon in the console's top bar: a browser terminal with the AWS CLI, logged in as you, free)
or on the instances (which use the IAM role from step 7). No long-lived secret ever sits on
your laptop or an instance.

## 3. Budget alert (before launching anything)

Billing and Cost Management → **Budgets → Create budget → Use a template → Monthly cost
budget**. Amount **$50**, your email. Budgets without actions are free.

Billing data refreshes only a few times a day, so this is a smoke detector, not a circuit
breaker. The circuit breakers are stopping instances when you're done and the auto-stop alarm in
step 11. A forgotten `f2.6xlarge` costs ~$48/day.

## 4. Pick one region: us-east-1 (N. Virginia)

Region selector, top right. F2 is in eight regions, but `us-east-1` is where `f2.6xlarge` has
been since launch, AWS's AMI table lists IDs for it, and this course's prices are from it.

Almost everything is regional: instances, key pairs, security groups, buckets, AFIs, quotas.
Create all of it in `us-east-1`. **If an instance or key pair "disappeared", check the region
selector first.**

## 5. Request vCPU quotas (start now)

Quotas count the vCPUs of *running* instances per family. Two matter here:

| Quota (Service Quotas → Amazon EC2) | Code | AWS default | Request | Why |
|---|---|---|---|---|
| Running On-Demand Standard (A, C, D, H, I, M, R, T, Z) instances | `L-1216C47A` | 5 | **16** if below 8 | `r6i.2xlarge` has 8 vCPUs |
| Running On-Demand F instances | `L-74FC7D96` | 0 | **24** | one `f2.6xlarge` = 24 vCPUs |

Your account may already have more than the default for Standard (EC2 raises quotas with usage).
Check, and request only what's missing. In CloudShell:

```bash
for q in L-1216C47A L-74FC7D96; do
  aws service-quotas get-service-quota --service-code ec2 --quota-code $q \
      --region us-east-1 --query 'Quota.[QuotaName,Value]' --output text
done

aws service-quotas request-service-quota-increase --service-code ec2 \
    --quota-code L-74FC7D96 --desired-value 24 --region us-east-1
aws service-quotas request-service-quota-increase --service-code ec2 \
    --quota-code L-1216C47A --desired-value 16 --region us-east-1     # only if < 8

# later: status (PENDING / CASE_OPENED / APPROVED / DENIED)
aws service-quotas list-requested-service-quota-change-history --service-code ec2 \
    --region us-east-1 --query 'RequestedQuotas[].[QuotaName,DesiredValue,Status]' --output table
```

Or in the console: Service Quotas → AWS services → Amazon EC2 → search the quota name →
**Request increase at account level**.

F-instance requests are often reviewed by a person, who may follow up in the Support Center case.
A short, concrete answer helps:

> Learning FPGA development with the AWS F2 HDK. I need one f2.6xlarge in us-east-1 for a few
> hours at a time to load and test my own AFIs; development and builds run on non-F instances.

## 6. Key pair and security group

**Key pair.** EC2 → Key pairs → **Create key pair**: name `fpga-dev`, type ED25519, format `.pem`.
The browser downloads `fpga-dev.pem`; AWS keeps no copy.

```bash
mkdir -p ~/.ssh && mv ~/Downloads/fpga-dev.pem ~/.ssh/ && chmod 400 ~/.ssh/fpga-dev.pem
```

(Windows: OpenSSH is built into PowerShell; keep the key in `%USERPROFILE%\.ssh` and remove other
users' access to the file if `ssh` complains about its permissions.)

**Security group.** EC2 → Security groups → **Create security group**: name `fpga-dev-ssh`,
default VPC, one inbound rule: **SSH, TCP 22, Source = My IP**. Leave outbound as is. Nothing
else is opened; the optional GUI goes through SSH (step 12). When your home IP changes, edit the
rule and pick *My IP* again.

## 7. IAM role for the instances

`create_afi.py` (Lab 9) uploads your design to S3 and calls the EC2 API. It gets credentials
from a role attached to the instance, so nothing secret lives on the instance.

1. IAM → Roles → **Create role** → Trusted entity: **AWS service**, use case **EC2** → Next.
2. Skip the managed-policy list → name `fpga-dev-role` → **Create role**. (The console also
   creates the matching instance profile.)
3. Open the role → **Add permissions → Create inline policy → JSON**. Paste
   [`aws/fpga-dev-role-policy.json`](aws/fpga-dev-role-policy.json), replace both
   `YOUR-AFI-BUCKET` with your bucket name from step 8 → name it `afi-creation` → Create.

What each statement is for:

| Statement | Actions | Used by |
|---|---|---|
| S3BucketDiscovery | `s3:ListAllMyBuckets`, `s3:GetBucketLocation` | `create_afi.py` listing buckets in the region |
| S3AfiBucket | `s3:ListBucket`, `s3:PutObject`, `s3:GetObject` on your bucket only | uploading the DCP tarball; AFI logs |
| AfiCreateAndDescribe | `ec2:CreateFpgaImage`, `ec2:DescribeFpgaImages` | creating the AFI, polling its state |
| F2RegionDiscovery… | `ec2:DescribeInstanceTypeOfferings` | see below |

The first three are AWS's documented minimum. AWS lists the fourth as optional, but
`create_afi.py` (aws-fpga v2.3.5) uses it to find F2 regions whenever it has credentials. It
ignores errors, so without the permission it ends up with an empty region list and rejects every
region, including `us-east-1`.

## 8. S3 bucket for AFIs

Bucket names are global, so include your account ID. In CloudShell:

```bash
ACCT=$(aws sts get-caller-identity --query Account --output text)
BUCKET=fpga-llm-101-afi-$ACCT
aws s3 mb s3://$BUCKET --region us-east-1
echo $BUCKET            # put this name into the role policy (step 7)
```

New buckets block public access by default; leave that on. A few DCP tarballs cost cents per month.

## 9. Launch the development instance

EC2 → Instances → **Launch instances**:

| Field | Value |
|---|---|
| Name | `fpga-dev` |
| Application and OS Images | **Browse more AMIs → AWS Marketplace AMIs →** search `FPGA Developer AMI` → **FPGA Developer AMI (Ubuntu)** → Select; accept the free subscription when prompted |
| AMI version | **1.19.1 or later** (Vivado/Vitis 2025.2 with AMD's xsim patch AR000039913 preinstalled; the course's simulations use xsim). AWS's docs list 1.19.2 (Ubuntu 24.04) as `ami-017bd23ff95264395` in us-east-1 |
| Instance type | `r6i.2xlarge` (8 vCPU, 64 GiB). Budget option: `m6i.2xlarge` |
| Key pair | `fpga-dev` |
| Network settings → Edit | default VPC, any subnet, *Auto-assign public IP* **Enable**, *Select existing security group* → `fpga-dev-ssh` |
| Configure storage | **200 GiB gp3** (if the AMI's default is larger, keep the default) |
| Advanced details → IAM instance profile | `fpga-dev-role` |
| Advanced details → Shutdown behavior | Stop (the default) |

**Launch**, then wait for *Running* and *2/2 checks passed* (a minute or two).

**Don't buy cores for Vivado — buy clock speed.** During the Lab 9 CL build on a 16-vCPU
`r8a.4xlarge` (2026-12-12) exactly one core sat at 100% nearly throughout: synthesis and
place-and-route are dominated by single-threaded phases (Vivado parallelizes a few steps, with a
default cap of 8 threads, but the critical path is sequential). What actually sizes the instance
is RAM — a VU47P shell build peaks in the tens of GB, and running out mid-build is the expensive
failure. So prefer the highest-frequency family that reaches 64 GiB: `r8a.2xlarge` (8 vCPU,
64 GiB, 4.5 GHz, ~$0.64/h) builds faster than `r6i.2xlarge` (3.5 GHz, $0.504/h) for a ~27% price
premium, and a 4xlarge of anything is wasted money.

## 10. Connect and set up (first time)

Copy the instance's **Public IPv4 address** from the console. From your laptop:

```bash
ssh -i ~/.ssh/fpga-dev.pem ubuntu@<public-ip>
```

Add this to `~/.ssh/config` so later it's just `ssh fpga-dev` (VS Code's Remote-SSH uses it too):

```
Host fpga-dev
    HostName <public-ip>        # changes after every stop/start
    User ubuntu
    IdentityFile ~/.ssh/fpga-dev.pem
    ServerAliveInterval 60
```

On the instance, once:

```bash
tmux new -s fpga                       # Vivado builds run in the foreground; tmux survives disconnects
head -30 ~/src/RELEASE_NOTES.md        # AMI release notes: confirm the version
vivado -version                        # Vivado v2025.2
# if vivado isn't found (e.g. in a non-login shell): source /etc/profile.d/default_module.sh

sudo apt-get update && sudo apt-get install -y python3-numpy python3-venv unzip
echo 'export AWS_DEFAULT_REGION=us-east-1' >> ~/.bashrc && source ~/.bashrc

# AWS CLI: install v2 if the AMI doesn't have it
aws --version || ( cd /tmp && curl -sSLo awscliv2.zip \
    https://awscli.amazonaws.com/awscli-exe-linux-x86_64.zip && unzip -q awscliv2.zip && sudo ./aws/install )
aws sts get-caller-identity            # Arn should contain assumed-role/fpga-dev-role/
aws s3 ls s3://fpga-llm-101-afi-<account-id>    # no output, no error: role and bucket are OK

git clone -b f2 https://github.com/aws/aws-fpga.git ~/aws-fpga
source ~/aws-fpga/hdk_setup.sh         # first run ~2 min: checks Vivado, downloads the F2 shells
```

Why `python3-numpy` from apt and not `pip install --user`: Ubuntu 24.04 refuses user-wide pip
installs into the system Python, and the apt package is also visible to the `sudo python3` used
on the F2 instance. The course's generators give bit-identical outputs with this numpy (1.26)
and numpy 2.x.

Copy the course over and run the first lab. From your laptop:

```bash
scp fpga-llm-101-amd.zip fpga-dev:~
```

On the instance:

```bash
unzip -q fpga-llm-101-amd.zip
cd ~/fpga-llm-101/labs/lab00_counter && ./run_sim.sh && ./run_impl.sh
```

(Or `rsync -av fpga-llm-101/ fpga-dev:fpga-llm-101/` to sync edits you make locally.)

## 11. Daily routine: start, work, stop

1. **Start:** console → Instances → `fpga-dev` → Instance state → **Start**. Copy the new
   public IP into `~/.ssh/config`. (An Elastic IP keeps the address fixed, for $0.005/h even
   while stopped, ~$3.60/month.)
2. **Work:** `ssh fpga-dev`, then `tmux attach -t fpga`.
3. **Stop:** `sudo shutdown -h now` on the instance (shutdown behavior is *Stop*), or Instance
   state → **Stop**. A stopped instance bills only its disk (200 GiB ≈ $0.53/day). Its public
   IP is released.

**Auto-stop alarm (set once).** Instances → select `fpga-dev` → Actions → Monitor and
troubleshoot → **Manage CloudWatch alarms** → Create an alarm: alarm action **Stop**; CPU
utilization, average, **< 2 %** for **12 consecutive 5-minute periods** (1 hour). One busy core
on 8 vCPUs is 12.5 %, so a running simulation or build keeps the instance alive; an idle shell
doesn't. Cost: about $0.10 per alarm-month.

**Find strays:** the console's **EC2 Global View** lists instances in every region.

## 12. Optional: Vivado's GUI through Amazon DCV

The course is command-line only. If you want the Vivado/Vitis GUIs, follow AWS's guide *Using
EC2 Instances with a GUI* for the FPGA Developer AMI. It installs a desktop and the DCV
server. Follow its warning to skip the protocol-setup step. Two adjustments:

1. **DCV licensing on EC2** needs the instance to read AWS's license bucket. Add a statement to
   the role's inline policy:
   ```json
   { "Sid": "DcvLicense", "Effect": "Allow", "Action": "s3:GetObject",
     "Resource": "arn:aws:s3:::dcv-license.us-east-1/*" }
   ```
2. **Don't open port 8443 to the internet**; tunnel it over SSH instead:
   ```bash
   ssh -L 8443:localhost:8443 fpga-dev      # then browse https://localhost:8443
   ```
   AWS's guide opens TCP+UDP 8443 in the security group instead. UDP (DCV's QUIC transport)
   can't go through an SSH tunnel; TCP works fine for this.

No GPU is needed. Over a remote link, the GUI feels laggier than a local one.

## 13. The F2 instance (Lab 9 step 6 only)

Launch only when the F quota is approved **and** your AFI is ready:

```bash
aws ec2 describe-fpga-images --fpga-image-ids afi-XXXXXXXX --query 'FpgaImages[0].State'
# {"Code": "available"}
```

Launch as in step 9, with these differences:

| Field | Value |
|---|---|
| Name | `fpga-run` |
| Instance type | **`f2.6xlarge`** (double-check: `f2.48xlarge` is 8× the price; the 24-vCPU quota blocks it anyway) |
| Storage | the AMI's default; nothing is built here |
| Key pair, security group, IAM role | same as `fpga-dev` (the role lets you run `describe-fpga-images` here too) |

Add a `Host fpga-run` entry to `~/.ssh/config`, copy the course over, then follow
[Lab 8 How to run](../labs/lab08_aws_f2/README.md#how-to-run). F2's 940 GiB local NVMe disk is
instance storage, erased on stop. Keep nothing there.

**Terminate it as soon as you're done** (Instance state → Terminate): $1.98/h. If you'll be
back within days, *Stop* is fine too.

Notes:
- *Insufficient capacity* at launch: pick a different subnet (= Availability Zone) under
  Network settings and retry, or try later. AFIs are regional; to use another region, copy
  the AFI there first (`aws ec2 copy-fpga-image`).
- Spot (`~$0.70/h`) needs a separate quota (*All F Spot Instance Requests*, default 0) and can be
  interrupted. It saves ~$4 on a 3-hour session, so it's rarely worth the second request.

## 14. When you're done with the course: teardown

In `us-east-1` (and EC2 Global View for anything elsewhere):

1. **EC2 → Instances:** terminate `fpga-dev` and `fpga-run`.
2. **EC2 → Volumes:** delete any volume in state *available*. Root volumes are deleted on
   termination by default; extra volumes aren't.
3. **EC2 → Snapshots, AMIs, Elastic IPs:** delete or release anything you created.
4. **CloudWatch → Alarms:** delete the auto-stop alarms.
5. **CloudShell:**
   ```bash
   aws ec2 describe-fpga-images --owners self --region us-east-1 \
       --query 'FpgaImages[].[FpgaImageId,Name,State.Code]' --output table
   aws ec2 delete-fpga-image --fpga-image-id afi-XXXXXXXX --region us-east-1   # each AFI
   aws s3 rb s3://fpga-llm-101-afi-<account-id> --force                        # bucket + contents
   ```
6. Keep the budget, and check next month's bill (Billing → Bills) for anything you missed.

---

## What this course costs

Prices are **us-east-1 on-demand, Linux**, as published in November 2026. Check the EC2 pricing
page before you start; other regions are a little higher.

### Unit prices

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
| CloudWatch auto-stop alarm ([step 11](#11-daily-routine-start-work-stop)) | guard against forgotten instances | ~$0.10 per alarm-month |
| AWS Budgets alert, CloudShell | guardrails, CLI | $0 |

### Estimate for the whole course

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

### How it goes wrong (and how to avoid it)

| Mistake | Cost | Guard |
|---|---|---|
| `f2.6xlarge` left running over a weekend | ~$143 (72 h) | budget alarm; stop it the moment a run ends |
| `f2.6xlarge` forgotten for a week | ~$333 | same; a CloudWatch alarm on low CPU that stops the instance |
| launching `f2.48xlarge` by mistake | $15.84/h | double-check the instance type; the quota of 24 vCPUs also blocks it |
| dev instance running 24/7 for a month | ~$368 | stop it at the end of each session |
| stopping instead of terminating, forever | ~$16/month per 200 GB | terminate + delete volumes when finished |
| Elastic IP kept after the course | ~$3.60/month | release it ([teardown](#14-when-youre-done-with-the-course-teardown)) |

---

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| Marketplace AMI or instance type unavailable, plan-related message | account is on the Free plan: upgrade (step 1) |
| `You have requested more vCPU capacity than your current vCPU limit of 5 allows` | Standard quota (step 5) |
| `VcpuLimitExceeded` launching `f2.6xlarge` | F quota not yet approved (step 5) |
| `InsufficientInstanceCapacity` | another subnet/AZ, or later (step 13) |
| `ssh: connect … Operation timed out` | home IP changed (edit the SG rule), instance stopped, or old IP after a restart |
| `Permission denied (publickey)` | user must be `ubuntu`; key must be `chmod 400` |
| `create_afi.py`: "Region 'us-east-1' does not support F2", `--region: invalid choice`, or an empty region menu | role lacks `ec2:DescribeInstanceTypeOfferings` (step 7), or no credentials: `aws sts get-caller-identity` |
| `create_afi.py`: `AccessDenied` on S3 | bucket name in the role policy doesn't match, or the bucket is in another region |
| `create_afi.py`: `ModuleNotFoundError` (pydantic, mypy_boto3…) | `source $AWS_FPGA_REPO_DIR/hdk/scripts/start_venv.sh` first |
| build dies when the SSH connection drops | run builds inside `tmux` |
| disk full during a build | EC2 → Volumes → Modify → bigger size, then on the instance: `sudo growpart /dev/nvme0n1 1 && sudo resize2fs /dev/nvme0n1p1` (check names with `lsblk`) |
| an instance or key "vanished" | wrong region selected in the console |

## What this guide is based on

AWS documentation as of November 2026: the Free Tier plan pages, EC2 instance quotas, the
F2 developer kit user guide (AMI table), *Setting Up IAM Roles for Use with the AWS EC2 FPGA
Development Kit*, *Using EC2 Instances with a GUI*, and the public IPv4 pricing announcement.
`create_afi.py` behavior comes from reading aws-fpga v2.3.5 (`hdk/scripts/create_afi.py`,
`wait_for_afi.py`). Prices: AWS public IPv4 pricing announcement ($0.005/IP-hour); AWS EC2 F2
product page and FPGA Developer AMI documentation (AMI is free, includes the VU47P Vivado
license); EC2 on-demand prices for f2/r6i/m6i in us-east-1 as listed by third-party price
trackers (Vantage, DoiT, Holori) in November 2026; AWS HPC blog on F2 build times.
The steps have **not** been executed in an AWS account from this guide's
build environment; console labels drift, so if a button is named slightly differently, look
nearby. AWS also has an [AWS FPGA Workshop](https://catalog.us-east-1.prod.workshops.aws/workshops/9391f9b2-8011-460c-ab4c-ac8ff1adcf03/en-US)
covering the same ground with screenshots.
