# Playbook · Buying your own FPGA: what $100–$300 gets you

The course needs no board: Labs 0–8 run in simulation and OOC implementation, and Lab 9 rents a
VU47P on AWS by the hour. But after the course you may want hardware you own — no hourly meter, no
quota approvals, and a host driver talking to your own silicon. This doc covers what's worth
buying, what the free Vivado license actually allows, and why you rent the big parts.

All prices were checked 2026-11-22 and will drift; sources are linked.

---

## The license wall comes first

A board is only useful if your Vivado edition can **build bitstreams for its device**. The free
edition's device list (see [PLAYBOOK-setup-amd-tools](PLAYBOOK-setup-amd-tools.md#which-version-and-why-20252)) decides more
than the price tag does:

| Device family | Free edition (≤ 2025.2 Standard; 2026.1+ BASIC) |
|---|---|
| 7-series (Artix-7, Zynq-7000, small Kintex-7) | yes |
| Artix/Spartan UltraScale+ | yes |
| Kintex UltraScale+ KU3P, **KU5P** | yes (no-license fallback part) |
| Kintex UltraScale+ KU9P–KU19P | **no** — paid tier |
| Zynq UltraScale+ ZU1–ZU7, Kria K26 | yes |
| **Alveo U55C** (`xcu55c`, course default) & other Alveos | yes — free Vitis/XRT flow + free annual Vivado-for-Alveo license |
| Generic Virtex UltraScale+ (incl. F2's VU47P) | **no** — paid tier; free on the AWS AMI |

Vivado **Lab Edition** (free) can *program and debug* any device, but not synthesize for it — it
doesn't rescue a board whose part is behind the wall. If you installed only the KU5P device files
(the minimal install in [PLAYBOOK-setup-amd-tools](PLAYBOOK-setup-amd-tools.md)), add families later with
`xsetup -b Add` from the same installer.

## If you want a host + accelerator system: Zynq boards

These put ARM cores and FPGA fabric on one die. The CPU runs Linux and your host driver talks to
your AXI-Lite peripheral through the processing-system bridge (via UIO or `/dev/mem`) — the Lab 9
model with the PCIe hop replaced by an on-chip bus.

- **Kria KV260 Vision AI Starter Kit** — $249 list, [$274 at
  Newark](https://www.newark.com/amd/sk-kv260-g/vision-ai-startr-kit-arm-cortex/dp/57AJ1105) /
  [$308 at DigiKey](https://www.digikey.com/en/products/detail/amd/SK-KV260-G/13985269). Zynq
  UltraScale+ (K26 SOM): the **same fabric generation and DSP48E2 slices as the KU5P**, so Lab 6
  timing behavior and the `use_dsp` gotchas transfer directly. Quad-core A53 running Ubuntu, power
  supply included, no JTAG probe needed. The best single purchase for this course's material.
- **PYNQ-Z2** — [$129 via the AMD University
  Program](https://amd.com/en/corporate/university-program/aup-boards/pynq-z2.html) (open to
  anyone), ~$199–259 retail. Zynq-7000 + the PYNQ framework: the host side stays in Python, so the
  Lab 9 driver ports almost unchanged. 7-series fabric (DSP48E1, slower), so timing numbers won't
  match the labs.

## If you want the real PCIe flow: M.2 Artix-7 cards

For the actual Lab 9 transport — host CPU, PCIe enumeration, BARs, a kernel driver — on your own
x86 Linux machine:

- **RHS Research NiteFury II** (XC7A200T, 1 GB DDR3) — ~$80–200 on Amazon
  ([price history](https://camelcamelcamel.com/product/B0B9FMBF6C)); **LiteFury** (XC7A100T) —
  [~$99–109](https://www.joelw.id.au/FPGA/CheapFPGADevelopmentBoards). M.2 M-key, PCIe Gen2 x4.
  AMD's free XDMA IP provides the PCIe-to-AXI-Lite bridge, the open-source
  [`dma_ip_drivers`](https://github.com/Xilinx/dma_ip_drivers) kernel module runs on the host, and
  `llm_accel_axil` drops in behind it — the F2 shell swapped for XDMA. Budget ~$10 for an
  M.2-to-PCIe-slot adapter if needed and ~$15 for an FT232H-class JTAG probe for the first
  bitstream (later updates go over PCIe).
- **SQRL Acorn CLE-215+** (XC7A200T, M.2) — the mining-leftover version of the same idea,
  historically $50–120 used on eBay; availability is spotty and was not re-checked.

Full-size PCIe cards with the course's exact KU5P exist (Alinx AXKU5-series) but run ~$800–1,000 —
free-license-compatible, not cheap.

## The used-datacenter-card trap

eBay is full of retired server cards with spectacular silicon per dollar: the Mellanox
**Innova-2 Flex** with a Kintex US+ KU15P (520k LUTs, 1,968 DSPs) at
[~$170](https://www.ebay.com/itm/205590525741), with a real [community dev-board
ecosystem](https://github.com/mwrnd/innova2_flex_xcku15p_notes); mining-era VU9P cards
(VCU1525/BCU1525) around $500–800; Alveo U280/U55C-class HBM cards for a few thousand (not
price-checked; the U55C gets its own section below — it is F2's silicon in a buyable card).
**The non-Alveo parts here are behind the license wall** — you could flash an Innova-2 or a
VCU1525 with Lab Edition, but you can't build for them without an Enterprise license or a
30-day eval. Skip those unless your employer pays for Vivado. **Alveo cards are the
exception**: the Vitis/XRT platform flow needs no license at all, and for the raw RTL flow AMD
issues a free annual ["Vivado for Alveo"
license](https://www.amd.com/en/products/accelerators/alveo/vivado-for-alveo.html) (a web form;
use an institutional email; checked 2026-12-12). That makes used Alveos the one legitimate way
to own big silicon on a budget — see the next two sections.

## What the F2 chip itself costs

The VU47P on an F2 instance (`xcvu47p-fsvh2892-2-e`) is ~2.9M logic cells, 9,024 DSP48E2 slices
and 16 GB of HBM2 on a three-SLR interposer. [DigiKey lists it as
obsolete](https://www.digikey.com/en/products/detail/amd/XCVU47P-2FSVH2892E/11588931) with no
price (hyperscalers buy direct); brokers quoted **$48k–$129k per chip** on 2026-11-22
([Cytech: $128,700 at qty 1](https://www.cytechsystems.com/product/xcvu47p-2fsvh2892e),
[Lantron: $107,250](https://www.lantronchips.com/product/amd-xcvu47p-2fsvh2892e)) — broker asks
for an EOL part, not list prices.

At the f2.6xlarge rate of $1.98/h ([PLAYBOOK-aws-setup](PLAYBOOK-aws-setup.md#what-this-course-costs)), even the lowest
broker quote equals 48,163 / 1.98 ≈ **24,000 hours ≈ 2.8 years of 24/7 rental** — before the
board, host, power, and the VU47P Vivado license the AMI includes. That is the whole rent-vs-buy
argument for big FPGAs in one number.

## The course's default target: Alveo U55C (F2's ownable twin)

This course's default target is the **Alveo U55C** (`xcu55c-fsvh2892-2L-e`), whose XCU55C is the
same die class as AWS F2's VU47P — identical headline resources, same fsvh2892 package (AMD's
[U55C product brief](https://www.amd.com/content/dam/amd/en/documents/products/accelerators/alveo/u55c/alveo-u55c-product-brief.pdf)
and [product page](https://www.xilinx.com/products/boards-and-kits/alveo/u55c.html) vs the
[F2 page](https://aws.amazon.com/ec2/instance-types/f2/), checked 2026-12-12):

| | VU47P (F2 card) | XCU55C (Alveo U55C) |
|---|---|---|
| LUT / FF / DSP | 1,304K / 2,607K / 9,024 | same |
| HBM | 16 GB, 460 GB/s, 32 channels | same |
| Card DRAM | + 64 GB DDR4 per FPGA | **none — HBM only** |
| Network | none to the FPGA; all via host PCIe | 2× QSFP28 (2 × 100 GbE) direct to fabric |
| Flow | AWS shell, HDK RTL (Lab 9) | Vitis/XRT platform: Lab 8's kernel is its native deployment shape (xclbin) |
| Power | AWS's problem | 115 W, **passive** — needs server airflow, cooks in a desktop |

So: same compute and bandwidth, minus the DDR capacity tier (any model over ~16 GB of weights
simply doesn't fit), plus direct 100G networking (it was sold for scale-out HPC clusters).
Launched 2021 at $4,295 — break-even against F2 at ~2,200 FPGA-hours — superseded by the V80;
used-market prices were not checked here. Licensing: the Vitis/XRT flow needs no license, and
the raw RTL flow is covered by the free
[Vivado-for-Alveo license](https://www.amd.com/en/products/accelerators/alveo/vivado-for-alveo.html)
(checked 2026-12-12) — the XCU55C die would otherwise be deep behind the Enterprise wall.

## Prefill cards and decode cards: Alveo U250 vs U50

The two cheapest used Alveos are opposite machines, and the split maps exactly onto the
prefill/decode disaggregation story from GPU serving
([03](03-llm-on-fpga-math.md)): decode re-reads every weight per token (arithmetic intensity
~4 ops per int4-pair byte — bandwidth-bound), while a T-token prefill tile reuses each weight
T times (~4·T ops/byte — compute-bound for any real chunk size).

| | **U50** ("decode card") | **U250** ("prefill card") |
|---|---|---|
| FPGA | XCU50, 2 SLRs | XCU250 = **VU13P-class silicon**, 4 SLRs |
| LUT / DSP | 872K / 5,952 | 1,728K / 12,288 — 2.1× the DSPs |
| Memory | **8 GB HBM2, ~460 GB/s** | **64 GB DDR4, ~77 GB/s** (4 ch.) |
| Form / power | HHHL single-slot, **75 W slot-only** | FH¾L dual-slot, 225 W + aux |
| Used asks (eBay, 2026-12-13) | [from ~$650](https://www.ebay.com/sch/i.html?_nkw=xilinx+alveo+u50&_sop=12) | [~$1,700–2,250](https://www.ebay.com/sch/i.html?_nkw=alveo+u250&_sop=12) |

Back-of-envelope with a 7B model at W4 (~3.5 GB of weights): decode ceiling = bandwidth /
weight bytes → **U50 ~130 tok/s vs U250 ~22 tok/s**. Prefill at ~300 MHz with one int8 MAC
per DSP (~7 TOPS on U250, half that on U50) goes compute-bound once a tile reuses weights
across ≳ 32 tokens — every real prefill chunk does — so there the DSP column rules:
**U250 ~2× the U50**, plus 64 GB means models that can't fit in 8 GB of HBM at all. A
two-card box (U250 prefill + U50 decode) is disaggregated serving in miniature; for a
budget used card below the default U55C (16 GB HBM2, 3 SLRs), the U50 (8 GB HBM2, 2 SLRs)
is the lower-cost decode alternative.

**Versus a raw XCVU13P card** (e.g., the mining-era SQRL CVP-13): the XCU250 essentially *is*
a VU13P — same die class, 4 SLRs, 1,728K LUTs, 12,288 DSPs, no HBM — and the mining cards
often go cheaper used. Three differences decide it anyway:

1. **License.** The generic `xcvu13p` is Enterprise-tier only: no legal synthesis without a
   paid seat. The same silicon as `xcu250` on an Alveo board is covered by the free
   Vivado-for-Alveo license (RTL flow) and the license-free Vitis/XRT flow. Buying VU13P
   fabric with a usable toolchain *means* buying it wearing an Alveo part number.
2. **Ecosystem.** The U250 gets AMD's shells/platforms, XRT drivers, card firmware, and
   documented power/thermals; a CVP-13 gets community reverse-engineering.
3. **Part identity.** The `-U` parts are fused and marked for Alveo boards, and Vivado treats
   `xcu250` as a distinct part — constraints and DCPs don't interchange with `xcvu13p` targets
   even though the floorplan is the same shape.

(The XCU250 runs its DDR4 through soft memory controllers in fabric, and its 4 SLRs make
timing closure — Lab 6's topic — a real sport; budget learning time for SLR crossings.)

## The current top end: what you'd buy if money weren't the issue

The VU47P is the part this course targets because AWS rents it, not because it is AMD's best silicon
for LLM work. That title belongs to the **Versal HBM** family, and there is exactly one off-the-shelf
card carrying it. Prices and status below were checked 2026-12-04.

| Card / device | Fabric | Memory | Price / status |
|---|---|---|---|
| **Alveo V80** (`A-V80-P64G-PQ-G`), XCV80 Versal HBM | ~2.6M LUTs, 10,848 DSP58, no AI Engines | **32 GB HBM2e, ~820 GB/s**, 190 W | **$9,495** MSRP, 10-week lead ([AMD](https://www.amd.com/en/products/accelerators/alveo/v80/a-v80-p64g-pq-g.html)); ~$10.5k at [CDW](https://www.cdw.com/product/amd-alveo-v80-application-accelerator/7952957) |
| **Versal AI Edge Gen 2** (2VE/2VM; VEK385 kit) | AIE-ML v2: 2× throughput/tile, native **MX6/MX9 block-float** | LPDDR5 | shipping; the only AMD fabric with hardware block-FP datatypes |
| **Versal Premium Gen 2** (2VP3102–2VP3602) | large fabric, PCIe Gen6 + CXL 3.1 hard IP — **no AI Engines** in the launch devices | LPDDR5X hard IP; MoP parts put 32 GB on package | production H2 2026; MoP production H2 2027 |
| VP1902 | 18.5M logic cells, four fabric chiplets | no HBM, no AIE | ASIC emulation and prototyping. Not an inference part. |
| Alveo V70, VCK5000 | VE2802 / Versal AI Core, AIE-ML | 24 GB LPDDR5 / 16 GB DDR4 | **discontinued**; AMD points new designs at the V80 |

Two things follow for this course.

**Bandwidth sets the ceiling, and the ceiling is low.** Decode is memory-bound: every token re-reads
the whole weight matrix, so tokens/s tracks the memory column, not the DSP column. The V80's
820 GB/s is the top of AMD's adaptive-SoC line and still **4.1× below an H100's 3.35 TB/s** and
**6.5× below an MI300X's 5.3 TB/s**. It is also only ~1.8× the VU47P's two HBM2 stacks
(~460 GB/s). No FPGA in this table wins tokens/s at large batch. What they can win is batch-1
latency, energy per token, and numerics no tensor core implements — which is precisely what
[Lab 3](../labs/lab03_gemv/) builds.

**There is now a published datapoint for that argument.** [LUT-LLM](https://arxiv.org/html/2511.06174v1)
(arXiv 2511.06174, Nov 2025) runs a Qwen3-1.7B variant on an Alveo V80, spending 32 HBM channels on
lookup-table and weight-index reads plus 4 in / 4 out for activations and KV cache, and reports
**1.66× lower end-to-end latency than an MI210** and **1.72× better energy efficiency than an
A100**, projecting 2.16× A100 efficiency at 32B. Different part from ours and a preprint, but it is
the closest thing to a state-of-the-art FPGA LLM result, and the shape of its datapath — quantized
weights, HBM-channel-parallel reads, a custom numeric format — is the shape of the engine in these
labs.

And the license wall applies to all of it: Versal HBM and Versal Premium are nowhere near the free
Standard/BASIC tier, so a V80 is $9,495 **plus** an Enterprise seat plus the AVED shell flow.
At the f2.6xlarge rate that card alone is 9,495 / 1.98 ≈ 4,800 hours ≈ 200 days of continuous
VU47P rental. (Whether the smallest Versal AI Edge Gen 2 devices fall inside the free device list
was not verified.)

One more thing to check if you are outside the US: HBM-bearing accelerator cards sit near the
US advanced-computing export-control thresholds, and AMD publishes per-product ECCN/HTS
classifications rather than letting you infer them — ask
[AMD trade compliance](https://www.amd.com/en/legal/compliance/trade-compliance.html)
(`import_export_class@amd.com`) for the specific part before ordering. Not verified here.

## Bottom line

| Budget | Buy | You get |
|---|---|---|
| ~$130 | PYNQ-Z2 (university price) | cheapest real host+accelerator, Python driver |
| ~$150 | NiteFury II | the genuine PCIe/XDMA flow on your own machine |
| ~$275 | Kria KV260 | UltraScale+ fabric matching the labs + Linux host |
| ~$650+ used | Alveo U50 | 8 GB / 460 GB/s HBM2 — budget decode alternative; free Alveo licensing |
| ~$1,700+ used | Alveo U250 | 2× DSPs + 64 GB DDR4 — the prefill card; VU13P silicon with a legal free toolchain |
| $4,295 launch (used varies) | **Alveo U55C** *(course default)* | 16 GB / 460 GB/s HBM2, 9,024 DSPs — F2's exact VU47P silicon; free Alveo licensing (needs server airflow) |
| ~$9,500 + license | Alveo V80 | the actual state of the art: 32 GB HBM2e at 820 GB/s |
| any | used non-Alveo datacenter cards | a license wall and regret |

For this course's engine, the KV260 is the strongest fit; for learning the PCIe plumbing Lab 9
abstracts away, the NiteFury II. Renting the VU47P at $1.98/h remains the only sane access to
F2-class silicon.
