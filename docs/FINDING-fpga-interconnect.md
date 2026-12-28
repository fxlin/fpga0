# Finding · Multi-FPGA Interconnect for LLM Serving (QSFP, Protocols, and Tensor Parallelism)

*Design-space analysis · 2026-12-26 · Analytical estimates based on AMD datasheets (DS978, DS1013)
and published system numbers; not yet measured on live multi-card hardware.*

Single-card HBM capacity (16 GB on Alveo U55C / AWS F2, 32 GB on Alveo V80) and decode bandwidth
(460–820 GB/s peak) cap single-FPGA LLM serving at ~16–32B int4 models. Scaling beyond one card
depends on direct FPGA-to-FPGA networking through front-panel **QSFP** ports.

**Headline finding:** Direct in-fabric QSFP links deliver **~0.2–0.8 µs** one-way hop latency
(lower than a GPU NCCL AllReduce launch of ~3–8 µs) at **25–100 GB/s** full-duplex per card.
For batch-1 **tensor parallelism (TP)**, communication overhead is **<3%** on a 4× V80 direct mesh
and **~3–9%** on a 4× U55C ring. Large-batch decode, prefill, and host-bounced software stacks
invert this picture and become bandwidth- or software-latency-bound.

---

## 1. Hardware stack: what QSFP actually is

**QSFP** (*Quad Small Form-factor Pluggable*) is **not** a protocol or a full network card — it is
a standardized mechanical cage and 38-pin edge connector carrying **4 bidirectional raw high-speed
serial lanes** (plus 3.3 V power and a slow I²C bus for telemetry/EEPROM).

```
         Inside the FPGA die                              On the PCB / front panel
┌────────────────────────────┬───────────────────────┐   ┌───────────────────────────────┐
│  MAC + PCS / FEC           │  SerDes (GTY / GTM)   │   │  QSFP cage + pluggable module │
│  (framing, CRC, 64b/66b,   │  (4× TX + 4× RX       │═══╪═► DAC: passive copper wires   │══► Cable / Fiber
│   RS-FEC — or bypassed)    │   analog serializers) │   │   Optics: laser/photodiode    │
└────────────────────────────┴───────────────────────┘   └───────────────────────────────┘
   L2 (MAC) + digital PHY        analog PHY (PMA)            connector + PMD (media)
```

Each layer has a fixed boundary:

- **User RTL / HLS (`AXI-Stream`):** Never toggles gigahertz pins directly. User logic exchanges
  wide, slow **AXI-Stream** beats (`valid`/`ready`, typically 512–1024 bits wide at ~300–400 MHz)
  with the hardened MAC or transceiver wrapper.
- **Hardened MAC + digital PHY (`PCS` / `FEC`):** Fixed silicon blocks — **CMAC** (100G on U55C)
  or **DCMAC** (600G channelized on V80) — handle Ethernet framing, CRC, line coding (`64b/66b` or
  `256b/257b`), and Reed-Solomon Forward Error Correction (**RS-FEC**) with ~0 LUT overhead.
- **Hardened SerDes (`PMA`):** *Serializer/Deserializer* blocks (**GTY** on U55C, **GTM** on V80)
  on the FPGA die serialize parallel words into 25–56 Gb/s differential analog bitstreams and run
  clock-data recovery (CDR) and equalization.
- **QSFP cage + pluggable module (`PMD`):** PCB copper traces run straight from the FPGA SerDes
  pins to the QSFP cage. A **DAC** (*Direct Attach Copper*) cable is passive copper wires (direct
  SerDes-to-SerDes); an optical transceiver converts electrons ↔ photons (with a small PAM4 retimer
  at ≥ 50G/lane) and has zero protocol awareness.

Because QSFP carries four raw serial lanes, the same cage and cable can run Ethernet, InfiniBand,
AMD Aurora, or any custom bit-level streaming protocol chosen by the FPGA logic behind the SerDes.

---

## 2. Card-by-card interconnect specs

**NRZ** (*Non-Return-to-Zero*) encodes 1 bit/symbol; **PAM4** (*4-level Pulse Amplitude
Modulation*) encodes 2 bits/symbol to double lane rate.

| Card / Platform | Ports | Per-port lane spec | Aggregate BW (full-duplex) | Hardened transceivers & MAC | Natural multi-card topology |
|---|---|---|---|---|---|
| **Alveo U55C** (DS978, course default) | 2 × QSFP28 | 4 × 25/28G NRZ (100G) | **200 Gb/s = 25 GB/s** | GTY + 100G **CMAC** | Daisy-chain **ring** (no switch) |
| **Alveo V80** (DS1013) | 4 × QSFP56 | 4 × 50/56G PAM4 (200G) | **800 Gb/s = 100 GB/s** | GTM + 600G **DCMAC** / **MRMAC** | **4-card 1-hop full mesh** (3 peer ports = 75 GB/s + 1 free port) or 2D torus |
| **AWS EC2 F2** (`f2.6xlarge` / `f2.48xlarge`) | None user-accessible | — | Host **PCIe** only (Gen4 ×16 ≈ 32 GB/s) | PCIe Gen4 hard IP | Host-orchestrated PCIe (no direct FPGA-to-FPGA QSFP) |
| **NVIDIA H100 SXM** *(reference)* | NVLink 4 | 18 × 50 GB/s bi links | **450 GB/s** uni / 900 bi | NVSwitch / NVLink | All-to-all intra-node via NVSwitch |

---

## 3. Protocol stack options and hop latency

Protocol choice trades switch compatibility and reliability against latency and fabric area:

| Protocol | What runs in fabric | One-way hop latency (fabric → fabric) | Best fit |
|---|---|---|---|
| **Aurora / raw SerDes** | Bypass MAC; lightweight `64b/66b` framing straight on GTY/GTM | **~0.2–0.4 µs** *(short DAC, minimal/no FEC)* | Direct cable ring, torus, or 4-card mesh; absolute lowest latency |
| **Raw L2 Ethernet** | Hardened **DCMAC / CMAC** only + minimal L2 header mux | **~0.5–0.8 µs** *(direct)* / **~1.2–1.8 µs** *(1 ToR switch)* | Direct or L2-switched multi-FPGA **AllReduce** with ~0 LUT overhead |
| **UDP / IP** | Hardened MAC + lightweight soft IP/UDP core (e.g., ETH `easyNet` / OpenNIC) | **~1.2–2.0 µs** *(via ToR switch)* | Routable across standard datacenter Ethernet switches |
| **RoCEv2 / TCP** | Hardened MAC + soft RDMA / TOE stack (e.g., AMD **ACCL**, Corundum) | **~1.5–3.0 µs** *(via ToR switch)* | Lossless collectives across large multi-rack clusters (higher LUT/BRAM cost) |

**Direct 200G L2 Ethernet hop breakdown (Alveo V80, short DAC/fiber):**
- GTM SerDes TX + RX: ~100–150 ns
- DCMAC + PCS + KP4 RS-FEC (required for 56G PAM4): ~250–350 ns
- 1–2 m cable propagation (~5 ns/m): ~10 ns
- AXI-Stream framing & clock-domain crossing: ~50–100 ns
- **Total:** **~0.5–0.8 µs one-way** — zero CPU or OS involvement.

By contrast, an H100 NVLink wire hop is ~1 µs, but GPU kernel launch and **NCCL** (*NVIDIA
Collective Communications Library*) synchronization push small-message AllReduce latency to
**~3–8 µs**.

---

## 4. Tensor parallelism (TP) roofline math at batch 1

Megatron-style **tensor parallelism (TP)** shards every weight matrix across `N` cards and runs
**2 AllReduces per transformer layer** (after Attention `Wo` and MLP `Wdown`), moving one BF16
activation vector of `hidden_dim × 2 B`:

- **Llama-3-8B** (32 layers, `hidden_dim = 4,096`, int4 weights + 4K FP16 KV cache ≈ **4.5 GB/token**,
  see [03-llm-on-fpga-math.md](03-llm-on-fpga-math.md)): **8 KB** per AllReduce.
- **Llama-3-70B** (80 layers, `hidden_dim = 8,192`, 8 KV heads GQA: ~35 GB int4 weights +
  `2 × 80 × 8 × 128 × 2 B × 4,096` ≈ 1.34 GB 4K KV cache ≈ **36.3 GB/token**): **16 KB** per AllReduce.

### 4× Alveo V80 — direct 1-hop full mesh

Each V80 connects directly to the other 3 cards via 3 QSFP56 ports (**75 GB/s** aggregate peer
bandwidth, 1 hop per peer). Assuming **460 GB/s achieved HBM** per V80 (~56% of 820 GB/s peak, per
AMD's V80 reference design) and **0.8 µs** direct L2 hop latency:

| Model (int4, 4K ctx) | Per-card HBM / layer | HBM time / layer | 1-hop AllReduce time | 2× AllReduce / layer | Comm overhead |
|---|---|---|---|---|---|
| **Llama-3-8B** (32L) | `4.5 GB / 4 / 32` = **35.2 MB** | **76.5 µs** *(~408 tok/s ideal)* | `0.8 µs + 8 KB / 75 GB/s` = **0.91 µs** | **~1.8 µs** | **~2.4%** |
| **Llama-3-70B** (80L) | `36.3 GB / 4 / 80` = **113.4 MB** | **246.5 µs** *(~51 tok/s ideal)* | `0.8 µs + 16 KB / 75 GB/s` = **1.01 µs** | **~2.0 µs** | **~0.8%** |

Even against V80's theoretical 820 GB/s peak HBM (`42.9 µs/layer` on 8B), 1.8 µs of AllReduce is
only **~4.2%** overhead.

### 4× Alveo U55C — direct ring over 2× 100G QSFP28

With 2 ports per card, 4× U55C forms a switchless ring (`12.5 GB/s` per direction; 64 GB total
HBM2, enough to hold Llama-3-70B int4). A ring AllReduce moves `2 × (N−1)/N × msg = 1.5 × msg`
across `2(N−1) = 6` hops. Assuming **~300 GB/s achieved HBM** per U55C and **0.7 µs/hop**:

| Model (int4, 4K ctx) | Per-card HBM / layer | HBM time / layer | 6-hop Ring AllReduce | 2× AllReduce / layer | Comm overhead |
|---|---|---|---|---|---|
| **Llama-3-8B** (32L) | **35.2 MB** | **117.3 µs** | `6 × 0.7 µs + 12 KB / 12.5 GB/s` = **5.16 µs** | **~10.3 µs** | **~8.8%** |
| **Llama-3-70B** (80L) | **113.4 MB** | **378.0 µs** | `6 × 0.7 µs + 24 KB / 12.5 GB/s` = **6.12 µs** | **~12.2 µs** | **~3.2%** |

---

## 5. Where QSFP interconnect breaks down

1. **Large-batch decode and prompt prefill:** AllReduce payload scales linearly with batch/prompt
   length `B`. A 4,096-token prefill on Llama-3-70B produces a **64 MB** AllReduce (`64 MB / 75 GB/s
   = 0.85 ms` on 4× V80 mesh; `1.5 × 64 MB / 12.5 GB/s = 7.7 ms` on 4× U55C ring) — 4.5–36× behind
   H100 NVLink (450 GB/s). At high `B`, overlap communication with compute via chunked tiling or
   prefer **pipeline parallelism (PP)** (1 activation send per stage boundary instead of 2
   AllReduces per layer).
2. **High TP degree on small models (`N ≥ 16`):** Per-card HBM time shrinks as `1/N` (8B across
   16 V80s is only ~19 µs/layer) while multi-hop ring or ToR-switch latency grows, pushing
   communication overhead above 20–40%.
3. **Host PCIe / software stacks:** Routing collectives through host memory or kernel TCP adds
   15–50 µs per AllReduce and destroys batch-1 TP efficiency. Collectives must stay in fabric.

---

## 6. Reference systems (single-card vs. multi-card)

The two LLM papers cited in [99-next-steps.md](99-next-steps.md) — **FlightLLM** (FPGA '24) and
**FlexLLM** (2026) — are both **single-card** architectures (Alveo U280, with simulated/projected
Versal numbers). Real multi-FPGA systems and collective libraries:

| System | Hardware | Interconnect | Parallelism |
|---|---|---|---|
| **Microsoft Project Brainwave** (ISCA '18) | Azure Stratix-10 cluster | Direct **FPGA-to-FPGA Ethernet/QSFP** (custom lightweight LTL protocol, bypassing CPUs) | Model/TP pinning weights in distributed on-chip SRAM |
| **TerEffic** (2025) | Multi-card Alveo U280 | Direct **QSFP28 / GTY transceivers** | Pipeline / model parallelism for ternary LLMs |
| **DFX** (MICRO '22) | 4× Alveo U280 | Host **PCIe** (not QSFP) | Tensor parallelism for GPT-2 prefill + decode |
| **AMD ACCL** *(collective library)* | Alveo U55C / U280 | Direct **2× 100 GbE QSFP28** (UDP / RoCEv2 / TCP in fabric) | NCCL-style `AllReduce` / `AllGather` building blocks |

---

## 7. Course implications

- **AWS F2 (Lab 9)** has no direct FPGA-to-FPGA QSFP, so F2 is ideal for single-card HBM/PCIe
  development, not multi-card TP scaling.
- **Alveo U55C** (this course's default target, same VU47P die as F2) adds **2× 100G QSFP28** —
  enough for a 4-card switchless ring capable of serving 70B int4 models at ~3% TP communication
  overhead.
- **Alveo V80**'s **4× 200G QSFP56** enables a switchless 4-card full mesh with <3% TP overhead
  even on 8B models, making HBM utilization — not interconnect — the primary bottleneck for
  batch-1 decode ([03-llm-on-fpga-math.md](03-llm-on-fpga-math.md)).
