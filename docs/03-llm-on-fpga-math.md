# 03 · From the labs to a real LLM accelerator: the math

Scaling the course's 16-lane W4A8 engine to real LLMs and datacenter FPGAs.

## 1. Decode is memory-bandwidth bound

LLM inference has two phases: **prefill** (processing the full prompt in parallel) and **decode**
(generating tokens sequentially at batch size `B = 1`).

At `B = 1`, each decode token multiplies every weight matrix by one activation vector (**GEMV**)
and reads the **KV cache** — roughly one multiply-accumulate (**MAC**) per weight read. Compute is
cheap; memory bandwidth sets the ceiling:

```
tokens/s  ≤  effective memory bandwidth  /  bytes read per token
```

**Llama-3-8B** with **int4 weights** (0.5 B/param) and **FP16 KV cache** (2 B/elem) at 4K context:
- Weights: `~8B × 0.5 B` ≈ **4.0 GB**
- KV cache: `2 (K,V) × 32 layers × 8 KV heads × 128 dims × 2 B` = **128 KiB/token** → **512 MiB** at 4K
- Total per decode step: **≈ 4.5 GB**

## 2. Sizing lanes (`P`) to saturate HBM

A **lane** is one parallel multiply datapath (`int4 weight × int8 activation` feeding the
dot-product adder tree, analogous to SIMD width). A **`P`-lane** engine processes `P` weights
every clock cycle — consuming one beat of `P / 2` bytes of int4 weights per cycle:

```
engine bandwidth = (P / 2) × f_clk       (P = 16 @ 300 MHz → 8 B × 300 M = 2.4 GB/s)
lanes needed (P) = 2 × BW / f_clk
```

| Device | External HBM (peak) | `P` at 300 MHz | DSP slices | Llama-3-8B ceiling (4.5 GB/tok) |
|---|---|---|---|---|
| **Lab 3 engine** (`P = 16`) | — | 16 | — | *(0.5 tok/s at 2.4 GB/s)* |
| **Alveo U55C / AWS F2** (`XCU55C` / `VU47P`, default) | 16 GiB, 460 GiB/s (≈ 494 GB/s) | ≈ 3,300 | 9,024 | ≈ **110 tok/s** |
| **AMD Alveo V80** (Versal XCV80) | 32 GB, 820 GB/s | ≈ 5,500 | 10,848 | ≈ **180 tok/s** |
| **NVIDIA H100 SXM** (reference) | 80 GB, 3.35 TB/s | — | — | ≈ **740 tok/s** |

Key takeaways:
- **DSPs and LUTs are not the bottleneck.** Both FPGAs have far more compute than batch-1 decode
  needs, whether you map lanes to DSPs or LUTs:
  - **In DSPs:** V80's `DSP58` has native **3× INT8 dot-product** mode (5,500 lanes ≈ 1,834 DSP58s,
    17% of the chip); U55C's `DSP48E2` supports manual **2× packing** per slice
    ([FINDING-u55c-dsp-tutorial.md](FINDING-u55c-dsp-tutorial.md)).
  - **In LUTs:** for narrow `int4 × int8` math, Labs 3 and 6 map lane multiplies to LUTs
    (`(* use_dsp = "no" *)` so Vivado builds a fast parallel adder tree rather than a serial DSP
    chain), measuring **~41 LUTs and 24 FFs per lane** (Vivado 2025.2 on UltraScale+ KU5P, adder
    tree + pipeline registers included) — ~10% of U55C's 1.30 M LUTs for 3,300 lanes, and <10% of
    V80's 2.6 M LUTs for 5,500 lanes.
- **Peak ≠ achieved bandwidth.** AMD's V80 reference design quotes achieved HBM bandwidth
  "approaching **460 GB/s**" vs. 820 GB/s datasheet peak. Saturating HBM requires keeping all
  **pseudo-channels** busy with long sequential bursts — a weight-layout compiler problem (the
  grown-up version of Lab 5's `compile_model.py`). Benchmark achieved board bandwidth before sizing
  compute.

## 3. Small models skip DRAM entirely

An Alveo U55C has **70.9 Mb BRAM + 270 Mb URAM ≈ 42.6 MB of on-chip SRAM** (~800× Lab 5's 54 KiB
model, enough for ~75M int4 parameters), and an Alveo V80 doubles that to **~84 MB** (~150M int4
parameters), spread across thousands of independent ports
([02-fpga-memory.md](02-fpga-memory.md#5-capacity-vs-banked-bandwidth)). Models that fit on chip
run without DRAM at aggregate BRAM/URAM port bandwidth — a batch-1 latency regime GPUs cannot match.

## 4. Batching and prefill: when compute dominates

At batch size `B`, each fetched weight beat multiplies `B` activation vectors — same bytes read,
`B×` the MACs:

```
MACs/cycle = P × B          bytes/cycle = P / 2  (unchanged)
```

Throughput scales with `B` until the MAC array saturates (memory-bound → compute-bound).

**Prefill** is the extreme case: a 4K-token prompt is `B = 4096` over the same weights, purely
compute-bound. Prefilling an 8B model takes `2 × 8.03×10⁹ × 4096` ≈ **66 TOP** (*tera-ops*). At
~20 int8 **TOPS** (*tera-ops/s*) sustained on an FPGA, time-to-first-token is **~3.3 s** vs.
**~0.1 s** on an H100 — why production setups often restrict prompt length or split **GPU prefill +
FPGA decode**.

### Adder trees vs. 2D systolic arrays

The workload determines the microarchitecture:

| Architecture | Where in this course | Compute per cycle | Edge I/O per cycle | Critical path as size grows | Best regime |
|---|---|---:|---:|---|---|
| **1D streaming GEMV + adder tree** | Labs 2–3, 6 | $P$ MACs | $P$ weights (streamed) | Grows: $\log_2 P$ tree + wide routing fan-out | Batch-1 decode (`B = 1`, bandwidth-bound) |
| **2D weight-stationary systolic array** | [Lab 10](../labs/lab10_systolic_gemm/README.md) | $N^2$ MACs | $N$ acts + $N$ outputs | Constant: 1 local MAC + 1 registered neighbor hop | Prefill & batched decode (`B ≫ 1`, compute-bound) |

In a 2D weight-stationary array, an $N \times N$ grid of processing elements holds stationary
weights while activations march left-to-right and partial sums cascade top-to-bottom along
dedicated vertical DSP wires (`PCIN → PCOUT`, see [FINDING-u55c-dsp-tutorial.md](FINDING-u55c-dsp-tutorial.md)).
Removing global broadcast buses and wide reduction trees solves both problems at once: $O(N^2)$
compute from $O(N)$ edge bandwidth, and constant critical-path delay as the array scales.

## 5. Lab 5 vs. a production FPGA accelerator

Lab 5's tiny-LLM **SoC** (*System-on-Chip*) runs all 603 GEMVs of a 67-token generation. A
production FPGA LLM accelerator (e.g., FlightLLM, FlexLLM) keeps the same core datapath and
replaces each simplification:

| Lab 5 simplification | Production FPGA accelerator |
|---|---|
| On-chip `wmem` array, 0-cycle read | External **HBM** over **AXI4 + NoC**: high latency, bursts, multi-channel, outstanding requests (Lab 8 & `extras/f2_hls_hbm_llm`) |
| `cocotb` writes activations and reads every GEMV result | Activations stay on chip; only token IDs cross **PCIe** |
| Norms, RoPE, attention, softmax in NumPy | On-chip vector/special-function units (Lab 4 pattern) + HBM KV-cache attention unit |
| One host command per GEMV | Custom **ISA** (*instruction set architecture*) on an on-chip sequencer; compiler emits layer programs |
| 16 lanes (~100 MHz ECP5 / ~250 MHz UltraScale+) | Thousands of lanes at 250–400 MHz, **floorplanned** across die regions, weeks of timing closure |
| Scale field attached to every beat | Dense block formats (≈ 4.5 bits/weight), optional mixed precision or sparsity |
| Single card | Multi-card **tensor parallelism** over **QSFP** links |

Next: [04-next-steps.md](04-next-steps.md).
