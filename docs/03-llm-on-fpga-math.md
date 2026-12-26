# 03 · From the labs to a real LLM accelerator: the math

The labs build a 16-lane engine. This page scales the same reasoning to real devices and models.

## 1. Decode is a bandwidth problem

At batch 1, one decode step reads every weight once (plus the KV cache) and does about one
multiply-add per weight byte-ish. Compute is cheap; reading is not. So:

```
tokens/s  ≤  effective memory bandwidth  /  bytes read per token
```

Bytes per token for Llama-3-8B with int4 weights and FP16 KV cache at 4K context:
weights ≈ 4.0 GB, KV = 2 (K,V) × 32 layers × 8 KV heads × 128 dims × 2 B = 128 KiB per token
of context → 512 MiB at 4K. Total ≈ **4.5 GB per decode step**.

## 2. Our engine's bandwidth is P/2 bytes per cycle

Lab 3's engine consumes one beat of P int4 weights per cycle = P/2 bytes/cycle.

```
engine bandwidth = P/2 × f_clk           P=16, 300 MHz  →  8 B × 300 M = 2.4 GB/s
lanes needed     = 2 × BW / f_clk
```

| Device | HBM (peak) | P needed at 300 MHz | DSPs on device | Llama-3-8B ceiling (4.5 GB/token) |
|---|---|---|---|---|
| Lab 3 engine, P=16 | — | 16 | — | (0.5 tok/s, if it had the memory) |
| AWS F2 (Virtex UltraScale+ VU47P) | 16 GiB, up to 460 GiB/s (≈494 GB/s) | ≈ 3,300 | 9,024 | ≈ 110 tok/s |
| AMD Alveo V80 (Versal XCV80) | 32 GB, 820 GB/s | ≈ 5,500 | 10,848 | ≈ 180 tok/s |
| NVIDIA H100 SXM (for scale) | 80 GB, 3.35 TB/s | — | — | ≈ 740 tok/s |

Two things to take from the table:

- **The DSP budget is not the constraint.** One DSP per lane would fit on both FPGAs, and Vivado
  doesn't even use them for this: it builds each int4×int8 lane from LUTs. Lab 6 measured about
  41 LUTs and 24 flip-flops per lane on a KU5P (Vivado 2025.2), adder tree and pipeline registers
  included.
- **Peak ≠ achieved.** AMD's own V80 board documentation quotes HBM bandwidth "approaching
  460 GB/s" for its reference design, vs the 820 GB/s datasheet peak. Getting high utilization
  means keeping every HBM pseudo-channel busy with long bursts: weight layout across channels
  is a compiler job (`compile_model.py`'s big brother). Measure achieved bandwidth on the board
  before designing compute.

## 3. Small models can skip DRAM entirely

A V80 has 132 Mb of block RAM + 541 Mb of UltraRAM ≈ **84 MB of on-chip SRAM**, spread over
thousands of independent ports. Lab 5's model (54 KiB of int4 weights) would fit ~1,500 times.
At int4, anything up to roughly 150M parameters can run with weights entirely on chip, where
aggregate bandwidth is limited only by how many BRAM ports you read per cycle. That's a regime
GPUs can't match, and the reason some speech/vision/small-LM FPGA designs are so fast.

## 4. When compute matters: batching and prefill

Lab 5 exercise 6: with batch B, each weight beat is multiplied against B activation vectors.
Same bytes, B times the MACs. Tokens/s scale with B until the MAC array saturates:

```
MACs/cycle needed = P × B          bytes/cycle = P / 2 (unchanged)
```

Prefill is the extreme case: a 4K-token prompt is "batch 4096" over the same weights, i.e.
compute-bound. Prefill of an 8B model is 2 × 8.03e9 × 4096 ≈ 66 TOP. If an FPGA design sustains
~20 int8 TOPS, that's ~3.3 s before the first token, vs about 0.1 s on an H100. That is why the
practical split is often "GPU prefill, FPGA decode" or short prompts only.

## 5. What a production engine adds to Lab 5

| Lab 5 simplification | Production version |
|---|---|
| `wmem` array, 0-latency read | HBM behind AXI4 + NoC: latency, bursts, many channels, outstanding requests (Lab 5 ex. 2) |
| cocotb writes act buffer, reads results | everything on chip; only token ids cross PCIe (Lab 5 ex. 3–5) |
| norms / RoPE / attention / softmax in numpy | on-chip vector + special-function units (Lab 4 pattern) and an attention unit over the KV cache in HBM |
| one command per GEMV | an instruction stream (a small ISA) executed by an on-chip sequencer; the compiler emits programs |
| 16 lanes at ~100 MHz on ECP5 | thousands of lanes at 250–400 MHz, floorplanned across die regions, weeks of timing closure |
| scale field on every beat | dense block formats (≈4.5 bits/weight), possibly mixed precision or sparsity |
| one card | tensor parallelism across cards over the QSFP ports |

Each row is a project. The labs give you the vocabulary to read the papers (FlightLLM, FlexLLM)
and to judge vendor claims: always ask which bandwidth number, which batch size, which baseline.
