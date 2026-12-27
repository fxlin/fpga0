# 04 · Next steps

Follow-up exercises, production FPGA skills, hardware options, and references after Lab 9.

## 1. Highest-value exercises in this repo

1. **Lab 6, ex. 1 — Pipeline the adder tree until the DSP is the limit.** Fastest way to build
   intuition for Vivado timing reports.
2. **Lab 9, ex. 1 — Measure PCIe register latency on F2, then predict tokens/s before measuring.**
   Quantifies the cost of host-to-FPGA round trips.
3. **Lab 9, ex. 4 — Move weights to HBM via an AXI4 master.** The actual LLM-on-FPGA memory
   architecture.
4. **Lab 5, ex. 3–5 & Lab 8, ex. 2 — Keep activations and the full decode step on chip.** Only
   token IDs cross PCIe.
5. **Lab 5, ex. 6 — Batch size 2.** Shows how batching doubles MACs per fetched weight byte.

## 2. Production skills to learn next (in order)

1. **AXI4 in depth.** Full memory-mapped **AXI4** (used by HBM/DDR controllers, **DMA** engines,
   and HLS `m_axi` ports) adds **bursts** (many beats per address), transaction **IDs** (out-of-order
   completion), **outstanding transactions** (pipelined requests to hide ~100-cycle HBM latency),
   and independent backpressure across five channels. Read AMD **UG1037** and the **AWS F2 shell
   interface spec**.
2. **System assembly (Vivado IP Integrator & AWS HLx).** Wire pre-built IP blocks (HBM controllers,
   AXI interconnects, DMA engines, HLS kernels) via block design / Tcl instead of hand-connecting
   top-level RTL.
3. **On-silicon debug (ILA & Virtual JTAG).** An **ILA** (*Integrated Logic Analyzer*) embeds into
   your bitstream and captures live internal waveforms into spare BRAM; **Virtual JTAG** pulls
   those traces from AWS F2 when silicon disagrees with simulation.
4. **Formal verification.** Tools like **SymbiYosys** (or commercial formal suites) use SAT/SMT
   solvers to *prove* invariants over all possible input sequences (e.g., a FIFO can never overflow
   or deadlock), rather than relying solely on random simulation.
5. **Timing closure at scale.** Large FPGAs like **Alveo U55C / AWS F2 (VU47P)** span multiple
   silicon dies (**SLRs**, *Super Logic Regions*) on an interposer, with slow inter-SLR crossings.
   Key techniques: **floorplanning (`pblocks`)** to constrain placement, extra pipeline registers across
   SLR boundaries, and **clock-domain crossings (CDC)** between the platform **shell**'s clocks
   (PCIe/HBM) and your accelerator clock.

## 3. Your own hardware

For physical boards you can own — and which affordable ones work with AMD's free Vivado tier —
see [PLAYBOOK-buying-hardware.md](PLAYBOOK-buying-hardware.md).

## 4. Reading list

- **FlightLLM** (FPGA '24) — compiler + instruction-based **overlay** (programmable soft engine on
  FPGA fabric) for LLM inference: [arXiv:2401.03868](https://arxiv.org/abs/2401.03868)
- **FlexLLM** (2026) — composable Vitis HLS library for LLM accelerators (U280, V80):
  [arXiv:2601.15710](https://arxiv.org/abs/2601.15710)
- **Allo** (PLDI '24) — Python-embedded accelerator DSL emitting Vitis HLS C++:
  [arXiv:2404.04815](https://arxiv.org/abs/2404.04815)
- **AWS F2 docs & examples** (`cl_mem_perf`, `cl_dram_hbm_dma`, `cl_sde`):
  [awsdocs-fpga-f2](https://awsdocs-fpga-f2.readthedocs-hosted.com/latest/)
- **AMD guides:** **UG1399** (Vitis HLS) and **UG949** (UltraFast Design Methodology: timing closure)

**Evaluating FPGA-vs-GPU claims:** always check four things — (1) **peak vs. achieved** memory
bandwidth, (2) **batch size**, (3) **GPU baseline precision**, and (4) **measured vs.
simulated/projected** results (FlightLLM's Versal results were simulated; FlexLLM's V80 results
were projected).
