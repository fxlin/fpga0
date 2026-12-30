# 99 · Next steps

Architectural extensions, production FPGA skills, hardware options, and references after the labs.

## 1. Architectural extensions to build next

1. **Pipeline the adder tree until the DSP is the limit (Lab 3 / Lab 6).** Register halfway through
   `gemv_w4a8`'s adder tree and sweep `PERIOD` in Vivado to build intuition for timing closure.
2. **Multi-channel HBM sharding (Labs 7–8 → 32 PCs).** Scale Lab 7's single-port HBM2 kernel
   (`1.69 ms/tok` on U50, `2.16 ms/tok` on F2) to 512-bit AXI4 masters sharded across all 32 PCs
   ([05-hbm.md](05-hbm.md)).
3. **Always-on-chip decode (Lab 5 / Lab 8).** Keep activations, requantization, SiLU (Lab 4), and
   attention on chip, driven by a small on-chip command list so only one token ID crosses PCIe per
   decode step.
4. **Scale the systolic MXU (Labs 10–10b → Lab 13).** Starting from Lab 10b's double-buffered
   `W4A8`/`W8A8` MXU ([`labs/lab10b_mxu`](../labs/lab10b_mxu/README.md), design guide in
   [08-systolic-arrays.md](08-systolic-arrays.md)), scale to `N = 64` across SLR0+SLR1 or add
   `DSP48E2` 2× INT8 packing ([FINDING-u55c-dsp-tutorial.md](FINDING-u55c-dsp-tutorial.md)) and
   `MREG = 1` pipelining for `2.5–3+ TOPS`.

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
