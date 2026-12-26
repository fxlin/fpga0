# 04 · Next steps

## After the course: the highest-value exercises

1. Lab 6 ex. 1: pipeline the adder tree until the DSP is the limit (timing intuition)
2. Lab 9 ex. 1: measure PCIe register latency on F2, then predict tokens/s before measuring them
3. Lab 9 ex. 4: weights in HBM with an AXI4 master (the actual LLM-on-FPGA bottleneck)
4. Lab 5 ex. 3–5 / Lab 8 ex. 2: keep activations and the whole decode step on chip
5. Lab 5 ex. 6: batch 2 (why batching changes everything)

## Things to learn next, in order

1. **AXI4 in depth**: bursts, IDs, outstanding transactions, back-pressure on every channel.
   Every HBM/DDR controller, DMA engine and HLS `m_axi` port speaks it. AMD's AXI reference
   guide (UG1037) and the F2 shell interface specification are the two documents to read.
2. **Vivado IP Integrator** and the AWS HLx flow, to assemble systems from IP blocks
   (HBM controller, AXI interconnect, your HLS kernels) instead of writing every wire.
3. **Debugging on hardware**: the Integrated Logic Analyzer (ILA) and AWS's Virtual JTAG, for when
   the hardware does something simulation didn't.
4. **Formal verification** (e.g. SymbiYosys, or the formal apps in commercial tools): prove a FIFO
   can never overflow instead of hoping random tests hit the corner.
5. **Timing closure at scale**: floorplanning (pblocks), super-logic-region (SLR) crossings on big
   devices like the VU47P, and clock-domain crossings between the shell's clocks and yours.

## Your own hardware

Everything above runs in simulation or on rented AWS silicon. If you want a board you own —
and to know which cheap ones the free Vivado license can actually build for — see
[PLAYBOOK-buying-hardware.md](PLAYBOOK-buying-hardware.md).

## Reading list

- FlightLLM (FPGA '24): complete LLM-on-FPGA flow with an instruction-based overlay and compiler: [arXiv:2401.03868](https://arxiv.org/abs/2401.03868)
- FlexLLM (2026): composable HLS library for LLM accelerators, U280 and V80: [arXiv:2601.15710](https://arxiv.org/abs/2601.15710)
- Allo (PLDI '24): Python-embedded accelerator design language that emits Vitis HLS C++: [arXiv:2404.04815](https://arxiv.org/abs/2404.04815)
- AWS F2 developer documentation and examples (`cl_mem_perf`, `cl_dram_hbm_dma`, `cl_sde`): [awsdocs-fpga-f2](https://awsdocs-fpga-f2.readthedocs-hosted.com/latest/)
- AMD UG1399 (Vitis HLS user guide) and UG949 (UltraFast design methodology: timing closure)

When you read FPGA-vs-GPU claims, check three things: which memory bandwidth number (peak or
achieved), which batch size, and what precision the GPU baseline ran at. Also check whether the
FPGA number was measured on a board or estimated (FlightLLM's Versal result was simulated;
FlexLLM's V80 results were projected).
