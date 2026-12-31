# u50_bitstream · the Lab 9 accelerator on a local Alveo U50

Builds a raw-Vivado (no Vitis shell, no XRT) bitstream for an Alveo U50: the XDMA PCIe bridge
in AXI-Lite-master mode in front of Lab 9's `llm_accel_axil`, so the same register map the F2
driver uses appears in the XDMA user BAR. This is the "Vivado for Alveo" flow — the local-card
mirror of Lab 9, with the XDMA driver's mmap'd BAR playing the role of `libfpga_mgmt`.

**Status: never built or run** — written 2026-12-12, before any available machine had U50
device support. The first build is a shakedown (the XDMA config names and the bd_automation
rule in `build_u50.tcl` are the likely breakage points). Expect to fix and update this README.

## Prerequisites (both are one-time)

1. **Vivado-for-Alveo license (free).** AMD issues a no-cost annual license for targeting
   Alveo cards from Vivado: submit a business email on the
   [Vivado for Alveo page](https://www.amd.com/en/products/accelerators/alveo/vivado-for-alveo.html)
   → Product Licensing. Without it, synthesis for `xcu50` won't start. (Checked 2026-12-12.)
2. **U50 device support in Vivado 2025.2.** Neither the FPGA Developer AMI (F2 Virtex parts
   only) nor minibox's KU5P-only install has `xcu50*` parts. On minibox the unpacked installer
   survives at `/mnt/data/Xilinx-installer/`: add the device with
   `xsetup -b Add` (see the batch config there), a few tens of GB.

## Build and load

```bash
vivado -mode batch -source build_u50.tcl          # -tclargs <jobs>, default 8
```

Program over the card's **maintenance (JTAG) port** with Vivado hardware manager — the U50
needs the Alveo Debug Kit cable. JTAG-loading replaces the whole device (there is no Shell/CL
split outside the Vitis flow); power-cycling restores the golden image from flash, and
`write_cfgmem` + QSPI programming makes it persistent. The card also then needs a **cold
reboot** (not warm) of the host for the PCIe link to re-enumerate with the new device IDs.

Host access: after `insmod xdma.ko` (AMD's XDMA driver), the register map from
`llm_accel_axil.sv` sits at offset 0 of `/dev/xdma0_user`; `mmap` it and port
`labs/lab08_aws_f2/host/f2_bar.py` to an xdma backend (poke = 32-bit store, peek = 32-bit
load — exercise for when the card is on hand).

Sources: [AMD, Vivado for Alveo](https://www.amd.com/en/products/accelerators/alveo/vivado-for-alveo.html);
[Alveo U50 User Guide UG1371](https://www.xilinx.com/products/boards-and-kits/alveo/u50.html)
(JTAG/QSPI configuration modes).
