"""PCIe register access on an AWS F2 instance, through AWS's libfpga_mgmt (installed by the
aws-fpga SDK: `source sdk_setup.sh`). Gives the driver the same poke/peek interface as the
simulator. Needs root (sudo) to map the BAR.

The C equivalent, from AWS's examples (hdk/cl/examples/cl_dram_hbm_dma/software/runtime):
    fpga_mgmt_init();
    fpga_pci_attach(slot_id, FPGA_APP_PF /*0*/, APP_PF_BAR0 /*0*/, 0, &handle);
    fpga_pci_poke(handle, offset, value);   fpga_pci_peek(handle, offset, &value);
    fpga_pci_detach(handle);
BAR0 of the application physical function is the shell's OCL AXI-Lite interface, which the
custom logic connects to llm_accel_axil (see ../cl/cl_llm_hookup.svh).
"""
from __future__ import annotations

import ctypes
import ctypes.util


class F2Bar:
    def __init__(self, slot: int = 0, pf: int = 0, bar: int = 0, lib: str | None = None):
        path = lib or ctypes.util.find_library("fpga_mgmt") or "libfpga_mgmt.so"
        self.lib = ctypes.CDLL(path)
        self.lib.fpga_pci_attach.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint32,
                                             ctypes.POINTER(ctypes.c_int)]
        self.lib.fpga_pci_poke.argtypes = [ctypes.c_int, ctypes.c_uint64, ctypes.c_uint32]
        self.lib.fpga_pci_peek.argtypes = [ctypes.c_int, ctypes.c_uint64, ctypes.POINTER(ctypes.c_uint32)]
        self.lib.fpga_pci_detach.argtypes = [ctypes.c_int]
        self._check(self.lib.fpga_mgmt_init(), "fpga_mgmt_init")
        self.handle = ctypes.c_int(-1)
        self._check(self.lib.fpga_pci_attach(slot, pf, bar, 0, ctypes.byref(self.handle)), "fpga_pci_attach")
        self._val = ctypes.c_uint32(0)

    @staticmethod
    def _check(rc: int, what: str) -> None:
        if rc != 0:
            raise RuntimeError(f"{what} failed with rc={rc} (running as root? AFI loaded? `sudo fpga-describe-local-image -S 0`)")

    def poke(self, offset: int, value: int) -> None:
        self._check(self.lib.fpga_pci_poke(self.handle, offset, value & 0xFFFFFFFF), "fpga_pci_poke")

    def peek(self, offset: int) -> int:
        self._check(self.lib.fpga_pci_peek(self.handle, offset, ctypes.byref(self._val)), "fpga_pci_peek")
        return self._val.value

    def close(self) -> None:
        self.lib.fpga_pci_detach(self.handle)
