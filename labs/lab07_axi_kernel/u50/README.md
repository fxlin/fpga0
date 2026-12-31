# Alveo U50 Deployment · Lab 7 W4A8 GEMV Kernel (HBM2 + XRT)

Runs Lab 7's W4A8 GEMV AXI4 kernel (either the **HLS** track `gemv_w4a8_kernel.cpp` or the **RTL**
track `../rtl/gemv_w4a8_kernel_rtl.sv`) on a real **AMD Alveo U50** (`akita-fpga-va`, platform
`xilinx_u50_gen3x16_xdma_5_202210_1`) with all 6,916 weight beats in **HBM2** and host
communication via **XRT / `pyxrt`**.

## Files

| File | Role |
|---|---|
| [`gemv_w4a8_kernel.cpp`](gemv_w4a8_kernel.cpp) | Self-contained Lab 7 HLS kernel with `extern "C"` linkage for `v++` |
| [`build_u50_xclbin.sh`](build_u50_xclbin.sh) | Builds HLS `.xo` + `.xclbin` under `/data00/scratch/ido/u50_llm` (Vitis 2022.1) |
| [`package_rtl_xo.tcl`](package_rtl_xo.tcl) | Packages Lab 7's RTL AXI4 kernel (`gemv_w4a8_kernel_rtl` + `gemv_w4a8`) as a Vitis RTL `.xo` |
| [`build_u50_rtl_xclbin.sh`](build_u50_rtl_xclbin.sh) | Builds RTL `.xo` + `.xclbin` under `/data00/scratch/ido/u50_llm_rtl` (Vitis 2022.1) |
| [`run_on_u50.py`](run_on_u50.py) | `pyxrt` runner: loads either `.xclbin`, uploads weights to HBM2, replays 603 GEMVs |

## Build & Run (on `akita-fpga-va`)

```bash
# HLS track (verified on silicon)
./build_u50_xclbin.sh
# RTL track (same register map & ports -> same host script)
./build_u50_rtl_xclbin.sh

source /opt/xilinx/xrt/setup.sh
python3 ../../../common/tinyllm/compile_model.py
python3 run_on_u50.py --xclbin /data00/scratch/ido/u50_llm/gemv_w4a8_kernel.xclbin --prompt "ROMEO:" --n-new 60
python3 run_on_u50.py --xclbin /data00/scratch/ido/u50_llm/gemv_w4a8_kernel.xclbin --prompt "ROMEO:" --n-new 60 --no-verify
```

See [`../README.md`](../README.md#real-alveo-u50-silicon-akita-fpga-va-hbm2--xrt--200-mhz-2026-12-24)
for full measured build and silicon results (`1.689 ms/tok`, 603/603 GEMVs, 0 mismatches).
