# u50_vitis_llm · Lab 8 W4A8 GEMV DATAFLOW kernel on Alveo U50 (HBM2 + XRT)

Runs Lab 8's Vitis HLS W4A8 GEMV DATAFLOW kernel (`llm_gemv_kernel`) on a real **AMD Alveo U50**
(`akita-fpga-va`, platform `xilinx_u50_gen3x16_xdma_5_202210_1`) with all 6,916 weight beats in
**HBM2** and host communication via **XRT / `pyxrt`**.

## Files

| File | Role |
|---|---|
| [`llm_gemv_kernel.cpp`](llm_gemv_kernel.cpp) | Self-contained Lab 8 HLS kernel with `extern "C"` linkage for `v++` |
| [`build_u50_xclbin.sh`](build_u50_xclbin.sh) | Builds `.xo` + `.xclbin` in `/data00/scratch/ido/u50_llm` using Vitis 2022.1 |
| [`run_on_u50.py`](run_on_u50.py) | `pyxrt` runner: loads `.xclbin`, uploads weights to HBM2, replays 603 GEMVs |

## Build & Run (on `akita-fpga-va`)

```bash
/data00/scratch/ido/fpga0/extras/u50_vitis_llm/build_u50_xclbin.sh
source /opt/xilinx/xrt/setup.sh
cd /data00/scratch/ido/fpga0
python3 labs/lab5_gemv_coprocessor/compile_model.py
python3 extras/u50_vitis_llm/run_on_u50.py --prompt "ROMEO:" --n-new 60
python3 extras/u50_vitis_llm/run_on_u50.py --prompt "ROMEO:" --n-new 60 --no-verify
```

## Measured results (2026-12-24, real Alveo U50, `DATA_CLK` 200 MHz)

- **Build (Vitis 2022.1, `-j 32`):**
  - `v++ -c`: **37 s**, `llm_gemv_kernel.xo` = 449 KiB (estimated Fmax 411.0 MHz, all loops II=1)
  - `v++ -l`: **2,744 s** (45 min 44 s), `llm_gemv_kernel.xclbin` = **30 MiB**
  - Total build time: **46 min 21 s**
  - Routed timing: **WNS +0.055 ns**, WHS +0.009 ns, **0 failing endpoints** (of 460,321)
- **On-hardware run (603 GEMV calls, 67 tokens, exact Shakespeare match, 0 mismatches):**
  - Weight upload (128 KiB padded into HBM2): **0.11 ms**
  - Verified (`verify=True`): kernel wait **0.726 ms/tok** (80.7 µs/call), H2D **0.160 ms/tok**, D2H **0.176 ms/tok**, wall **2.066 ms/tok**
  - Pure (`--no-verify`): kernel wait **0.618 ms/tok** (68.7 µs/call), H2D **0.157 ms/tok**, D2H **0.176 ms/tok**, wall **1.689 ms/tok**
  - Thermals immediately after run: FPGA **64 °C**, HBM **59 °C**
