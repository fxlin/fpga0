# f2_hls_hbm_llm · Lab 8 Vitis HLS W4A8 GEMV on AWS F2 HBM2 + XDMA

Runs the **exact same 33 generated Lab 8 Vitis HLS Verilog files** (`hls_rtl/`) used on the local
Alveo U50 (`extras/u50_vitis_llm/`) on real **AWS EC2 F2** hardware (`f2.6xlarge`, VU47P), reading
weights and activations from F2's 16 GiB HBM2 (`0x10_0000_0000`) over XDMA (`/dev/xdma0_h2c_0`,
`/dev/xdma0_c2h_0`).

## Architecture

```
 f2.6xlarge host (Python)
  ├── OCL BAR0 (libfpga_mgmt, F2Bar) ───► s_axi_control (0x1000..0x10FF) + ID/PERF/DBG (0x1100..0x1108)
  └── /dev/xdma0_{h2c,c2h}_0 (pwrite/pread) ──► AWS Shell XDMA ──┐
                                                                 ▼
  cl_dram_hbm_dma (--mode xdma_shell) ── cl_axi_sc_2x2 (512b) ──► HBM2 (0x10_0000_0000..0x13_FFFF_FFFF)
                                                                 ▲
  U_LLM_HLS_F2 (llm_hls_f2_wrapper.sv) ──────────────────────────┘
   ├── llm_gemv_kernel (exact 33 Verilog files from akita Vitis HLS 2022.1, 128-bit m_axi_gmem0/1)
   └── 128b → 512b full-width 64B-aligned AXI4 bridge (SUPPORTS_NARROW_BURST=0 safe)
```

### Critical F2 SmartConnect fix
AWS's `cl_axi_sc_2x2` SmartConnect is configured with **`SUPPORTS_NARROW_BURST=0`** on its 512-bit
ports. Initial AWS HDK `xsim` testing returned corrupted `y[0]=0x07d9768c` because the naive narrow
128-bit transactions were mishandled. `rtl/llm_hls_f2_wrapper.sv` was rewritten to emit strictly
full-width 64-byte-aligned transactions (`ARSIZE=6`, `AWSIZE=6`, `AxADDR[5:0]==0`):
- **Read bridge (`gmem0`, `gmem1`)**: converts each 128-bit INCR burst into one 512-bit INCR burst
  into a 32-line (2 KiB) buffer and slices 128-bit beats back to the HLS kernel.
- **Write bridge (`gmem1`)**: coalesces consecutive narrow beats within each 64-byte line into a
  single byte-masked `AWLEN=0` 512-bit write and issues one `B` response on `WLAST`.

### Register map (byte offsets; CL base is `0x1000` on OCL BAR0)
- `0x000..0x0FF`: passthrough to `llm_gemv_kernel` `s_axi_control` (`AP_CTRL`, `GIE`, `IER`, `ISR`,
  `WMEM`, `ACT`, `Y`, `BASE`, `BEATS`, `ROWS`, `KB`, `GB`)
- `0x100` `ID` (RO): `0x4C4C4D38` (`"LLM8"`)
- `0x104` `PERF` (RO): `clk_main_a0` cycles from `ap_start` write to `interrupt` (`ap_done`) rising
- `0x108` `DBG` (RO): `{16'b0, wr_state[3:0], rd_err_cnt[3:0], r1_state[3:0], r0_state[3:0]}`

## Commands

```bash
# Local Verilator check (all 603 GEMV calls with strict AxSIZE==6 & AxADDR[5:0]==0 assertions)
./run_sim.sh

# AWS HDK integration (inside $AWS_FPGA_REPO_DIR/hdk/cl/examples; also runs on akita-fpga-va!)
python3 ~/fpga-llm-101/extras/f2_hls_hbm_llm/cl/apply_to_cl.py "$PWD/cl_dram_hbm_dma"
cd cl_dram_hbm_dma/verif/scripts && make cl_llm_hbm_smoke_test
cd ../../build/scripts && ./aws_build_dcp_from_cl.py -c cl_dram_hbm_dma --mode xdma_shell

# On f2.6xlarge (after source ~/aws-fpga/sdk_setup.sh)
sudo fpga-load-local-image -S 0 -I agfi-02a56e2a548e5a798
sudo fpga-describe-local-image -S 0 -R -H
sudo "$AWS_FPGA_REPO_DIR/developer_resources/runtime_ami_builder/scripts/install_xdma_driver.sh" -d 0xf001
python3 labs/lab5_gemv_coprocessor/compile_model.py
sudo -E env PATH=$PATH python3 extras/f2_hls_hbm_llm/host/run_on_f2_hbm.py --prompt "ROMEO:" --n-new 60
sudo -E env PATH=$PATH python3 extras/f2_hls_hbm_llm/host/run_on_f2_hbm.py --prompt "ROMEO:" --n-new 60 --no-verify
```

## Build & Verified Results (2026-12-24)

- **AFI / AGFI (`us-west-2`, `projectx`):** `afi-0ca21aca75fb2f4b5` / **`agfi-02a56e2a548e5a798`**
- **DCP build (`r8a.4xlarge`, Vivado 2025.2, `--mode xdma_shell`):** **`33m30s`** (`0:33:29.70`),
  `79.4 MiB` tarball (`83,240,960 bytes`), **0 `.VIOLATED`**
- **Post-route timing:** `WNS = +0.018 ns`, `TNS = 0.000`, `WHS = +0.006 ns`, `THS = 0.000`
  (`clk_main_a0` @ 250 MHz: `+0.018 ns`; `clk_out1_cl_hbm_mmcm` @ 450 MHz: `+0.048 ns`)
- **Post-synth cell usage (CL incl. HBM2 + DDR4 + SmartConnect):** 86,773 LUT1–6, 117,822 FF,
  135 `RAMB36E2`, 10 `RAMB18E2`, 20 `DSP48E2` (+ 3 `DSP48E1` in DDR4 MicroBlaze),
  1 `HBM_TWO_STACK_INTF`, 0 URAM
- **AFI creation time (`us-west-2`):** `19:54:31` → `20:13:59` UTC (**19m28s**)
- **AFI load time on `f2.6xlarge`:** **28.193 s** (`0x1d0f:0xf001`, `0000:34:00.0`)

| Verification target | Result |
|---|---|
| Local Mac (Verilator 5.054, 603 calls) | `TEST PASSED`, 0 mismatches, `1,228 cyc/call`, `dbg=0x00000000`, `1.059 s` |
| AWS `r8a.4xlarge` HDK `xsim` (2-stack HBM2 + XDMA BFM) | `TEST PASSED` (`14m00s`), `ID=0x4c4c4d38`, `PERF=202`, `y[0]=64` |
| `akita-fpga-va` HDK `xsim` (2-stack HBM2 + XDMA BFM, $0) | `TEST PASSED` (`16m04s`), `ID=0x4c4c4d38`, `PERF=202`, `y[0]=64` |
| **Real `f2.6xlarge` (`us-west-2b`, verified)** | **603/603, 0 mismatches, `dbg=0x00000000`**, `HBM=0x6`, weights `0.18 ms`, engine `82,463 cyc = 329.9 µs/tok`, kernel wait `0.470 ms/tok` (`52.2 µs/call`), H2D `0.267 ms`, C2H `0.477 ms`, wall **`2.434 ms/tok`** |
| **Real `f2.6xlarge` (`us-west-2b`, `--no-verify`)** | **603/603, 0 mismatches, `dbg=0x00000000`**, `HBM=0x6`, weights `0.08 ms`, engine `82,461 cyc = 329.8 µs/tok`, kernel wait `0.480 ms/tok` (`53.3 µs/call`), H2D `0.319 ms`, C2H `0.439 ms`, wall **`2.156 ms/tok`** |

Output matched golden exactly: `'ROMEO:\nWhy, then the pardon the strangled and the strains,\nAnd then'`.

Note: `aws_clkgen_deassert_resets(slot)` returned `29` (`FPGA_ERR_CLKGEN_NOT_FOUND`, harmless) and
`HBM_STAT_REG` (`0x0300`) immediately reported `0x6` (ready).
