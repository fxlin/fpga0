# Lab 08 · AWS EC2 F2 HBM2 streaming & Host DMA deployment

**Goal:** deploy Lab 7's W4A8 GEMV AXI4 kernel (either the Vitis HLS track or the hand-written
SystemVerilog RTL track) onto a real **AWS EC2 F2** (`f2.6xlarge`, Virtex UltraScale+ VU47P) where
**weights live in and stream from 16 GiB HBM2** and the **x86 host bulk-loads HBM2 over PCIe
XDMA** (XDMA-AMD's pcie dma engine), replaying all 603 calls of the tiny LLM bit-exactly on silicon.

Read **[docs/07-aws-f2.md](../../docs/07-aws-f2.md)** first for AWS F2 fundamentals (Shell vs.
Custom Logic, `cl_ports.vh`, `small_shell` vs. `xdma_shell`, DCP → AFI, and how F2's HDK flow
differs from Vitis/XRT on a local Alveo card). For AWS account, IAM, quota, and instance setup,
see **[docs/PLAYBOOK-aws-setup.md](../../docs/PLAYBOOK-aws-setup.md)**.

## Overall design: Host DMA + HBM2 streaming

Lab 8 cleanly separates the **control plane** from the **data plane**:

- **Data plane (Host DMA ↔ 16 GiB HBM2 ↔ GEMV kernel):** the host uses AWS's **XDMA** engine
  (`/dev/xdma0_h2c_0` / `/dev/xdma0_c2h_0` over the Shell's 512-bit `PCIS` bus) to bulk-load all
  quantized model weights into **HBM2** once at startup, and to DMA each activation vector in and
  output vector out. During compute, the GEMV kernel streams weights and activations directly from
  HBM2 over wide AXI4 bursts through a 128-bit → 512-bit bridge into `cl_axi_sc_2x2`.
- **Control plane (PCIe BAR0 / `OCL`):** the host sends only lightweight 32-bit AXI4-Lite register
  writes (`libfpga_mgmt`) to set base pointers/shapes, pulse `ap_start`, and poll `ap_done`.

```text
  f2.6xlarge host (x86 Python: host/run_on_f2_hbm.py)
   ├── Control: OCL BAR0 (libfpga_mgmt) ────────► OCL splitter (addr[12])
   │                                               ├── 0x0000..0x0FFF ─► CL_OCL_SLV (HBM ready @ 0x0300)
   │                                               └── 0x1000..0x1FFF ─► llm_hls_f2_wrapper (CSRs + kernel)
   │
   └── Data: /dev/xdma0_{h2c,c2h}_0 ────────────► AWS Shell XDMA (PCIS, 512b AXI4)
            (pwrite/pread bulk DMA)                               │
                                                                  ▼
                                                        cl_axi_sc_2x2 (512b SmartConnect)
                                                          │                      ▲
                                                          ▼                      │ 512b full-width AXI4
                                                16 GiB HBM2                      │ (64B-aligned only)
                                           (0x10_0000_0000..)       llm_hls_f2_wrapper.sv
                                             ├── WMEM @ +0x00_0000   ├── 128b → 512b AXI4 bridge
                                             ├── ACT  @ +0x10_0000   └── gemv_w4a8_kernel (Lab 7 HLS or RTL)
                                             └── Y    @ +0x20_0000        (128b m_axi_gmem0/1 + s_axi_control)
```

### HBM2 memory layout and lifecycle

In AWS's `cl_dram_hbm_dma` Custom Logic, `cl_axi_sc_2x2` maps the 16 GiB HBM2 stacks to byte
addresses `0x10_0000_0000..0x13_FFFF_FFFF`. Both host XDMA transfers (`os.pwrite`/`os.pread` file
offsets) and kernel `m_axi` pointers share this exact address space:

| Buffer | HBM2 byte address | Size (tiny LLM) | Loaded when | Accessed by |
|---|---|---|---|---|
| **Weights (`WMEM`)** | `0x10_0000_0000` | 128 KiB padded (6,916 × 16 B beats) | **Once at startup** via XDMA H2C (`0.08–0.18 ms`) | Kernel `m_axi_gmem0` (read-only burst stream) |
| **Activations (`ACT`)** | `0x10_0010_0000` | ≤ 256 B (padded to 64 B) | Per GEMV call via XDMA H2C | Kernel `m_axi_gmem1` (read burst) |
| **Outputs (`Y`)** | `0x10_0020_0000` | `rows × 8 B` (`int64` results) | Read per GEMV call via XDMA C2H | Kernel `m_axi_gmem1` (write burst) |

Because `WMEM`, `ACT`, and `Y` addresses stay fixed across the run, the host writes the three
64-bit pointer registers once during initialization and only updates `(base, beats, rows, kb, gb)`
before each `ap_start`.

## 128-bit → 512-bit full-width AXI4 bridge (`SUPPORTS_NARROW_BURST=0`)

AWS's `cl_axi_sc_2x2` SmartConnect disables narrow AXI bursts (`SUPPORTS_NARROW_BURST=0`) on its
512-bit ports to save LUTs. Connecting Lab 7's 128-bit (`AxSIZE = 4`) masters directly causes
silent data corruption (caught in AWS HDK `xsim` during bring-up).

[`rtl/llm_hls_f2_wrapper.sv`](rtl/llm_hls_f2_wrapper.sv) adapts both 128-bit masters (`gmem0`,
`gmem1`) onto a single strictly **full-width, 64-byte-aligned** 512-bit AXI4 master (`AxSIZE = 6`,
`AxADDR[5:0] == 0`):

- **Read bridge (`gmem0` weights, `gmem1` activations):** rounds each 128-bit `INCR` burst up to
  one 64-byte-aligned 512-bit `INCR` burst (`ARSIZE = 6`, up to 32 × 64 B = 2 KiB buffered per
  channel) with round-robin `AR` arbitration (`ARID = 0` for `gmem0`, `ARID = 1` for `gmem1`),
  then slices the requested 128-bit lanes back to the kernel.
- **Write bridge (`gmem1` results):** coalesces consecutive 128-bit write beats falling in the same
  64-byte line into a single byte-masked 512-bit write (`AWSIZE = 6`, `AWLEN = 0`, 64-bit `WSTRB`),
  flushing whenever a beat crosses a 64 B boundary or asserts `WLAST`, and returning one `B`
  response when the burst completes.
- **Wrapper CSRs (OCL BAR0 base `0x1000`):**
  - `0x000..0x0FF` — passthrough to `gemv_w4a8_kernel` `s_axi_control` (`AP_CTRL`, `GIE`, `IER`,
    `ISR`, `WMEM`, `ACT`, `Y`, `BASE`, `BEATS`, `ROWS`, `KB`, `GB`).
  - `0x100` `ID` (RO) — `0x4C4C4D38` (`"LLM8"`).
  - `0x104` `PERF` (RO) — `clk_main_a0` cycles from `ap_start` write to `interrupt` (`ap_done`)
    rising edge.
  - `0x108` `DBG` (RO) — `{16'b0, 1'b0, wr_state[2:0], rd_err_cnt[3:0], 2'b0, r1_state[1:0], 2'b0, r0_state[1:0]}`
    (non-zero `rd_err_cnt` flags any non-`OKAY` AXI read response).

## Patching `cl_dram_hbm_dma` and HLS vs. RTL kernel tracks

Rather than writing an entire F2 shell wrapper from scratch, [`cl/apply_to_cl.py`](cl/apply_to_cl.py)
patches AWS's reference `cl_dram_hbm_dma` example CL in four clean steps:

1. **Copies kernel RTL + `llm_hls_f2_wrapper.sv`** into `$CL_DIR/design/` and registers them in
   `verif/scripts/top.*.f` and `build/scripts/encrypt.tcl`.
2. **Splits OCL BAR0 on `addr[12]`:** `0x0000..0x0FFF` continues to AWS's `CL_OCL_SLV` (preserving
   HBM2 ready status at `0x0300`), while `0x1000..0x1FFF` routes to `llm_hls_f2_wrapper`.
3. **Replaces `CL_DRAM_DMA_AXI_MSTR` with `U_LLM_HLS_F2`** on `cl_axi_mstr_bus` (the 512-bit AXI4
   master port into `cl_axi_sc_2x2` → HBM2).
4. **Enables `DISABLE_VJTAG_DEBUG`** in `cl_dram_dma_defines.vh` to omit unused Virtual JTAG
   ILA/VIO debug cores and speed up synthesis/P&R.

**Three kernel configurations drop into the exact same `cl_dram_hbm_dma` hookup:**
- **1× HLS track (default, silicon-verified on `f2.6xlarge`):** 33 Verilog files in
  [`hls_rtl/`](hls_rtl/) (`gemv_w4a8_kernel`, 9 `DSP48E2`) behind `llm_hls_f2_wrapper.sv`
  (128b → 512b bridge, `ID = 0x4C4C4D38`).
- **1× RTL track (`KERNEL=rtl` / `apply_to_cl.py --rtl`):** Lab 7's hand-written SV kernel
  (`gemv_w4a8_kernel_rtl.sv` + Lab 3's `gemv_w4a8.sv`, 1 `DSP48E2`) behind
  [`rtl/gemv_w4a8_kernel_rtl_shim.sv`](rtl/gemv_w4a8_kernel_rtl_shim.sv) and the same 128b → 512b
  bridge.
- **4× row-parallel native 512-bit track (`./run_sim_4x.sh` / `apply_to_cl.py --4x` /
  `run_on_f2_hbm.py --4x`):** instantiates Lab 7's `gemv_w4a8_kernel_4x_rtl.sv` (4× Lab 3
  `gemv_w4a8`, 4 `DSP48E2`, native `AxSIZE = 6`) inside
  [`rtl/llm_f2_512_wrapper.sv`](rtl/llm_f2_512_wrapper.sv) (`ID = 0x4C4C4D34`). Because every
  `m_axi` port is natively 512-bit 64 B aligned, **the entire 128b → 512b width bridge, read line
  buffers, and write-coalescing FSM disappear** — leaving only a zero-cycle `AW`/`W`/`B` wire
  passthrough and a stateless 2-to-1 `AR`/`R` mux onto `cl_axi_mstr_bus` (cutting simulated latency
  from `1,228` to **`227` cyc/call**, **5.4× faster**).

## Host execution loop and latency breakdown

[`host/run_on_f2_hbm.py`](host/run_on_f2_hbm.py) drives real F2 silicon in four steps:

1. **Bring up clocks & HBM2:** calls `aws_clkgen_deassert_resets(slot)` and polls OCL `0x0300`
   until HBM2 PHY calibration reports ready (`(st & 0xE) == 0x6`), then checks `ID == 0x4C4C4D38`.
2. **One-time weight upload:** writes the 128 KiB quantized weight image into HBM2 at
   `0x10_0000_0000` via `os.pwrite(h2c_fd, wbuf, HBM_WMEM)` (`0.08–0.18 ms`) and programs the fixed
   `WMEM`/`ACT`/`Y` pointer CSRs.
3. **Per-GEMV call (9 calls/token):** quantizes `x` to `int8`, DMAs the padded activation vector to
   `HBM_ACT` (`os.pwrite`), writes `(base, beats, rows, kb, gb)` + `AP_CTRL = 1` over BAR0, polls
   `AP_CTRL[1]` (`ap_done`), acknowledges `ap_continue`/`ISR`, and DMAs `rows × 8 B` results back
   from `HBM_Y` (`os.pread`).
4. **Verify & report:** checks all 603 GEMV outputs bit-for-bit against `common/quant.py` and prints
   hardware `PERF` cycles alongside host DMA and wall-time splits.

On real `f2.6xlarge` (`--no-verify`), each token takes **`2.156 ms`**:
- `0.330 ms` on-chip GEMV engine time (`82,461` cycles @ 250 MHz) / `0.480 ms` kernel wait (incl.
  BAR0 launch/poll)
- `0.319 ms` XDMA H2D activations + `0.439 ms` XDMA C2H outputs (`0.758 ms` total small-DMA
  overhead from 18 per-token Python `os.pwrite`/`os.pread` syscalls)
- `~0.92 ms` Python/NumPy quantization, attention, and loop overhead

Eliminating the remaining host-boundary overhead requires fusing multiple layers on chip (dispatch
once per token instead of 9×) and using pinned/batched DMA buffers rather than per-call syscalls.

## Code map

| File | Role |
|---|---|
| [`hls_rtl/`](hls_rtl/) | 33 Verilog files generated by Lab 7's Vitis HLS synthesis (`gemv_w4a8_kernel`) |
| [`rtl/gemv_w4a8_kernel_rtl_shim.sv`](rtl/gemv_w4a8_kernel_rtl_shim.sv) | Port shim allowing Lab 7's hand-written RTL kernel (`KERNEL=rtl`) to drop into the F2 wrapper |
| [`rtl/llm_hls_f2_wrapper.sv`](rtl/llm_hls_f2_wrapper.sv) | 1× 128b → 512b full-width 64B-aligned AXI4 bridge + OCL CSR mux (`ID`/`PERF`/`DBG`) |
| [`rtl/llm_f2_512_wrapper.sv`](rtl/llm_f2_512_wrapper.sv) | **4× bridgeless 512-bit F2 wrapper** (zero width bridge: direct `AW`/`W`/`B` + stateless `AR`/`R` mux) |
| [`tb/tb_hls_f2_wrapper.sv`](tb/tb_hls_f2_wrapper.sv) | 1× local 512-bit AXI4 HBM2 memory model + strict `AxSIZE==6` / 64B assertions (603 calls) |
| [`tb/tb_f2_512_wrapper.sv`](tb/tb_f2_512_wrapper.sv) | 4× local 512-bit AXI4 HBM2 testbench verifying `llm_f2_512_wrapper` (603 calls) |
| [`run_sim.sh`](run_sim.sh), [`run_sim_4x.sh`](run_sim_4x.sh) | Local simulation runners (`KERNEL=hls\|rtl` for 1×, `run_sim_4x.sh` for 4× bridgeless) |
| [`cl/apply_to_cl.py`](cl/apply_to_cl.py) | Patches AWS's `cl_dram_hbm_dma` CL (default 1× HLS, `--rtl` for 1× SV, `--4x` for 4× bridgeless) |
| [`cl/cl_llm_hbm_smoke_test.sv`](cl/cl_llm_hbm_smoke_test.sv), [`cl/cl_llm_hbm_4x_smoke_test.sv`](cl/cl_llm_hbm_4x_smoke_test.sv) | AWS HDK 2-stack HBM2 + XDMA Shell-BFM smoke tests (1× `y[0]=64`; 4× `y[0..3]=64,128,192,256`) |
| [`host/f2_bar.py`](host/f2_bar.py) | `ctypes` wrapper around AWS `libfpga_mgmt` BAR0 `poke`/`peek` |
| [`host/run_on_f2_hbm.py`](host/run_on_f2_hbm.py) | End-to-end `f2.6xlarge` runner over XDMA (`/dev/xdma0_*`) + BAR0 (`F2Bar`) |

---

## How to run

```bash
# 1. Local 603-call simulation with strict 64B full-width AXI4 assertions (Verilator)
SIM=verilator N_RUN=603 ./run_sim.sh                # 1x HLS track + 128->512b bridge (~1.1 s)
KERNEL=rtl SIM=verilator N_RUN=603 ./run_sim.sh     # 1x RTL track + 128->512b bridge (~0.34 s)
SIM=verilator ./run_sim_4x.sh                       # 4x RTL track, bridgeless 512b (~0.14 s)

# 2. Patch AWS cl_dram_hbm_dma & run 2-stack HBM2 + XDMA Shell-BFM xsim
#    (runs locally at $0 on any x86 Linux box with Vivado 2025.2, or on an AWS build host)
source ~/aws-fpga/hdk_setup.sh
cd "$AWS_FPGA_REPO_DIR/hdk/cl/examples"
python3 ~/fpga-llm-101/labs/lab08_aws_f2/cl/apply_to_cl.py "$PWD/cl_dram_hbm_dma"         # add --rtl or --4x
cd cl_dram_hbm_dma/verif/scripts && make cl_llm_hbm_smoke_test                           # or cl_llm_hbm_4x_smoke_test

# 3. Build VU47P DCP (--mode xdma_shell) on AWS build host & submit AFI
#    (see docs/PLAYBOOK-aws-setup.md for S3 bucket, IAM role, and aws ec2 create-fpga-image)
cd ../../build/scripts && ./aws_build_dcp_from_cl.py -c cl_dram_hbm_dma --mode xdma_shell

# 4. Run on real f2.6xlarge (replace agfi-... with your built AGFI ID; terminate instance when done)
source ~/aws-fpga/sdk_setup.sh
sudo fpga-load-local-image -S 0 -I agfi-02a56e2a548e5a798
sudo fpga-describe-local-image -S 0 -R -H
sudo "$AWS_FPGA_REPO_DIR/developer_resources/runtime_ami_builder/scripts/install_xdma_driver.sh" -d 0xf001
python3 common/tinyllm/compile_model.py
sudo -E env PATH=$PATH python3 labs/lab08_aws_f2/host/run_on_f2_hbm.py --prompt "ROMEO:" --n-new 60
sudo -E env PATH=$PATH python3 labs/lab08_aws_f2/host/run_on_f2_hbm.py --prompt "ROMEO:" --n-new 60 --no-verify
```

## Results

Verified end-to-end on real AWS F2 hardware (`f2.6xlarge`, `us-west-2`, Vivado 2025.2, 2026-12-24;
full logs in [`docs/FINDINGS-2026-12-24-aws-f2-run.md`](../../docs/FINDINGS-2026-12-24-aws-f2-run.md)):

- **AFI / AGFI (HLS track):** `afi-0ca21aca75fb2f4b5` / **`agfi-02a56e2a548e5a798`**
- **DCP build (`r8a.4xlarge`, `--mode xdma_shell`):** `33m30s` (`79.4 MiB`), **0 `.VIOLATED`**
  - `clk_main_a0` @ 250 MHz: **WNS `+0.018 ns`**, **WHS `+0.006 ns`**
  - `clk_out1_cl_hbm_mmcm` @ 450 MHz: **WNS `+0.048 ns`**
- **Post-synth CL usage (incl. HBM2 + DDR4 + SmartConnect):** 86,773 LUTs, 117,822 FFs,
  135 `RAMB36E2`, 10 `RAMB18E2`, 20 `DSP48E2`, 1 `HBM_TWO_STACK_INTF`
- **AFI creation:** `19m28s`; **AFI load on `f2.6xlarge`:** `28.193 s` (`0x1d0f:0xf001`)
- fxl: below kernel_wait: total kernel time from host's POV

| Verification target | Result |
|---|---|
| Local Verilator (1× HLS + 128→512b bridge, 603 calls) | `TEST PASSED`, 0 mismatches, `1,228 cyc/call`, `dbg=0x00000000` (`1.07 s`) |
| Local Verilator (1× `KERNEL=rtl` + bridge, 603 calls) | `TEST PASSED`, 0 mismatches, `1,109 cyc/call`, `dbg=0x00000000` (`0.34 s`) |
| **Local Verilator / Vivado `xsim` (4× bridgeless 512b, 603 calls)** | **`TEST PASSED`, 0 mismatches, `227 cyc/call` (5.4× faster), `dbg=0x00000000` (Verilator `0.14 s` / `xsim` `3.7 s`)** |
| AWS `r8a.4xlarge` HDK `xsim` (1×, 2-stack HBM2 + XDMA BFM) | `TEST PASSED` (`14m00s`), `ID=0x4c4c4d38`, `PERF=202`, `y[0]=64` |
| Local x86 Linux HDK `xsim` (`akita-fpga-va`, 1×, $0) | `TEST PASSED` (`16m04s`), `ID=0x4c4c4d38`, `PERF=202`, `y[0]=64` |
| **Local x86 Linux HDK `xsim` (`akita-fpga-va`, 4× bridgeless, $0)** | **`TEST PASSED` (`16m17s`), `ID=0x4c4c4d34`, `PERF=227`, `y[0..3]=64,128,192,256`, 0 protocol errors** |
| **Real `f2.6xlarge` (verified)** | **603/603, 0 mismatches**, engine `329.9 µs/tok`, kernel wait `0.470 ms/tok`, H2D `0.267 ms`, C2H `0.477 ms`, wall **`2.434 ms/tok`** |
| **Real `f2.6xlarge` (`--no-verify`)** | **603/603, 0 mismatches**, weights `0.08 ms`, engine `329.8 µs/tok`, kernel wait `0.480 ms/tok`, H2D `0.319 ms`, C2H `0.439 ms`, wall **`2.156 ms/tok`** |

*(Note: the 4× bridgeless `--4x` F2 path is verified bit-exact across all 603 calls in Verilator
and 4-state `xsim` AND passed AWS's real 2-stack HBM2 + XDMA Shell-BFM `cl_llm_hbm_4x_smoke_test`
with 0 protocol errors on `akita-fpga-va`; its VU47P DCP build and `f2.6xlarge` silicon run have
not yet been executed on AWS.)*

Generated text on real `f2.6xlarge` silicon matched golden bit for bit:
`'ROMEO:\nWhy, then the pardon the strangled and the strains,\nAnd then'`.
