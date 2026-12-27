# Lab 8 · A deployable HLS kernel: AXI interfaces and DATAFLOW

**Goal:** turn Lab 7's bare datapath into a standalone memory-mapped accelerator kernel that
fetches its own weights and activations over AXI4 bursts, takes commands over AXI4-Lite, and
overlaps memory transfers with compute via `DATAFLOW` — then replay the entire 603-call tiny-LLM
trace through it.

## Overall design

```
 AXI4 (gmem1) ─► load_act ─────► act_buf[16] (PIPO RAM) ──┐
 AXI4 (gmem0) ─► read_weights ─► w_stream (FIFO, 64) ─────┴─► compute ─► y_stream (FIFO, 64) ─► write_y ─► AXI4 (gmem1)

 AXI4-Lite (s_axi_control): base, beats, rows, kb, gb, buffer addresses, ap_start / ap_done
```

`llm_gemv_kernel` splits the accelerator into four functions inside a `#pragma HLS DATAFLOW`
region: `load_act` copies the activation vector from DRAM into on-chip RAM, `read_weights`
burst-reads weight beats from `gmem0` into a FIFO, `compute` runs Lab 7's `II=1` GEMV datapath,
and `write_y` writes the `int48` results (sign-extended to 64 bits) back to `gmem1`.

## AXI in one page

**AXI** (ARM's AMBA family) is the on-chip bus spoken by HLS kernels, Vivado IP, DDR/HBM memory
controllers, and the AWS F2 shell. A **master** initiates transactions; a **slave** responds. You
have now met all three variants:

| Variant | What it moves | Channels | Where it appears |
|---|---|---|---|
| **AXI4** ("full") | Memory-mapped bursts | 5: `AR`/`R` (read addr/data), `AW`/`W`/`B` (write addr/data/resp) | This kernel's `m_axi` ports (`gmem0`, `gmem1`) |
| **AXI4-Lite** | Single 32/64-bit register accesses, no bursts | Same 5 channels, burst length fixed at 1 | This kernel's `s_axi_control`; Lab 9's `llm_accel_axil` |
| **AXI4-Stream** | Addressless point-to-point stream | `TDATA`/`TVALID`/`TREADY` (+ `TLAST`) | Lab 7's `w_in`/`y_out`; every stream since Lab 2 |

- **It is `valid`/`ready` all the way down.** Each of the five channels is an independent
  handshaked stream (Lab 2's protocol, five times over). An AXI4 read pushes one address beat on
  `AR` and receives up to 256 data beats on `R`; a write sends one `AW` beat, the `W` data beats,
  and receives one completion beat on `B`. AXI-Lite fixes burst length to 1 — cheap to build, slow
  for bulk data.
- **Bursts amortize address and DRAM overhead.** One `AR` beat obligates an entire sequence of `R`
  beats:

  ```text
  AR (master → slave), 1 beat  : ARADDR=0x4000  ARLEN=63  ARSIZE=16B  ARBURST=INCR
  R  (slave → master), 64 beats: RDATA ×63, then RDATA + RLAST
  ```

  Only the starting address crosses the bus; the slave computes beat `i`'s address as
  `ARADDR + i · ARSIZE` (`INCR` for consecutive memory, `FIXED` for a FIFO register, `WRAP` for
  cache-line fills). A burst may not cross a 4 KB boundary (`64 × 16 B = 1 KB` here). Because
  `read_weights` loops over consecutive indices, HLS proves `INCR` and emits 64-beat bursts
  (`max_read_burst_length=64`). Note the three address levels: `base` is a software beat index,
  combined with the buffer's AXI-Lite base address into a byte address, then split into legal
  burst `ARADDR`s by the generated `m_axi` adapter.
- **Outstanding transactions hide DRAM latency.** `num_read_outstanding=16` lets the master issue
  up to 16 burst addresses before the first burst's data returns (`16 × 64 = 1,024` beats in
  flight), keeping the `R` channel saturated across hundreds of nanoseconds of DRAM/HBM latency.
- **One flat address space.** Every slave (DRAM controllers, kernel register files) owns a window
  of one byte-addressable map routed by an interconnect crossbar. "Invoking a kernel" is literally
  writing to its AXI-Lite address window.

## Interface synthesis and DATAFLOW concurrency

**One pragma in, ~7,000 lines of bus logic out.** The `INTERFACE` pragmas do not merely rename
ports — `csynth` instantiates full protocol engines around the datapath:

```text
llm_gemv_kernel_control_s_axi.v     588 lines   AXI-Lite slave: register file + address decode
llm_gemv_kernel_gmem0_m_axi.v     2,443 lines   AXI4 read master: burst builder, ARLEN / 4 KB split,
llm_gemv_kernel_gmem1_m_axi.v     3,916 lines     and outstanding-request tracking
```

That generated bus machinery explains why this kernel uses 5–8× the LUTs and FFs of Lab 7's bare
datapath.

**`DATAFLOW`: functions become concurrent processes.** Without `DATAFLOW`, the four functions
would execute sequentially. With it, `csynth` analyzes producer-consumer def-use edges and spawns
an independent FSM per function, synchronized only through the channels between them:
- **`hls::stream` (`w_stream`, `y_stream`)** becomes a real hardware FIFO (`depth=64` gives
  `read_weights` enough elasticity to run ahead and absorb DRAM burst jitter) with per-beat
  `valid`/`ready` backpressure.
- **`act_buf[MAX_KB]`** is read randomly on every row, so it becomes a **ping-pong (PIPO)
  buffer**: two physical copies swapped via full/empty flags so `load_act` for call `N+1` can fill
  one bank while `compute` for call `N` reads the other (when starts are overlapped).

In C simulation the four functions still execute sequentially with unbounded software queues;
true concurrency exists only in the generated RTL.

**Bandwidth arithmetic.** Each 80-bit beat is stored in a 128-bit memory word (`mem_word_t`), so
at 250 MHz and 1 beat/cycle the kernel requests 4.0 GB/s from memory to deliver 2.5 GB/s of
payload. Production HBM kernels pack multiple beats per 512-bit word (e.g., 6 beats = 480 bits per
512-bit word).

## Code map

| File | Role |
|---|---|
| [`src/llm_kernel.h`](src/llm_kernel.h) | Memory word (`128`-bit) and beat/accumulator types + kernel prototype |
| [`src/llm_kernel.cpp`](src/llm_kernel.cpp) | Four `DATAFLOW` processes (`load_act`, `read_weights`, `compute`, `write_y`) + `m_axi`/`s_axilite` pragmas |
| [`tb/tb_llm_kernel.cpp`](tb/tb_llm_kernel.cpp) | C++ testbench replaying Lab 5's 603-call tiny-LLM trace |
| [`hls_config.cfg.in`](hls_config.cfg.in) | Vitis 2025.2 HLS project config template |

---

## How to run

```bash
./run_csim_gcc.sh          # g++ C simulation of all 603 calls of Lab 5's trace (no Vitis needed)
./run_hls.sh csim          # same inside Vitis
./run_hls.sh csynth        # inspect dataflow channels, II, and generated AXI-Lite register map
./run_hls.sh cosim         # RTL co-simulation of the first MAX_CALLS calls (default 9 = 1 token)
./run_hls.sh impl          # Vivado synth + P&R of generated RTL: post-route timing & resources
./run_hls.sh package       # export Vivado IP (m_axi + s_axilite + C header xllm_gemv_kernel_hw.h)
```

After `csynth`, inspect the dataflow report (process IIs, FIFO depths, PIPO `act_buf`), the
interface summary (`m_axi_gmem0`, `m_axi_gmem1`, `s_axi_control`), and the generated Verilog under
`build/hls/hls/syn/verilog/`. After `package`, compare `xllm_gemv_kernel_hw.h` against the
hand-written register map in Lab 9's `llm_accel_axil.sv`.

## Results

Expected C simulation output (`./run_csim_gcc.sh`):

```text
603 GEMV calls, 463372 weight beats, 0 mismatches
TEST PASSED
```

Post-route implementation on the KU5P at a 4.0 ns / 250 MHz target (Vivado/Vitis 2025.2,
2026-11-21, `csynth` + `impl`):

| Metric | Lab 7 bare datapath | Lab 8 AXI + DATAFLOW kernel | Overhead ratio |
|---|---:|---:|---:|
| LUT | 711 | 4,002 | 5.6× |
| FF | 767 | 5,870 | 7.7× |
| DSP48E2 | 9 | 9 | 1.0× |
| RAMB18 | 0 | 12 (6 BRAM tiles) | — |
| WNS at 4.0 ns | +1.606 ns | +1.162 ns | — |

The exact 33 Verilog files generated by this lab's `csynth` were also deployed and verified bit
for bit (603/603 GEMVs, 0 mismatches) on real hardware in two follow-on targets:
- **AWS F2 (`f2.6xlarge`, HBM2 + XDMA @ 250 MHz):** `2.156 ms/tok` wall time
  ([`extras/f2_hls_hbm_llm/`](../../extras/f2_hls_hbm_llm/README.md)).
- **Alveo U50 (HBM2 @ 200 MHz):** `1.689 ms/tok` wall time
  ([`extras/u50_vitis_llm/`](../../extras/u50_vitis_llm/README.md)).

*(Note: local Vitis `csim`, `cosim`, and `package` have not yet been run; `run_csim_gcc.sh`,
`csynth`, `impl`, and both real-FPGA deployments above are verified.)*
