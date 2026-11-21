# Lab 8 · A deployable HLS kernel: AXI interfaces and DATAFLOW

**Goal:** turn Lab 7's datapath into a kernel with the interfaces real accelerators use. It
reads weights from memory itself over AXI4 (like Lab 5's hand-written DMA), takes commands over
AXI-Lite, and runs its stages concurrently with DATAFLOW. Then replay the entire tiny-LLM trace
through it.

## Run

```bash
./run_csim_gcc.sh          # g++ C simulation of all 603 GEMV calls of the Lab 5 trace (no Vitis)
./run_hls.sh csim          # same inside Vitis
./run_hls.sh csynth        # look at the dataflow report and the generated AXI-Lite register map
./run_hls.sh cosim         # RTL co-simulation of the first MAX_CALLS calls (default 9 = one token)
./run_hls.sh package       # Vivado IP with m_axi + s_axilite ports
```

```
603 GEMV calls, 463372 weight beats, 0 mismatches
TEST PASSED
```

## Read

[`src/llm_kernel.h`](src/llm_kernel.h), [`src/llm_kernel.cpp`](src/llm_kernel.cpp): four
functions in a DATAFLOW region:

```
 AXI4 (gmem1) ─► load_act ──► act_buf[16] (ping-pong RAM) ─┐
 AXI4 (gmem0) ─► read_weights ──► w_stream (FIFO, 64) ─────► compute ──► y_stream (FIFO) ──► write_y ─► AXI4 (gmem1)
 AXI-Lite: base, beats, rows, kb, gb, ap_start/ap_done, and the three buffer addresses
```

## Concepts

**`m_axi`: the kernel is the bus master.** The host only tells the kernel *where* the data is
(`offset=slave` puts the buffer addresses into AXI-Lite registers); the kernel fetches it. The
pipelined loop in `read_weights` reads consecutive addresses, so HLS turns it into AXI **burst**
reads (`max_read_burst_length=64`, up to `num_read_outstanding=16` bursts in flight). That's
everything Lab 5's DMA did by hand, plus the latency tolerance its exercise 2 asks for.

**`s_axilite`: a generated register map.** HLS creates the control registers and a C driver
header. After `package`, find `xllm_gemv_kernel_hw.h` under `build/hls/` and compare its offsets
with the hand-written register map in Lab 9's `llm_accel_axil.sv`. Same idea, generated.

**DATAFLOW: functions become concurrent processes.** Without it, the four functions would run
one after another. With it, `read_weights` streams beat *n+1* while `compute` works on beat *n*
and `write_y` stores the previous row. The array `act_buf` between `load_act` and `compute`
becomes a ping-pong (PIPO) buffer: two copies, so a producer can fill one while the consumer reads
the other.
In C simulation the functions still run in order (the hls::stream FIFOs are unbounded); the
concurrency only exists in hardware, which is why co-simulation matters.

**Bandwidth arithmetic.** Each weight beat sits in its own 128-bit memory word (80 bits used),
so at 250 MHz and one beat per cycle the kernel asks memory for 4 GB/s, of which 2.5 GB/s is
payload. Packing 6 beats into a 512-bit word (exercise 1) is what you'd do for HBM.

## What to look at

- csynth **dataflow viewer / report**: the four processes, the channels between them (FIFO depths,
  PIPO for `act_buf`), and each process's II. The slowest process sets the kernel's throughput.
- **Interface summary**: `m_axi_gmem0`, `m_axi_gmem1`, `s_axi_control`, with their data widths.
- **Co-simulation**: total cycles for a decode step's 9 calls. Compare with Lab 5's
  `engine cycles / token` (6,970). How much did AXI latency and start/stop overhead per call cost?

## Exercises

1. **512-bit memory words.** Store 6 beats per 512-bit word (480 bits used) and unpack them in
   `read_weights`. Update `compile_model.py`'s layout (a "compiler" change!) and the testbench.
   Does `read_weights` still keep up with `compute`?
2. **Keep the kernel running.** Each call pays a start/finish overhead. Restructure so one kernel
   invocation processes all 9 GEMVs of a token from a small command list in memory: an HLS
   version of an instruction stream.
3. **Two compute units.** Split the rows of each matrix between two `compute` instances fed by two
   weight streams. What has to change in `write_y`?
4. **On F2 (advanced, after Lab 9).** The exported IP's `s_axi_control` can hang off the F2 shell's
   OCL interface and its `m_axi` ports off DDR/HBM, using AWS's IP Integrator flow
   (`hello_world_hlx` / `cl_ipi_cdma_test_hlx` examples in aws-fpga). The host then puts weights in
   card memory through the PCIS window (BAR4) instead of through registers.
