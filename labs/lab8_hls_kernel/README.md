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
./run_hls.sh impl          # Vivado synthesis + P&R of the generated RTL: real timing and resources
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

## AXI in one page

AXI (from ARM's AMBA family) is the on-chip bus everything in this ecosystem speaks: HLS
kernels, Vivado IP, the DDR/HBM controllers, the F2 shell. A **master** initiates transactions;
a **slave** responds. Three variants, all of which you have now met:

| Variant | What it moves | Structure | Where you've seen it |
|---|---|---|---|
| **AXI4** ("full") | memory-mapped bursts | 5 channels: AR/R (read address/data), AW/W/B (write address/data/response) | this kernel's `m_axi` ports |
| **AXI4-Lite** | single 32/64-bit register reads/writes, no bursts | the same 5 channels, one beat each | this kernel's control port; Lab 9's `llm_accel_axil` |
| **AXI4-Stream** | an addressless stream of beats | TDATA/TVALID/TREADY (+ TLAST) | Lab 7's `w_in`; in spirit, every stream since Lab 2 |

**It's valid/ready all the way down.** Each of the five channels is an independent handshaked
stream — Lab 2's protocol, five times over. An AXI4 read is: master pushes one beat into AR
("address 0x4000, 64 beats, incrementing"), slave answers with 64 beats on R. A write is one AW
beat, the data beats on W, and one B beat coming back to say it landed. AXI-Lite is the same
conversation with every burst length fixed at 1 — which is why it's cheap to implement and slow
to move bulk data through (Lab 9 pays 3 register writes per weight beat).

**Bursts: one starting address, many implied beats.** A burst is one AR beat obligating up to
256 R beats:

```
AR (master→slave), 1 beat :  ARADDR=0x4000  ARLEN=63  ARSIZE=16B  ARBURST=INCR
R  (slave→master), 64 beats:  RDATA ×63, then RDATA+RLAST        (RLAST = in_last's sibling)
```

Only the *starting* address crosses the bus; beat *i*'s address is computed by the slave as
`ARADDR + i·ARSIZE` — a rule, not data. The burst types are exactly the allowed address rules:
INCR (consecutive, what memory wants), FIXED (same address, reading a FIFO register), WRAP
(cache-line fills); a gather has no rule, so it can't be one burst. One hard limit: a burst may
not cross a 4 KB boundary (64 × 16 B = 1 KB here, comfortably legal). The payoff is that the
address handshake, the interconnect's arbitration decision and the DRAM row activation are paid
once per burst instead of once per word. `read_weights`' loop over consecutive addresses is what
lets HLS prove INCR and emit 64-beat bursts (`max_read_burst_length=64`); the ARLEN bookkeeping
and 4 KB splitting live in the generated `gmem0_m_axi.v`.

Naming care: the kernel argument `base` is a *beat index* into the weight array (software
bookkeeping from the manifest), not an AXI address. The byte address is formed underneath:
buffer's DRAM address (from the AXI-Lite register) + `(base+i)` scaled to bytes, then carved
into bursts, each with its own starting ARADDR. Three "addresses" at three levels, derived
mechanically.

**Outstanding transactions hide latency.** The master may issue the address for burst *n+1*
(and *n+2*, …) before burst *n*'s data has returned — `num_read_outstanding=16` allows 16 in
flight. DRAM answers hundreds of nanoseconds later, but the R channel never goes idle: 16 bursts
× 64 beats is up to 1,024 beats of weights in the pipe at any moment. This is exactly Lab 5
exercise 2 (N-cycle latency, M outstanding requests), bought as pragma arguments.

**One flat address space.** "Memory-mapped" means every slave — each DRAM controller, each
kernel's register file — owns a window of one byte-addressable map, and the **interconnect** (a
generated crossbar) routes every transaction by its address, arbitrating when two masters want
the same slave. That's what makes "invoking the kernel" identical to "writing some addresses"
(its control window) and makes `base`/buffer-address registers meaningful to the kernel's own
master ports. On F2 the host reaches the same map from the other side, through PCIe BARs
(Lab 9's register pokes), while the kernel reaches card DRAM locally — two masters, one map.

## Concepts

**`m_axi`: the kernel is the bus master.** The host only tells the kernel *where* the data is
(`offset=slave` puts the buffer addresses into AXI-Lite registers); the kernel fetches it,
turning `read_weights`' consecutive-address loop into the burst reads described above — 
everything Lab 5's DMA did by hand, plus the latency tolerance its exercise 2 asks for.

**`s_axilite`: a generated register map.** HLS creates the control registers and a C driver
header. After `package`, find `xllm_gemv_kernel_hw.h` under `build/hls/` and compare its offsets
with the hand-written register map in Lab 9's `llm_accel_axil.sv`. Same idea, generated.

**One pragma line in, a protocol engine out.** The INTERFACE pragmas don't rename ports; each
one makes csynth instantiate a complete AXI implementation around the datapath. In
`build/hls/hls/syn/verilog/` after csynth:

```
llm_gemv_kernel_control_s_axi.v     588 lines   the AXI-Lite slave: register file + decode
llm_gemv_kernel_gmem0_m_axi.v     2,443 lines   AXI4 read master: burst builder, ARLEN/4 KB
llm_gemv_kernel_gmem1_m_axi.v     3,916 lines     bookkeeping, outstanding-request tracking
```

~7,000 lines of generated Verilog for the bus machinery alone — Lab 9 does the `control_s_axi`
job by hand in a couple hundred readable lines. This is where the resource bill below comes
from: the same datapath as Lab 7, plus five-to-eight times its logic in interfaces and channels.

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

Measured with Vitis/Vivado 2025.2 on the KU5P at a 4 ns target (2026-11-21, `csynth` then `impl`):
**4,002 LUTs, 5,870 FFs, 9 DSPs, 12 RAMB18 (6 block RAM tiles), WNS +1.162 ns.** Lab 7's bare
datapath took 711 LUTs and 767 FFs, so the two AXI4 masters, the AXI-Lite slave and the DATAFLOW
channels cost five to eight times the logic of the arithmetic they wrap. Vitis `csim`, `cosim` and
`package` have not been run for this lab yet.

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
