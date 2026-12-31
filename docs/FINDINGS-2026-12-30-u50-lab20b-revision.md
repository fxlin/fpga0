# Lab 20b revision plan for the Alveo U50

**Keep the four packed compute units (CUs) as the baseline.** Reusing Xilinx Runtime (XRT)
runs already gets 5.44 trillion operations per second (TOPS) for W4A8 compute on the
362 MHz image. To raise end-to-end throughput, drain completed output tiles during compute.
For batches below 64 tokens, overlap weight loading with the diagonal swap. For more than
6 TOPS of measured compute, evaluate the pending hybrid image against a retimed four-CU build.

Scope is exact signed W4A8 with 128 weights per scale group, two operations per multiply
and accumulate (MAC), and the existing W8A8 mode. The [original results](FINDINGS-2026-12-30-u50-lab20b-multi-tops.md)
and [lab](../labs/lab20b_mxu_scale/README.md) describe the bitstream. All new board data
below are from **20b-2**, collected on 2026-12-30. The 20b-3 placement was still in progress.

## What changed on the existing image

On `akita-fpga-va`, I compared two 100-call runs per method, in reuse / fresh / fresh / reuse
order. Each run used the same seed, four CUs and `T × K × N_out = 68 × 1920 × 15360`.
The optional [benchmark flag](../labs/lab20b_mxu_scale/u50/bench_u50.py) binds the buffers
and scalars once per CU and command, starts all four runs, then waits for all four.

| Wall time metric | Fresh runs, TOPS | Reused runs, TOPS | Gain in mean rate |
|---|---:|---:|---:|
| Compute, `0x2` | 4.876, 4.884 | 5.463, 5.421 | +11.5% |
| Load, compute and store, `0x7` | 3.774, 3.775 | 4.136, 4.127 | +9.4% |

Both modes include host dispatch and weight reads from high bandwidth memory (HBM).
`0x2` keeps activations and outputs on chip. `0x7` includes their HBM transfers.
Both exclude packing, host-to-card copies and readback. The reuse case assumes fixed
arguments. Rebind when buffers or dimensions change. Against the earlier best 4.990 and
3.822 TOPS, the new means improve by 9.1% and 8.1%.

All full, split and post-reuse comparisons against the integer reference had zero mismatches.
Two additional 100-call reuse runs gave 2.616 / 2.265 TOPS at W4A8 `32 × 1920 × 15360`
and 2.602 / 1.960 at W8A8 `128 × 1024 × 4096` (compute / full).
These are short runs. The FPGA was already at 82–83 °C before runs. The previous
60-second figure of 4.773 TOPS remains the sustained baseline.

From the lab directory on the U50 host, run once with the flag and once without it.

```bash
source /opt/xilinx/xrt/setup.sh
python3 u50/bench_u50.py \
  --xclbin /data00/scratch/ido/u50_lab20b_N32_p1_cu4_f420/systolic_gemm_kernel.xclbin \
  --num-cu 4 --T 68 --K 1920 --N_out 15360 --G 128 --iters 100 --reuse-runs
```

## Where the time goes

A separate C++ XRT probe opened each CU exclusively, bound one run per CU, warmed up
and issued 40 calls per command on synthetic inputs. I read the [core](../labs/lab20b_mxu_scale/rtl/systolic_gemm_core.sv)
cycle counters after the last wait. These snapshots measure device timing. The Python runs
above establish numerical correctness. Use `0x64` for total cycles and `0x68` for compute
cycles. A store-only command leaves the prior compute count intact.

| Command at T=68 | CU 1 | CU 2 | CU 3 | CU 4 | Longest device time |
|---|---:|---:|---:|---:|---:|
| Load `0x1` | 8,874 | 8,902 | 9,083 | 8,945 | 25.1 µs |
| Compute `0x2` | 245,074 | 244,984 | 245,001 | 245,001 | 677.0 µs |
| Store `0x4` | 68,198 | 68,198 | 77,448 | 77,448 | 213.9 µs |
| Full `0x7` | 321,922 | 321,962 | 331,404 | 331,608 | 916.0 µs |

The ideal compute count is `60 × 60 × 68 = 244,800`. The slowest compute counter read
245,072, or 99.89% utilization. The gap to the reused wall time of ~737 µs is ~60 µs.
It includes launch skew, wait and scheduling costs. Dividing that gap by four does
not measure per-CU dispatch latency. Even eliminating it entirely caps this image at
5.931 TOPS. **The store costs over three times as much as that remaining gap.**

The minimum steady interval is **67 cycles** at N=32 with data available.
After a swap at cycle 0, the 33-cycle cooldown blocks the fill through cycle 33.
Cycle 34 fills the buffer, 35–66 shift 32 rows and 67 can swap again. Scale beats
can arrive during cooldown. With fixed K, output width and G, CU 1 recorded
241,378 / 241,379 / 241,382 / 245,072 compute cycles at T=64 / 66 / 67 / 68.
Simulation at T=66 also gave exactly 17,276 cycles for G=32, 64, 128 and 256.
The earlier T=66 comparison also changed K, output width and G.

## Revision order

### 1. Overlap stores for full commands

Keep the current on-chip accumulation and split commands. For `0x7`, tag each tile's
last K slice in the metadata queue, carry that tag through the read-modify-write
pipeline, and copy final 48-bit results into two alternating tile buffers. Sign-extend
to 64 bits in an independent writer. Reserve a free buffer before launching the last
slice and stall between tiles if necessary. Complete only after the final write response.
This avoids a third access to the two-port output memory.

At T=68 each buffer holds `68 × 64 × 6 = 26,112` bytes per CU. A tile completes
every 4,080 cycles, while the slower pair needs about 1,291 cycles per tile to store.
With perfect overlap except one tail tile, unchanged frequency and 60 µs of host time,
`4010.8 / (677 + 25 + 3.6 + 60) ≈ 5.24 TOPS`. This is an estimate.
Target **≥5.0 TOPS full** with the same shape. Check short K, buffer exhaustion,
stalled write responses, 4 KiB burst boundaries, final drain and split-mode readback.
Keep the serialized path for shapes larger than the buffers until chunking is supported.

### 2. Raise the four-CU clock and compare 20b-3

The four-CU routed timing summary at the requested 420 MHz shows four distinct paths
within 3 ps of the worst setup slack. Preserve packed arithmetic, multiplier registers and
the fabric activation hop. Address these paths together in a timing-only build before
combining it with the store change.

| Setup slack | Path | Proposed change |
|---|---|---|
| −0.378 ns | CU 1 state to HBM width converter write enable, 88% routing delay | Insert a registered AXI write interface with buffering for backpressure. Keep data, valid and last aligned. |
| −0.377 ns | Activation entry limit to CU 1 state enable | Register the final accepted activation write and transition one cycle later. |
| −0.376 ns | CU 2 and 3 weight queue read pointer to scale registers | Stage the scale data, beat index and valid together before updating shadow scales. |
| −0.375 ns | CU 1 UltraRAM read to accumulator DSP | Register the old value locally and delay product, address, accumulate flag and valid equally. Recheck read-after-write spacing. |

Source on the build host is `u50_lab20b_N32_p1_cu4_f420/_x/link/vivado/vpl/prj/prj.runs/impl_1/hw_bb_locked_timing_summary_routed.rpt`.
Compare routed clocks and counters at 390 and 405 MHz requests. A 405 MHz achieved
clock with 245,000 cycles and 60 µs overhead would give **6.03 TOPS compute**.
A sequencer that amortizes launches across real operations helps if the clock falls short.

For 20b-3 use the exact same benchmark with `--num-lut-cu 2` and its own image.
15,360 outputs divide into 48 tiles per CU at 320 aggregate lanes. Each packed CU
gets 3,072 outputs and each lookup table (LUT) CU gets 1,536. At T=68 the activation
and output depths are 4,080 and 3,264 entries, both within 4,096. Equal tile counts
assume equal cadence. Inspect the slowest CU, especially the unpipelined LUT multiply-add.

| Candidate | Assumed clock | Arithmetic peak | Modeled compute with host |
|---|---:|---:|---:|
| Four packed CUs | 390 MHz | 6.390 | 5.83 TOPS |
| Four packed CUs | 405 MHz | 6.636 | 6.03 TOPS |
| Four packed plus two LUT CUs | 290 MHz | 5.939 | 5.31 TOPS |
| Four packed plus two LUT CUs | 320 MHz | 6.554 | 5.79 TOPS |
| Four packed plus two LUT CUs | 350 MHz | 7.168 | 6.27 TOPS |

Model in µs is `4010.8032 / (cycles / MHz + overhead)`, with 245,000 / 196,040
cycles and 60 / 80 µs for four / six CUs respectively. Six-CU overhead is an assumption.
At 80 µs the hybrid needs about 299 MHz to beat 5.44 TOPS and 334 MHz to clear 6.
Another 20 µs raises the latter threshold to 345 MHz. Measure both modes, mismatches,
board power and sustained rate before selecting the winner. Repeat the 60-second soak
with cooling headroom and `--max-temp 88`. The old power and temperature readings
do not establish headroom for the hybrid.

If LUT arithmetic limits the hybrid, first try `PIPE_MREG=1` for the LUT instances
in [the builder](../labs/lab20b_mxu_scale/u50/build_u50_xclbin.sh). The unpacked LUT
branch already supports a product register. If placement or six-way dispatch dominates,
evaluate **four 32 × 80 packed CUs** instead. Forty physical columns give the same
10,240 MACs/cycle with an estimated `4 × (32 × 40 + 80 + 5) = 5,460` DSP slices
(91.7%). Check fit per die before linking. This requires rectangular skew and drain
logic, a 320-bit row gearbox (eight rows in five beats), three padded scale beats,
ten output beats per entry and corresponding W8, packer and host changes. The current
integer divisions and power-of-two shifts cannot encode that geometry.

### 3. Shorten the weight swap interval for small batches

The isolated [snapshot patch](../labs/lab20b_mxu_scale/experiments/snapshot.patch)
copies the shifting weights in rows 1–31 when row zero swaps in each column.
Later rows take their active weights from the copy as the diagonal swap arrives.
This frees the shift chain early. The one-cycle cooldown in the patch depends on
that copy and the existing control delays. It costs 7,936 extra register bits per CU
and adds a column capture signal driving 248 bits. Check fanout and timing after routing.

Verilator 5.054, one packed CU, K=512, 1,024 outputs, G=128, 256 tiles.
Numbers are compute cycles from `0x68`. In the split testbench `tot_cyc` counts
only the last store.

| T | Baseline | Snapshot | Speedup at equal clock |
|---:|---:|---:|---:|
| 16 | 17,226 | 9,129 | 1.89× |
| 32 | 17,242 | 9,145 | 1.89× |
| 36 | 17,246 | 9,341 | 1.85× |
| 48 | 17,258 | 12,413 | 1.39× |
| 64 | 17,274 | 16,509 | 1.05× |
| 68 | 17,533 | 17,533 | 1.00× |

At T=32 the prototype requires roughly 10.8 GB/s of weights per CU at 362 MHz.
With one idle cycle between beats inside a burst, cycles were 17,244 / 9,147.
With two idle cycles they were 17,261 / 12,728 (1.36×). W8A8 at T=32 and 512
outputs took 17,240 / 9,080 cycles without gaps. All 22 cases passed on both
designs at all three settings. Two testbench unused-bit warnings remained.
This simulation does not model actual HBM arbitration or prove timing closure.
Prioritize this variant for T≤48. At T=64 a 4.4% clock loss erases the benefit.

To reproduce, use a disposable copy of the repository with the Python environment active.
From `labs/lab20b_mxu_scale`, apply the [sweep patch](../labs/lab20b_mxu_scale/experiments/cadence.patch)
first. Record the logs before rebuilding with the snapshot patch.

```bash
patch -p1 < experiments/cadence.patch
SIM=verilator SRAM_DEPTH=4096 ./run_kernel_sim.sh > baseline.log
build/obj_tb/Vtb +gap=1 > baseline-gap1.log
build/obj_tb/Vtb +gap=2 > baseline-gap2.log

patch -p1 < experiments/snapshot.patch
SIM=verilator SRAM_DEPTH=4096 ./run_kernel_sim.sh > snapshot.log
build/obj_tb/Vtb +gap=1 > snapshot-gap1.log
build/obj_tb/Vtb +gap=2 > snapshot-gap2.log
```
