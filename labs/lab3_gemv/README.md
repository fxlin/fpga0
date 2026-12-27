# Lab 3 · W4A8 GEMV engine: the decode workhorse

**Goal:** turn Lab 2's streaming dot product into the core compute engine for batch-1 LLM decode:
multiply a group-quantized `int4` weight matrix, streamed from memory, by an `int8` activation
vector held on chip.

```text
y[n] = Σ_g  m[n,g] · ( Σ_{k∈g} q[n,k] · x[k] )       q: int4   x: int8   m: uint16 group scale
```

## Overall design

```
                      act_we/addr/wdata (host writes x once per GEMV)
                                    │
                                    ▼
                           ┌──────────────────┐
 w_data (16×int4) ──► S1 ─►│ act buffer x[kb] │─► P int4×int8 ─►[M]─► adder ─► S2 ─► group ─► S3 ─► ×scale ─► S4 ─► row ─► S5 ─► y (int48)
 w_scale (on last          └──────────────────┘   multipliers         tree           psum           (DSP)           acc
 beat of group)
```

One **beat** on the weight stream is 80 bits wide at `P=16`: 16 packed `int4` weights (lane 0 in
the LSBs) plus a 16-bit group scale mantissa `w_scale` that is meaningful on the final beat of each
group. A matrix row of `K=256` weights spans `cfg_kb = K/P = 16` beats, divided into scale groups
of `cfg_gb = G/P` beats.

The datapath has 5 pipeline stages (6 when `REG_PROD=1` inserts the optional product register `[M]`
between the multipliers and the adder tree, analyzed in Lab 6) and uses the same global-stall
`valid`/`ready` flow control as Lab 2.

## The W4A8 numerics contract

[`common/quant.py`](../../common/quant.py) defines the single bit-exact contract shared by RTL,
HLS, and host software:

- **Weights (`int4`, group size `G=32` along `K`):** each group's floating-point scale `s` is split
  into a per-tensor float `S = max(s)` and a per-group `uint16` mantissa
  `m = round(s / S · 2^15)` (`SCALE_SHIFT = 15`).
- **Activations (`int8`):** one floating-point scale `sx` per vector.
- **No floating point in hardware:** because `S` and `sx` are constant across all groups of a
  tensor, they factor out of the row sum. The engine computes the exact integer `y_int` (48-bit
  signed), and the host multiplies once per output row by `S · sx / 2^15` (`dequant_output`). The
  hardware has no port for `S` or `sx`.

## Streaming dataflow without a central FSM

- **Weights stream, activations stay.** At batch 1, each weight is read once per token and
  discarded, so weights stream continuously through `w_data`. The activation vector `x` is reused
  by every matrix row, so the host loads it once into a small on-chip RAM (`act_mem`: `MAX_KB`
  words of `8P` bits) via a simple memory-mapped write port (`act_we`, `act_addr`, `act_wdata` —
  no handshake, because a RAM can always accept a write; the contract is "load all of `x`, then
  stream weights"). For a `256 × 256` GEMV, `act_mem` is written in 16 cycles and read 256 times
  across 4,096 beats.
- **Position counters and traveling flags (no central FSM).** There is no `state` register and no
  `case` statement. Two counters (`kb_cnt` within a row, `gb_cnt` within a group) derive `in_glast`
  and `in_rlast` on each accepted beat and address `act_mem[kb_cnt]`. From `S1` onward, those flags
  ride down the pipeline next to the data they describe (`s1_glast`, `m_glast`, `s2_glast`, …), so
  each `always_ff` stage acts purely on the beat arriving at its input — even with several beats in
  flight and arbitrary stalls.
- **Two-level accumulation.** Lane products (`int4 × int8`, 12 bits) sum through the balanced adder
  tree (`12 + log2 P` bits) into a 24-bit integer group partial sum (`S3`). Only when a group
  completes (`s2_glast`) does `S4` multiply that 24-bit sum by the 17-bit signed-extended `uint16`
  scale (a single `DSP48E2` multiply) and accumulate it into the 48-bit row accumulator (`S5`).
  Amortizing the scale multiply over `G/P` beats is why group-wise quantization is nearly free in
  hardware.

## Hardware correctness, quantization error, and bandwidth

- **Bit-exact vs. accurate enough.** Hardware verification compares the RTL's 48-bit integers
  against `gemv_w4a8_golden` bit for bit (0 mismatches across random shapes, group sizes, and
  stalls). Quantization error vs. float32 (~9–14% relative error on Gaussian weights with symmetric
  4-bit absmax: step $\approx \max/7 \approx 0.3\sigma$, rounding noise $\approx 0.09\sigma$) is a
  separate modeling question evaluated at the model level in Lab 5.
- **Golden-vector testbenches.** `gen_vectors.py` writes stimulus and expected integer outputs as
  `.hex` files; `tb_gemv.sv` loads them with `$readmemh` and checks bit-exactness under random
  stalls — keeping model math out of SystemVerilog while working in every simulator.
- **Bandwidth view.** At `P=16` int4 lanes and 300 MHz, the engine consumes `8 B/cycle × 300 MHz =
  2.4 GB/s`. Keeping up with a datacenter FPGA's HBM (460 GiB/s on AWS F2's VU47P; 820 GB/s on
  Alveo V80) scales $P$ into the thousands (see [docs/03-llm-on-fpga-math.md](../../docs/03-llm-on-fpga-math.md)).

## Code map

| File | Role |
|---|---|
| [`../../common/quant.py`](../../common/quant.py) | W4A8 numerics contract and bit-exact numpy reference (`gemv_w4a8_golden`) |
| [`rtl/gemv_w4a8.sv`](rtl/gemv_w4a8.sv) | W4A8 streaming GEMV engine (`act_mem`, counters, 5/6-stage pipeline) |
| [`gen_vectors.py`](gen_vectors.py) | Deterministic golden-vector generator (`.hex` stimulus and expected outputs) |
| [`tb/tb_gemv.sv`](tb/tb_gemv.sv) | SystemVerilog testbench replaying 12 random shapes + `256×256` peak throughput check |
| [`test_gemv.py`](test_gemv.py) | Optional cocotb (Python/numpy) mirror of the testbench |

---

## How to run

```bash
./run_sim.sh                  # generates golden vectors, simulates REG_PROD=1
REG_PROD=0 ./run_sim.sh       # variant without the product register: identical bit-exact results
./run_impl.sh                 # Vivado OOC implementation at 250 MHz (P=16, REG_PROD=1)
P=32 ./run_impl.sh            # wider 32-lane synthesis + P&R
pytest labs/lab3_gemv         # optional cocotb test (from repo root)
```

## Results

Expected simulation output:

```text
test  0: N= 35 K=192 G=64   W4A8 rel. error vs float = 12.51%
...
test 12: N=256 K=256 G=32   4096 beats in  4101 cycles  bit-exact
REG_PROD=1 throughput: 4096 beats in 4101 cycles = 99.9% of peak
TEST PASSED
```

4,096 beats finish in 4,101 cycles (1 beat/cycle plus 5 cycles of pipeline drain): in a
bandwidth-bound workload, the engine never lets the weight stream wait.

Measured out-of-context implementation on the KU5P at a 4.0 ns / 250 MHz target (Vivado 2025.2,
`REG_PROD=1`):

| Lanes (`P`) | LUT | FF | DSP48E2 | WNS | Fmax est. |
|---:|---:|---:|---:|---:|---:|
| 16 | 724 | 528 | 1 | +0.876 ns | 320 MHz |
| 32 | 1,370 | 913 | 1 | +0.486 ns | 285 MHz |

The single `DSP48E2` is the `24 × 17` group-scale multiply and 48-bit row accumulator (`S4`–`S5`).
All `P` `int4 × int8` lane multipliers live in LUTs (`(* use_dsp = "no" *)` keeps the adder tree
balanced; Lab 6 measures what happens without it).
