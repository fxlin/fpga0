# Lab 3 · W4A8 GEMV engine: the decode workhorse

**Goal:** build the module that does ~all the work of LLM decode at batch 1: multiply a
quantized weight matrix, streamed from memory, by an activation vector held on chip.

```
y[n] = Σ_g  m[n,g] · ( Σ_{k∈g} q[n,k] · x[k] )        q: int4   x: int8   m: uint16 group scale
```
fxl: each element in output y - sum over weight groups

## Run

```bash
./run_sim.sh                  # generates golden vectors (numpy), then simulates REG_PROD=1
REG_PROD=0 ./run_sim.sh       # the variant without the product register: same results
./run_impl.sh                 # Vivado OOC implementation at 250 MHz (P=16, REG_PROD=1)
```

```
test  0: N= 35 K=192 G=64   W4A8 rel. error vs float = 12.51%     <- from gen_vectors.py
...
test 12: N=256 K=256 G=32   4096 beats in  4101 cycles  bit-exact  <- from the testbench
REG_PROD=1 throughput: 4096 beats in 4101 cycles = 99.9% of peak
TEST PASSED
```

## Read, in this order

1. [`../../common/quant.py`](../../common/quant.py): the **numerics contract**. The docstring
   at the top is the whole spec: how float weights become `(q, m, S)`, how activations become
   `(xq, sx)`, and the exact integer formula the hardware computes. `gemv_w4a8_golden` is the
   bit-exact reference.
2. [`rtl/gemv_w4a8.sv`](rtl/gemv_w4a8.sv): the engine.
3. [`gen_vectors.py`](gen_vectors.py) and [`tb/tb_gemv.sv`](tb/tb_gemv.sv): Python writes the
   inputs and expected outputs as `.hex` files; the SystemVerilog testbench `$readmemh`s them,
   plays them through the engine with random stalls, and compares bit for bit. This "golden
   vectors" style works in every simulator and keeps the testbench free of model math.

## The design

```
                      act_we/addr/data (host writes x once per GEMV)
                                   │
                                   ▼
                          ┌──────────────────┐
 w_data (16×int4) ──►S1──►│ act buffer x[kb] │──► P int4×int8 ──►[M]──► adder ──►S2──► group  ──►S3──► ×scale ──►S4──► row  ──►S5──► y (int48)
 w_scale (on last         └──────────────────┘     multipliers           tree             psum                (DSP)            acc
 beat of each group)
```

- **What a beat is here.** One valid/ready transfer of the weight stream, 80 bits on the wire:
  16 int4 weights (lane 0 in the LSBs) plus a 16-bit scale-mantissa field that is meaningful
  only on a group's last beat. A row of K=256 weights is kb = K/P = 16 beats.
- **Weights stream, activations stay.** Each weight is used once per token, so it's streamed
  (from HBM in a real system). The activation vector is reused by every row, so it's written
  once into a small on-chip RAM (`act_mem`: K/P words of 8P bits) and read every cycle.
- **Position counters, not addresses.** The engine doesn't receive "row n, column k" with
  each beat. It counts beats (`kb_cnt`, `gb_cnt`) and derives "last beat of a group" and "last
  beat of a row". The stream is just bits; structure comes from configuration (`cfg_kb`,
  `cfg_gb`). That's how real DMA-fed engines work, and why the host must send exactly
  `rows × K/P` beats.
- **Two-level accumulation.** Integer partial sums per group of G weights (24 bits), then one
  multiply by the group's scale (24 × 17 bits, a single DSP), then a 48-bit row accumulator.
  The scale multiply happens once per G/P beats, not once per weight. That's why group-wise
  quantization is cheap in hardware.
- **Flags travel with data.** `glast`/`rlast` ride down the pipeline next to the values they
  describe, so stalls can't separate them.
- **Same flow control as Lab 2**: global stall when the output is blocked.

## Reading the RTL: questions that come up

**Is this a big FSM?** No. There is no `state` register and no `case`. The module is a RAM
(`act_mem`), two counters (`kb_cnt`, `gb_cnt`) and a pipeline. The counters produce `in_glast`
and `in_rlast`; from there the flags are copied stage to stage with the data, so each stage only
looks at the flags that arrive with its own beat. Several beats are in flight at once, which is
why a central FSM would be the harder design.

**What is each `always_ff` block?** One pipeline stage's set of registers
([docs/01](../../docs/01-systemverilog-crash-course.md#three-ways-to-describe-logic) explains the
keyword). S1 holds `s1_valid`, `s1_w`, `s1_x`, `s1_scale`, `s1_glast`, `s1_rlast`: 211 flip-flops at P=16, all
describing the same beat. The combinational logic between two blocks is the work done in one
cycle, and the slowest such gap sets Fmax (Lab 6). Every block has the same shape: clear the
valid bit on `rst || clear`, otherwise on `advance` take the previous stage's values and do one
step of math.

**The activation port: "memory-mapped write, no handshake".** `act_we`, `act_addr` and
`act_wdata` are a RAM write port. `act_addr` is one address `$clog2(MAX_KB)` bits wide (4 bits for
16 words), not a list; it takes a different value on each cycle of the load. A write happens only
on edges where `act_we` is 1, and there is no `ready`: a RAM can always accept a write. The cost
is that nothing stops the host from overwriting `x` while a GEMV is reading it, so the rule is
"write all of `x`, then stream weights".

**How often is `act_mem` written and read?** Written once per GEMV call: K/P words, one per cycle
(16 cycles for K=256). Read on every accepted weight beat, at address `kb_cnt`: the beat at
position `kb` in a row carries columns `P·kb` to `P·kb + P−1` and needs exactly word `kb` of `x`.
`kb_cnt` wraps at the end of each row, so a 256×256 GEMV writes `x` in 16 cycles and then reads
all of it 256 times over 4,096 beats. That reuse is why `x` sits in on-chip RAM while the weights,
each used once, are streamed.

**Where is `S`?** Not in the hardware. Each group's float scale `s` is split as
`s ≈ m × S / 2^15`, with `S = max(s)` over the tensor and `m` a uint16. `S` is the same for every
group, so it factors out of the row sum: the engine multiplies by the integer `m` and outputs
`y_int`, and the host multiplies once per output by `S × sx / 2^15` (`dequant_output` in
`quant.py`). The engine has no port for `S` or `sx`.

## Things to notice in the results

**What it costs in Vivado.** `./run_impl.sh` on the KU5P at a 4 ns target (Vivado 2025.2, P=16,
REG_PROD=1): **724 LUTs, 528 FFs, 1 DSP48E2, WNS +0.876 ns** (Fmax est. 320 MHz), so the engine
meets F2's 250 MHz clock with margin. The one DSP is the group-scale multiply and row accumulator
(S4–S5). The 16 int4×int8 lane multipliers are LUTs: Vivado does not spend a 27×18 DSP on a
4×8 product, and the `use_dsp = "no"` attribute on `prod` makes that explicit (without it the
adder tree degrades into a chain; Lab 6 has the numbers).

**Bit-exact, not "close".** 12 random shapes, random group sizes, random input bubbles and
output backpressure: every output integer equals numpy's. Then *separately* we measure
quantization error vs float math (~9-14% here). Keep those two questions apart: "is the
hardware right?" (must be exactly yes) and "is the number format good enough?" (a modeling
question you answer in Python, before writing RTL).

**Why ~10% error?** Random Gaussian weights with 4-bit symmetric absmax quantization: step size ≈
max/7 ≈ 0.3σ, rounding noise ≈ step/√12 ≈ 0.09σ. Group size 16 → ~8.5%, 64 → ~10.7% (measured on
large matrices). Real LLM weights behave similarly, which is why methods like AWQ/GPTQ exist,
and why Lab 5 measures *model-level* quality (bits/char) rather than per-matrix error.

**99.9% of peak.** 4096 beats in 4101 cycles: one beat per cycle, plus a few cycles for the
pipeline to drain after the last beat. This is the number that matters: in a bandwidth-bound workload, the engine's job is to
never let the memory stream wait.

**2.4 GB/s.** P=16 int4 lanes = 8 bytes/cycle × 300 MHz. To swallow an AMD Alveo V80's 820 GB/s
of HBM you'd need P ≈ 5,500 lanes (2,733 bytes/cycle). For the VU47P in AWS F2 (16 GiB HBM, up to
460 GiB/s), P ≈ 3,300. See [docs/02](../../docs/02-llm-on-fpga-math.md).

## Exercises

1. **Accumulator width.** Set `ACC_W = 32`. Build `q`, `m`, `xq` by hand (the quantizer never
   produces -8 or -128, it's symmetric) with all weights = -8, activations = -128, scales =
   32768, K = 256, and confirm the golden model and RTL now disagree. What's the smallest safe
   `ACC_W` for K ≤ 256, G = 32? (Work it out in powers of two first.)
2. **INT8 weight mode** (for attention): in decode, attention scores are `K_cache · q`, also a
   GEMV, but over int8 KV-cache entries instead of int4 weights. Add a `cfg_w8` mode where each
   beat carries P/2 int8 weights. Reuse the adder tree.
3. **Double-buffer the activations.** Add a second `act_mem` bank so the host can load GEMV
   i+1's vector while GEMV i streams. Lab 5 measures how much this would save.
4. **Asymmetric quantization.** Add a per-group zero-point: `Σ (q - z)·x = Σ q·x - z·Σx`.
   Notice the second term only needs Σx per group, computed once per activation vector.
5. **Bigger P.** Change `P` to 32 in `gen_vectors.py` and run again. What breaks (hint: group
   sizes, and `G % P == 0`), and why does the engine itself not care? Then `P=32 ./run_impl.sh`:
   how do DSPs, LUTs and Fmax change? (Measured: 1,370 LUTs, 913 FFs, 1 DSP, WNS +0.486 ns.)
