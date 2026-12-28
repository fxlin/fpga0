# Lab 5 · GEMV coprocessor (running a tiny LLM)

**Goal:** wrap Lab 3's GEMV engine into a host-driven **GEMV coprocessor** — weight memory,
autonomous DMA, command interface, result buffer, and cycle counter — and run every linear layer of
a real (tiny) language model through it bit for bit while the host CPU handles norms, RoPE,
attention, SiLU, and sampling.

## Overall design

```
            host (testbench, or a CPU + driver)             gemv_coprocessor.sv
 ┌───────────────────────────────────────────┐      ┌────────────────────────────────────────┐
 │ tinyllm.py: embed, RMSNorm, RoPE,         │ act  │ act buffer ──► GEMV engine ◄── DMA ◄── │
 │   attention + KV cache, softmax, SiLU,    │─────►│              (Lab 3)          weight   │
 │   residuals, argmax                       │ cmd  │                 │             memory   │
 │                                           │─────►│                 ▼             ("HBM",  │
 │ Accelerator.gemv(): write x, send command,│ y    │           result buffer      preloaded)│
 │   wait for done, read y                   │◄─────│                                        │
 └───────────────────────────────────────────┘      └────────────────────────────────────────┘
```

All quantized model weights reside in the accelerator's own memory (`wmem`), laid out sequentially
by `compile_model.py`. To execute one linear layer, the host:

1. Writes the quantized `int8` activation vector into the engine's activation buffer (`act_we`,
   `act_addr`, `act_wdata`).
2. Drives the 5-field command (`cmd_base`, `cmd_beats`, `cmd_rows`, `cmd_kb`, `cmd_gb`) and pulses
   `start` for one cycle — the accelerator captures those fields into internal flip-flops
   (`rd_ptr`, `beats_left`, `rows_left`, `kb_q`, `gb_q`) for the duration of the run.
3. Waits for `done` while the DMA streams weight beats autonomously from `wmem` into `u_gemv` and
   collects the `int48` row outputs into the result buffer (`obuf`), timing the run in
   `perf_cycles`.
4. Reads the `N` output rows back through `rd_addr`/`rd_data` (a registered 1-cycle read port) and
   applies the float scale on the host.

Every piece of this lab maps directly onto a real accelerator stack:

| Piece | File | Real-world equivalent |
|---|---|---|
| Float model + pluggable linear backend | [`tinyllm.py`](tinyllm.py) | Inference framework |
| Quantizer + weight layout + manifest | [`compile_model.py`](compile_model.py) | Compiler |
| `weights.hex` + `manifest.json` | `build/` | Weights in HBM + compiled program |
| Host sequence in [`tb/tb_llm.sv`](tb/tb_llm.sv) | — | Runtime / device driver |
| DMA + command regs + perf counter + `obuf` | [`rtl/gemv_coprocessor.sv`](rtl/gemv_coprocessor.sv) | Shell + control logic |
| GEMV engine | [`../lab3_gemv/rtl/gemv_w4a8.sv`](../lab3_gemv/rtl/gemv_w4a8.sv) | Compute core |

## The tiny LLM and pluggable backends

The model is Llama-shaped, just scaled down: 65-character vocabulary, `d_model = 64`, 2 layers,
4 heads (`head_dim = 16`), SwiGLU MLP with hidden size 192, RMSNorm, rotate-half RoPE, context
128 — **115,136 parameters** trained on Tiny Shakespeare (checkpoint checked in under `model/`).
As in production inference engines, QKV are fused into one `(192 × 64)` matrix and gate/up into
one `(384 × 64)` matrix to yield fewer, larger GEMVs. One decode step executes `2 × 4` layer GEMVs
plus `lm_head` = **9 GEMV calls, 110,656 `int4` weights, and 6,916 beats**.

**One model, several execution targets.** `TinyLLM.step()` is plain numpy code that delegates
every matrix multiply to `self.linear(name, x)`. Swapping backends — `FloatBackend`,
`GoldenW4A8Backend` (bit-exact integers, which also records traces), live simulated RTL in
`test_tinyllm.py`, and the real AWS F2 card in Lab 9 — leaves the model code untouched, making
every target directly comparable token by token.

**Judging quantization quality.** On held-out Shakespeare text, float32 achieves **2.020**
bits/char and W4A8 achieves **2.118** bits/char (~5% cross-entropy cost). Greedy samples diverge
after a few characters while remaining equally plausible; always evaluate number formats by
perplexity on held-out data, never by eyeballing one sample.

## Trace-driven verification vs. live co-simulation

Hardware teams rarely port a full ML framework into SystemVerilog. Instead, this lab uses
**trace-driven verification**:

1. Run the Python golden backend once and record every transaction crossing the SoC boundary into
   three hex files: commands (`calls.hex`), `int8` activations (`act.hex`), and exact `int48`
   results (`expected.hex`).
2. Replay that trace in a standard SV simulator: `tb_llm.sv` acts as the host CPU and driver,
   writing activations, issuing commands, polling `done`, reading back `obuf`, and comparing every
   output with `!==`.

Because all 98,691 outputs across 603 consecutive GEMV calls (67 decode steps) match bit for bit,
the hardware is proven to reproduce the exact same generated tokens. Maintaining **0 mismatches**
on this trace is the repo's regression contract for any engine change.

As a complement, `test_tinyllm.py` demonstrates **live co-simulation** (cocotb + Verilator):
Python runs the model in the loop, calling the simulated RTL live on every `linear()`. Lab 9 uses
this exact pattern to verify its Python host driver before touching AWS hardware.

## The coprocessor boundary lesson

Measuring the SoC cycle breakdown exposes the central architectural lesson of LLM accelerators:

- **The compute engine is 99.2% efficient:** 6,970 cycles to stream 6,916 beats (only ~6 cycles of
  pipeline drain per GEMV).
- **The system is only 81.2% efficient** (`6,916 / 8,513`): reading 1,473 output rows back to the
  host per token costs more than a fifth of the weight-streaming time, even over an idealized
  single-cycle bus.

On a real PCIe card each round trip costs microseconds rather than clock cycles (Lab 9 measures a
275× slowdown from this boundary). Production FPGA LLM engines (such as FlightLLM's
*always-on-chip decode*) therefore keep activations, RMSNorm, attention, SiLU, and residuals on
chip so only one token ID crosses back to the host per step.

**Beat-packing overhead.** Each 80-bit beat carries a 16-bit scale field even though only the last
beat of a group uses it, so 54.0 KiB of `int4` weight payload occupies 67.5 KiB on the wire (25%
overhead). Production formats pack scales densely (for example, GGUF `Q4_0` packs 32 weights + one
`fp16` scale into 18 bytes = 4.5 bits/weight).

## Code map

| File | Role |
|---|---|
| [`rtl/gemv_coprocessor.sv`](rtl/gemv_coprocessor.sv) | GEMV coprocessor wrapper: weight memory, DMA, command/status regs, `perf_cycles`, `obuf`, and `u_gemv` |
| [`tinyllm.py`](tinyllm.py) | Tiny Llama model in numpy with pluggable `FloatBackend` / `GoldenW4A8Backend` |
| [`compile_model.py`](compile_model.py) | Quantizes checkpoint weights into `build/weights.hex` and `build/manifest.json` |
| [`make_trace.py`](make_trace.py) | Runs golden generation and records `calls.hex`, `act.hex`, `expected.hex` |
| [`tb/tb_llm.sv`](tb/tb_llm.sv) | Trace-replaying SV testbench (acts as host CPU + driver) |
| [`test_tinyllm.py`](test_tinyllm.py) | Optional cocotb live co-simulation with Python model in the loop |
| [`train_tiny_llm.py`](train_tiny_llm.py) | Optional JAX training script that produced the `model/` checkpoint |

---

## How to run

```bash
python3 tinyllm.py                            # numpy only: float vs W4A8 text + held-out bits/char
./run_sim.sh                                  # compile model, record trace, replay 603 calls in xsim
PROMPT="JULIET:\n" N_NEW=100 ./run_sim.sh     # replay a different prompt and generation length
python3 test_tinyllm.py                       # optional cocotb + Verilator live co-simulation (~5 s)
```

There is no `run_impl.sh` in this lab: `gemv_coprocessor.sv` models HBM as an asynchronously read
`$readmemh` array (`parameter string` also keeps it out of Yosys). Lab 9's `llm_accel_axil.sv`,
with host-loaded weight BRAM and registered reads, is the designed-for-synthesis version.

## Results

Expected trace-replay output (`./run_sim.sh`):

```text
golden W4A8 text: 'ROMEO:\nWhy, then the pardon the strangled and the strains,\nAnd then'
trace: 603 GEMV calls, 3484 activation words, 98691 outputs
603 GEMV calls (67 decode steps) replayed, 0 result mismatches
weight beats / token  : 6916
engine cycles / token : 6970  (engine busy 99.2% streaming weights)
total cycles / token  : 8513  (incl. host-side activation writes and result reads)
TEST PASSED
```

Per-token cycle overhead outside weight streaming (`8,513 − 6,970 = 1,543` cycles):

| Overhead per token | Cycles |
|---|---:|
| Reading results back to host (`704` rows × 2 layers + `65` logits) | 1,473 |
| Writing activation vectors (`K/P` words per GEMV) | 52 |
| Command issue + `done` detection (`9` calls × 2) | 18 |

- **Model quality (`python3 tinyllm.py`):** float32 **2.020** bits/char vs. W4A8 **2.118** bits/char.
- **One-off synthesis check** (Vivado 2025.2, KU5P, 4.0 ns): 793 LUTs, 552 FFs, 21 RAMB36, 1 DSP,
  WNS +1.004 ns (Vivado rescues the async read by absorbing `rd_ptr` as the BRAM address register).
