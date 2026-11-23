# Lab 5 · A tiny LLM on your accelerator

**Goal:** put everything together into the architecture from the original question, the
"whole-model decode engine" coprocessor, and run a real (tiny) language model on it. Every
linear layer of every decode step executes on the RTL in simulation and is checked bit for bit.

## Run

```bash
python3 tinyllm.py        # numpy only: float vs W4A8 text, plus a quality check (bits/char)
./run_sim.sh              # record the trace (make_trace.py), replay it through llm_accel in xsim
```

`make_trace.py` compiles the model, generates 60 characters after `"ROMEO:\n"` with the bit-exact
golden backend, and records every accelerator call. The testbench then plays the host:

```
golden W4A8 text: 'ROMEO:\nWhy, then the pardon the strangled and the strains,\nAnd then'
trace: 603 GEMV calls, 3484 activation words, 98691 outputs
603 GEMV calls (67 decode steps) replayed, 0 result mismatches
weight beats / token  : 6916
engine cycles / token : 6970  (engine busy 99.2% streaming weights)
total cycles / token  : 8513  (incl. host-side activation writes and result reads)
TEST PASSED
```

Change the text with `PROMPT="JULIET:\n" N_NEW=100 ./run_sim.sh`.

There's no `run_impl.sh` in this lab: `llm_accel.sv` preloads its weight memory with `$readmemh`
and reads it asynchronously — a simulation model of HBM. It *does* synthesize, measured once
(KU5P, Vivado 2025.2, 4.0 ns): 793 LUT, 552 FF, 21 RAMB36, 1 DSP, WNS +1.004 ns. Vivado rescues
the asynchronous read by absorbing the `rd_ptr` register as the block RAMs' address register —
but that rests on an optimizer pattern-match, and `parameter string` keeps the file out of
Yosys. Lab 9's `llm_accel_axil.sv`, with its explicitly registered read, is the
designed-for-synthesis version.

**Trace-driven verification.** The model's control flow lives in Python, but the hardware is
checked in a plain SystemVerilog simulator: run the software model once, record every input
*and* expected output at the hardware boundary, replay. The trace is three hex files per call:
the 5-field command (`calls.hex`), the int8 activations (`act.hex`), and the exact int48 results
(`expected.hex`). [`tb/tb_llm.sv`](tb/tb_llm.sv) then *is* the host CPU + driver — its one
`initial` loop does, per recorded call, exactly what a driver would: write the activation words,
load the command registers and pulse `start`, spin on `done`, read every result row back
(address one edge, data the next — the registered read port) and `!==`-compare it against the
recorded result. The DUT is touched only through its SoC-boundary ports. So what's proven here
is not "the engine multiplies correctly" — Lab 3 did that — but that the *whole accelerator,
driven the way a host drives it*, reproduces the model bit for bit across 603 consecutive calls:
since all 98,691 outputs match, the hardware would have produced exactly the same tokens. Teams
verify accelerators against huge software models this way all the time, and this replay staying
at **0 mismatches** is this repo's regression contract for any change to the engine.

**Live co-simulation (optional, open-source).** [`test_tinyllm.py`](test_tinyllm.py) does the
same thing with the model *in the loop*: cocotb runs the Python model, and each `linear()` call
drives the RTL and waits for it (`python3 test_tinyllm.py`, Verilator + cocotb, ~5 s). Lab 9
uses the same technique to verify the host driver that later runs on F2.

## The system

```
            host (testbench, or a CPU + driver)                 llm_accel.sv
 ┌───────────────────────────────────────────┐      ┌────────────────────────────────────────┐
 │ tinyllm.py: embed, RMSNorm, RoPE,         │ act  │ act buffer ──► GEMV engine ◄── DMA ◄── │
 │   attention + KV cache, softmax, SiLU,    │─────►│              (Lab 3)          weight   │
 │   residuals, argmax                       │ cmd  │                 │             memory   │
 │                                           │─────►│                 ▼             ("HBM",  │
 │ Accelerator.gemv(): write x, send command,│ y    │           result buffer      preloaded)│
 │   wait for done, read y                   │◄─────│                                        │
 └───────────────────────────────────────────┘      └────────────────────────────────────────┘
```

| Piece | File | Real-world equivalent |
|---|---|---|
| Model (float reference + pluggable linear backend) | [`tinyllm.py`](tinyllm.py) | the inference framework |
| Quantize + lay out weights + emit a manifest | [`compile_model.py`](compile_model.py) | the compiler |
| `weights.hex` | `build/` | weights in HBM, laid out for the DMA |
| `manifest.json` (base address, beats, shape per layer) | `build/` | the compiled "program" |
| host sequence in [`tb/tb_llm.sv`](tb/tb_llm.sv) (or `Accelerator` in `test_tinyllm.py`) | | runtime / driver |
| DMA + command regs + perf counter + result buffer | [`rtl/llm_accel.sv`](rtl/llm_accel.sv) | the shell + control logic |
| GEMV engine | [`../lab3_gemv/rtl/gemv_w4a8.sv`](../lab3_gemv/rtl/gemv_w4a8.sv) | the compute core |

## The model

Llama-shaped, just tiny: 65-character vocabulary, d_model 64, 2 layers, 4 heads (head dim 16),
SwiGLU MLP with hidden size 192, RMSNorm, rotate-half RoPE, context 128. **115,136 parameters**,
trained on Tiny Shakespeare with [`train_tiny_llm.py`](train_tiny_llm.py) (JAX, CPU, 4000 steps,
~7 minutes on 2 cores). The checkpoint is in `model/`; retraining is optional (`pip install jax`).

QKV are fused into one `(192 × 64)` matrix and gate/up into one `(384 × 64)`, as production
engines do: fewer, bigger GEMVs per layer. Per token: 2 × 4 GEMVs + `lm_head` = **9 GEMV calls,
110,656 int4 weights, 6,916 beats** (a beat is Lab 3's 80-bit stream word: 16 int4 weights +
the 16-bit scale field).

**Quality check** (`python tinyllm.py`, held-out text): float32 **2.020** bits/char, W4A8 **2.118**.
Quantization costs ~5% in cross-entropy, and greedy decoding diverges after a few characters
(see the outputs above). Both texts are equally plausible; that's normal. Judge a number format
by perplexity on held-out data, never by eyeballing samples.

## One model, several execution targets

`TinyLLM.step()` is ordinary numpy code that calls `self.linear(name, x)` for every matrix
multiply. Backends plug in there: `FloatBackend`, `GoldenW4A8Backend` (bit-exact integers, which
also records the trace), the live RTL in `test_tinyllm.py`, and in Lab 9 the real FPGA over PCIe.
The model code never changes; only the backend does. That split is what makes trace replay, live
co-simulation and hardware bring-up all comparable token by token.

## Reading the numbers: the lesson of this lab

**The engine is 99.2% efficient.** 6,970 cycles to stream 6,916 beats: 9 GEMVs × ~6 cycles of
pipeline drain is all the overhead. On its own, the Lab 3 datapath is doing its job.

**But the system is only 81% efficient** (6,916 / 8,513). Where do the other 1,543 cycles per
token go?

| Overhead per token | Cycles |
|---|---|
| Reading results back to the host (704 rows × 2 layers + 65 logits) | 1,473 |
| Writing activation vectors (K/P words per GEMV) | 52 |
| Command issue + done detection (9 calls × 2) | 18 |

Reading results costs more than a fifth of the weight streaming. On a real card each of those
round trips also crosses PCIe (microseconds each, not cycles), which makes it far worse; Lab 9
measures exactly that on F2. That's why
serious FPGA LLM engines (e.g. FlightLLM's "always-on-chip decode") keep activations, norms,
attention and residuals **on chip**: the only thing leaving the chip per token should be one
token id. Exercises 3–5 walk toward that.

**Bandwidth view.** 54.0 KiB of int4 weights per token. At 300 MHz with P=16 the engine
consumes 2.4 GB/s, so 43K tok/s if it never waited. Our beat format also carries a 16-bit scale
field on *every* beat (used only on the last beat of each group), so the wire carries 67.5 KiB:
25% waste. A real format packs scales densely (GGUF Q4_0 stores 32 weights + one fp16 scale in
18 bytes = 4.5 bits/weight).

## Exercises

1. **Wider engine.** Set `P = 32` in `compile_model.py` (the testbench picks it up from the
   generated `params.svh`). Cycles per token should roughly halve. What constrains P from above? (Hint: K/P, the activation buffer
   width, and Lab 6.)
2. **Realistic memory.** HBM isn't a zero-latency array. Make the DMA issue read requests that
   return data N cycles later (a shift register of in-flight requests), and only allow M
   outstanding. Measure efficiency vs N and M. This is the core of real HBM/AXI DMA design.
3. **Results stay on chip.** Add a mode where `y` is requantized to int8 in hardware (you need
   a max-abs reduction, then a scale; think about which GEMV outputs need which treatment) and
   written straight into the activation buffer for the next GEMV. Measure total cycles/token.
4. **SiLU on chip.** Use Lab 4's ROM so the host never sees the gate/up output: the engine
   computes `silu(g) * u` and feeds `w_down` directly.
5. **Attention on the engine.** With Lab 3 exercise 2 (int8 weight mode), the K cache becomes
   a "weight matrix" and `scores = K · q` is one more GEMV. Same for `V^T · p`.
6. **Batch 2.** Two sequences share each weight beat: two activation buffers, two adder trees,
   one weight stream. Tokens/s doubles with the *same* memory bandwidth. This is the reason
   GPUs batch, and why batch-1 decode is the FPGA's home turf.
