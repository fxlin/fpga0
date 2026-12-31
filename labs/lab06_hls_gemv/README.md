# Lab 06 · The GEMV engine in Vitis HLS

**Goal:** rebuild Lab 3's W4A8 GEMV engine in ~50 lines of Vitis HLS C++ — identical numerics,
identical 80-bit beat format, identical golden vectors — to learn how RTL structures map onto HLS
pragmas and compare generated hardware against hand-written RTL on equal terms.

## Overall design

`gemv_w4a8_hls` implements the exact same streaming computation as Lab 3's `gemv_w4a8.sv` in a
single function. Every hand-written RTL concept has a direct HLS counterpart:

| Lab 3 RTL (`gemv_w4a8.sv`) | Lab 6 HLS (`gemv_hls.cpp`) | What HLS builds |
|---|---|---|
| Pipeline stages `S1`–`S5`, 1 beat/cycle | `#pragma HLS PIPELINE II=1` on `BEATS` loop | Auto-scheduled pipeline stages (csynth picks the depth) |
| `P` multipliers + balanced adder tree | `for (p = 0; p < P; p++)` + `#pragma HLS UNROLL` | `P` parallel multipliers + reduction tree |
| `w_valid`/`w_ready`, `y_valid`/`y_ready` | `hls::stream` + `INTERFACE mode=axis` | AXI4-Stream (`TDATA`/`TVALID`/`TREADY`) |
| `act_mem` RAM read port | `act[MAX_K_BEATS]` + `INTERFACE mode=ap_memory` | Synchronous RAM port (`addr`/`ce`/`q`) |
| `k_beat_cnt`, `g_beat_cnt` counters | `b`, `g` loop variables | Flat beat-by-beat position tracking |
| `cfg_k_beats`, `cfg_g_beats` inputs | Scalar arguments (`INTERFACE mode=ap_none`) | Plain input wires held stable during a call |
| `start`/`busy`/`done` control | `INTERFACE mode=ap_ctrl_hs port=return` | Block-level `ap_start`/`ap_done`/`ap_idle`/`ap_ready` |

The `#pragma HLS INTERFACE` lines define the module's pins and bus protocols; the loop body defines
the datapath.

## The three HLS stages: what actually executes

`csim → csynth → cosim` is a speed-versus-fidelity ladder, and what a pass proves depends on which
stage ran:

- **`csim` — no RTL exists.** The C++ is compiled natively on the host CPU. `hls::stream` is an
  ordinary software queue, `ap_int<24>` is a C++ class that models exact 24-bit wraparound, and
  every `#pragma HLS` is ignored (which is why `run_csim_gcc.sh` runs with plain `g++` and AMD's
  open-source `ap_int` headers). Passing `csim` proves the algorithm and fixed-point bit widths,
  and nothing temporal (no clock cycles, no II, no backpressure).
- **`csynth` — RTL is generated, nothing executes.** This is the actual compiler step: C++ →
  Verilog, applying `UNROLL`, `PIPELINE`, and `INTERFACE` pragmas to produce synthesizable RTL plus
  estimated latency, initiation interval, and resource reports.
- **`cosim` — the generated RTL executes in `xsim`.** Only the top function becomes RTL; `main()`
  in the testbench keeps running natively in C++. Vitis auto-generates transactors that translate
  each C++ function call into cycle-level pin traffic (`TVALID`/`TDATA`, `ap_start`) and capture
  the RTL outputs back for checking. Reusing one C++ testbench for both `csim` and `cosim` is a
  major productivity win — with the caveat that Vitis's transactors control pacing, so adversarial
  stall torture (like Lab 2's randomized `VALID_PCT`/`READY_PCT`) remains the job of hand-written
  RTL testbenches.

## Initiation interval, loop flattening, and dependencies

- **Why one flat loop (`BEATS`) instead of nested `for row { for beat }`?** A pipelined inner loop
  drains completely at the end of every row before the next row can begin. On our tiny LLM's short
  rows (`kb = 4` beats) with a 9-cycle pipeline depth, draining per row would more than halve
  throughput. Writing one flat `rows * kb` loop with explicit `b` and `g` counters matches Lab 3's
  `k_beat_cnt`/`g_beat_cnt` and keeps the pipeline full across row boundaries.
- **Initiation interval (`II`) and loop-carried dependencies.** `II = 1` means a new beat enters
  the pipeline every clock cycle. Both `psum` and `acc` are read and updated on every iteration
  (loop-carried dependencies), yet `II = 1` succeeds because each cycle's recurrence is a single
  add. A heavier operation inside the recurrence (such as a multiply-and-add on `acc` every cycle)
  would force `II > 1` and produce an *II violation* warning in the `csynth` log — the single most
  important diagnostic to watch in HLS.

## Hand-written RTL vs. HLS

HLS trades extra silicon for dramatically shorter code and automatic pipelining: at 51 non-comment
lines (versus 161 in `gemv_w4a8.sv`), Vitis HLS automatically builds a deeper 9-stage pipeline
that meets `II = 1` with wider timing margin (`+1.606 ns` vs. `+0.876 ns` at 250 MHz), at the cost
of 45% more flip-flops and 8 extra DSPs.

## Code map

| File | Role |
|---|---|
| [`src/gemv_hls.h`](src/gemv_hls.h) | Arbitrary-precision types (`beat_t`, `act_word_t`, `acc_t`) and function signature |
| [`src/gemv_hls.cpp`](src/gemv_hls.cpp) | 51-line HLS GEMV implementation (`INTERFACE`, `PIPELINE II=1`, `UNROLL`) |
| [`tb/tb_gemv_hls.cpp`](tb/tb_gemv_hls.cpp) | C++ testbench reading Lab 3's `.hex` vectors (shared by `csim` and `cosim`) |
| [`hls_config.cfg.in`](hls_config.cfg.in) | Vitis 2025.2 HLS project config template (part, clock target, top function) |

---

## How to run

```bash
./run_csim_gcc.sh                             # native g++ C simulation (no Vitis required)
./run_hls.sh csim                             # C simulation inside Vitis
./run_hls.sh csynth                           # C++ -> Verilog: II, latency, and resource estimates
./run_hls.sh cosim                            # C/RTL co-simulation in xsim
./run_hls.sh impl                             # Vivado synth + P&R of generated RTL (real timing)
./run_hls.sh package                          # export as Vivado IP
PART=xcvu47p-fsvh2892-2-e ./run_hls.sh csynth # target F2's VU47P on AWS
```

`run_hls.sh` drives the Vitis 2025.2 CLI (`v++ -c --mode hls` for synthesis and
`vitis-run --mode hls` for simulation/impl/package) using a rendered `build/hls_config.cfg`.

After `csynth`, inspect `*_csynth.rpt` under `build/hls/` (path printed by the script) for:
- **Performance:** achieved `II` (target `1`), iteration latency (= pipeline depth), and any II
  violation messages.
- **Resources & Interfaces:** estimated DSP/LUT/FF/BRAM and generated `axis`/`ap_memory`/`ap_ctrl`
  ports (`./run_hls.sh impl` gives post-route truth; `*_cosim.rpt` gives cycle-accurate RTL
  latency).

## Results

Expected C simulation output (`./run_csim_gcc.sh` or `./run_hls.sh csim`):

```text
test  0: N= 35 K=192 G=64  bit-exact
...
test 12: N=256 K=256 G=32  bit-exact
TEST PASSED
```

Post-route comparison on the KU5P at a 4.0 ns / 250 MHz target (Vivado/Vitis 2025.2, 2026-11-21):

| Metric | Lab 3 hand RTL (`gemv_w4a8.sv`) | Lab 7 HLS (`gemv_hls.cpp`) |
|---|---:|---:|
| Non-comment lines of code | 161 | 51 |
| Pipeline depth (cycles) | 6 | 9 |
| Initiation interval (`II`) | 1 | 1 |
| Post-route DSP / LUT / FF | 1 / 724 / 528 | 9 / 711 / 767 |
| Post-route WNS at 4.0 ns | +0.876 ns | +1.606 ns |

*(Note: the two modules do not have identical boundaries — Lab 7 includes `ap_ctrl_hs` handshakes
and keeps `act` as an external memory port rather than an internal RAM — so treat resource counts
as an approximate comparison. `csim`, `csynth`, and `impl` are verified above; `cosim` and
`package` have not yet been run.)*
