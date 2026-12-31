# Lab 20b Alveo U50 Single-Chip Multi-TOPS MXU Findings (2026-12-30)

Real-silicon evaluation of [`labs/lab20b_mxu_scale`](../labs/lab20b_mxu_scale/README.md) on the
local **AMD Alveo U50** (`akita-fpga-va`, `xcu50-fsvh2104-2-e`, Vitis 2022.1 + XRT, `75 W` PCIe
slot TDP). Stacking four hardware levers on top of [Lab 20](../labs/lab20_mxu/README.md)
(`358 MHz`, `624.9 GOPS` W4A8) scales a single U50 card to **`4.990 TOPS` (`7.99×`)** on `4×`
packed DSP CUs (`50.4 W`, **`99 GOPS/W`**) and **`5.200 TOPS` wall-clock W4A8 (`8.32×`,
`6.369 TOPS` peak)** on a **Hybrid `4×` packed DSP + `2×` LUT** bitstream (`54.9 W`, `76 °C`),
plus **`2.255 TOPS` W8A8 (`3.75×`)** — all with **`0` mismatches** against
[`common/quant.py`](../common/quant.py) `gemv_w4a8_golden`.

---

## 1. Scaling Progression on Physical Alveo U50 Silicon

| Stage / Build | Config | `DATA_CLK` / `hbm_aclk` | Peak W4A8 | Routed Kernel Resources (`%` user budget) | Measured W4A8 (`0x2` / `0x7`) | Measured W8A8 (`0x2`) | Board Power / FPGA °C |
|---|---|---|---:|---|---:|---:|---|
| **Lab 10** (single-buf) | `1× 32×32` DSP | `322 / 450 MHz` | `0.660 TOPS` | `5.4k` LUT, `26` URAM, `1,060` DSP (`17.8%`) | `0.321` / `0.272 TOPS` | — | `19.6 W` / `74 °C` |
| **Lab 20** (double-buf + W8) | `1× 32×32` DSP | `358 / 450 MHz` | `0.733 TOPS` | `8.3k` LUT (`1.1%`), `26` URAM (`4.1%`), `1,061` DSP (`17.8%`) | `0.625` / `0.531 TOPS` | `0.602 TOPS` | `17.1 W` / `66 °C` |
| **Lab 20b-1** (`PACK_W2` + `MREG`) | `1× 32×64` DSP (`SLR0`) | **`409 / 450 MHz`** | **`1.675 TOPS`** | `21.4k` LUT (`2.9%`), `47` URAM (`7.4%`), **`1,093` DSP (`18.4%`)** | **`1.457` / `1.119 TOPS`** | **`0.675 TOPS`** | `19.4 W` / `63 °C` |
| **Lab 20b-2** (`4×` packed CUs) | `4× 32×64` DSP (`2 SLR0 + 2 SLR1`) | **`362 / 446 MHz`** | **`5.931 TOPS`** | `79.3k` LUT (`11.1%`), `188` URAM (`29.6%`), **`4,372` DSP (`73.5%`)** | **`4.990` / `3.822 TOPS`** | **`2.255 TOPS`** | **`50.4 W` / `78 °C`** |
| **Lab 20b-3** (Hybrid `4d + 2l`) | `4× 32×64` DSP + `2× 32×32` LUT (`SLR1`) | **`311 / 427 MHz`** | **`6.369 TOPS`** | `189.0k` LUT (`27.0%`), `240` URAM (`37.7%`), **`4,446` DSP (`74.8%`)** | **`5.200` / `4.238 TOPS`** | — | **`54.9 W` / `76 °C`** |

---

## 2. Key RTL & Vivado Implementation Findings

### 1. Zero-adder `2×` `DSP48E2` weight packing (`PACK_W2 = 1`)

Packing two signed 4-bit output weights $(w_1, w_0)$ into `DSP48E2`'s 27-bit port `A` (with shared
`int8` activation $a$ on port `B`) doubles W4A8 compute per DSP (`32 × 64 = 2,048` MACs/cycle on
`1,024` PE DSPs) while allowing swaps every `2N + 3 = 67` cycles with data available and
`act_sram` width unchanged at `256` bits:

- Pre-computing $w_{1,\text{adj}} = w_1 - w_0[3] \in [-9, +7]$ once on `swap_in` turns
  $(w_1 \cdot 2^{18}) + w_0$ into a pure zero-adder concatenation, avoiding `DSP48E2` pre-adder
  inference quirks and saving `PREADD` delay.
- Across `N ≤ 64` rows, $|\sum w_0 a| \le 65,536 < 2^{17}$, so the lower lane never overflows bit
  `18` inside the `36`-bit vertical `PCOUT → PCIN` cascade. A single column-bottom increment
  (`s1 = $signed(raw[35:18]) + raw[17]`) recovers exact bit-for-bit partial sums across all signed
  corners (`-8 × -128`).
- Runtime `W8A8` (`op_flags[3] = 1`) reuses the same `8`-bit `w_shadow` shift chain and `DSP48E2`
  grid at `N` unpacked lanes/cycle (`675.2 GOPS` 1-CU / `2.255 TOPS` 4-CU, `0` mismatches).

### 2. Vivado 2D `DSP48E2` cascade trap (`Shape Builder 18-119`)

When `PIPE_MREG = 1` was enabled without constraining the horizontal activation hop register
`a_out`, Vivado attempted to absorb horizontal `a_out` into vertical `DSP48E2.BCOUT → BCIN`
simultaneously with vertical `PCOUT → PCIN`, triggering `Shape Builder 18-119` critical warnings
and splitting every upper-row PE into **2 `DSP48E2`s** (`2,117` total instead of `1,093`). Adding
`(* keep = "true" *)` on `a_out_ff` in [`pe_ws.sv`](../labs/lab20b_mxu_scale/rtl/pe_ws.sv)
resolved the conflict completely: exact **`1,024 / 1,024`** PE `DSP48E2`s (`MREG = 1, PREG = 1`),
**`1,093` total DSPs/CU**, and `0` critical warnings.

### 3. Pushing single-clock `Fmax` (`358 → 409 MHz` 1-CU, `362 MHz` 4-CU)

Three targeted control fixes pushed the kernel past `409 MHz` on U50 (`WNS = −0.218 ns` @ `450 MHz`,
where the remaining path is inside Xilinx's own `hmss_0` `512b → 256b` HBM SmartConnect, not our
MXU):
1. Pipelined 2-stage AR burst-length prep in [`axi_rd_dma_512.sv`](../labs/lab20b_mxu_scale/rtl/axi_rd_dma_512.sv)
   (cleared `-0.965 ns` `ar_left → ar_addr/CE` 11-LUT path).
2. Pre-computed `*_m1_q` bounds + registered `S_COMP_PREP` / `S_STORE_PREP` states + replicated
   per-bank `sf_latch_en_q` (cleared Lab 20's `358 MHz` `st_entry_lo_q/CE` and `-0.920 ns`
   `w_dma_start → DSP RSTP` paths).
3. Added `S0` pipeline register on `out_raddr` feeding `URAM288.ADDR_A` (cleared `-0.520 ns`
   `tq_head → out_mem/ADDR_A` path).

At **`4×` CUs (`73.5%` DSP, `29.6%` URAM, `11.1%` LUT)** pinned `2` per SLR (`SLR0` + `SLR1`,
`HBM[0..7]`), `DATA_CLK` held **`362 MHz`** (`WNS = −0.378 ns` @ `420 MHz`, `WHS = +0.005 ns`,
`0` hold violations) — **still faster than Lab 20's single-CU `358 MHz`**.

---

## 3. On-Board Benchmarks & 60-Second Thermal Soak

### Stage 20b-1 (`1×` packed CU @ `409 MHz`, `1.675 TOPS` peak, `63 °C` / `19.4 W`)

| Shape `(T × K × N_out)` | Mode | End-to-end (`0x7`) | Compute (`0x2`) | HBM2 BW (`0x2`) | Mismatches |
|---|---|---:|---:|---:|---:|
| `16 × 8,192 × 8,192` | W4A8 | `5.694 ms` (`377.2 GOPS`) | `5.552 ms` (`386.8 GOPS`) | `6.23 GB/s` | **0** |
| `32 × 4,096 × 4,096` | W4A8 | `1.589 ms` (`675.8 GOPS`) | `1.500 ms` (`715.9 GOPS`) | `5.77 GB/s` | **0** |
| `64 × 2,048 × 2,048` | W4A8 | `0.529 ms` (`1.014 TOPS`) | `0.404 ms` (`1.330 TOPS`) | `5.36 GB/s` | **0** |
| `64 × 2,048 × 4,096` | W4A8 | `0.988 ms` (`1.087 TOPS`) | `0.772 ms` (`1.391 TOPS`) | `5.61 GB/s` | **0** |
| `68 × 1,920 × 3,840` | W4A8 | `0.896 ms` (`1.119 TOPS`) | **`0.688 ms` (`1.457 TOPS`)** | `5.52 GB/s` | **0** |
| `128 × 1,024 × 1,024` | **W8A8** | `0.515 ms` (`521.7 GOPS`) | `0.398 ms` (`675.2 GOPS`) | `2.64 GB/s` | **0** |

### Stage 20b-2 (`4×` packed CUs @ `362 MHz`, `5.931 TOPS` peak, `8` HBM2 PCs)

| Shape `(T × K × N_out)` | Mode | End-to-end (`0x7`) | Compute (`0x2`) | HBM2 BW (`0x2`) | Mismatches |
|---|---|---:|---:|---:|---:|
| `16 × 8,192 × 8,192` | W4A8 | `1.718 ms` (`1.250 TOPS`) | `1.666 ms` (`1.289 TOPS`) | `20.77 GB/s` | **0** |
| `32 × 4,096 × 8,192` | W4A8 | `0.984 ms` (`2.183 TOPS`) | `0.900 ms` (`2.385 TOPS`) | `19.22 GB/s` | **0** |
| `64 × 2,048 × 8,192` | W4A8 | `0.645 ms` (`3.327 TOPS`) | `0.496 ms` (`4.331 TOPS`) | `17.45 GB/s` | **0** |
| `64 × 2,048 × 16,384` | W4A8 | `1.126 ms` (`3.816 TOPS`) | `0.892 ms` (`4.814 TOPS`) | `19.39 GB/s` | **0** |
| `68 × 1,920 × 15,360` | W4A8 | `1.049 ms` (`3.822 TOPS`) | **`0.804 ms` (`4.990 TOPS`)** | `18.92 GB/s` | **0** |
| `66 × 1,984 × 15,872` (`G=64`) | W4A8 | `1.101 ms` (`3.776 TOPS`) | `0.858 ms` (`4.842 TOPS`) | `19.49 GB/s` | **0** |
| `128 × 1,024 × 4,096` | **W8A8** | `0.628 ms` (`1.710 TOPS`) | **`0.476 ms` (`2.255 TOPS`)** | `8.81 GB/s` | **0** |

**60-second thermal soak (`68 × 1,920 × 15,360`, `0x2`, `--max-temp 88`):**
- `71,400` consecutive 4-CU launches (`286.4 TOPs`) averaged **`4.773 TOPS`** (`4.754–4.773 TOPS`,
  zero throttling) with **`0` post-soak mismatches**.
- Sensors: FPGA `66 → 78 °C` (`+12 °C`, `10 °C` below AMD's `88 °C` warning), HBM2 `61 → 73 °C`,
  PCB `53/49 → 65/52 °C`, board power `23.8 W` idle → **`49.0–50.4 W`** active (`+26.6 W` dynamic
  for `4,372` DSPs @ `362 MHz`, **`~95–99 GOPS/W`** board efficiency, `~25 W` below U50's `75 W`
  PCIe slot ceiling).

**Follow-up measurements.** Holding dimensions and group size fixed showed that the
loader swaps every 67 cycles at N=32. Scale reads overlap the cooldown. At T=68, the
device took ~677 µs. The original ~127 µs gap includes launch and wait overhead across
the four CUs. Reusing XRT runs reduced the gap to ~60 µs and averaged 5.442 TOPS
for `0x2` and 4.131 TOPS for `0x7` in short runs. See the
[revision plan](FINDINGS-2026-12-30-u50-lab20b-revision.md) for counters and methodology.

---

## 4. Stage 20b-3: Hybrid `4×` Packed DSP + `2×` LUT CUs (`311 MHz`, `5.200 TOPS`, `6.369 TOPS` Peak)

Linking `4` packed DSP CUs (`2` `SLR0` + `2` `SLR1`, `HBM[0..7]`) alongside `2` LUT-only
`USE_DSP=0` CUs pinned to `SLR1` (`HBM[8..11]`, `3h 01m` build, `0` errors) yielded **`10,240`
W4A8 MACs/cycle** at **`DATA_CLK = 311 MHz` / `hbm_aclk = 427 MHz`** (`6.369 TOPS` peak;
`189,020` LUTs [`27.03%`], `266,295` FFs [`17.87%`], `240` URAMs [`37.74%`], `4,446` DSPs
[`74.75%`], `0` BRAM):

| Shape `(T × K × N_out)` | End-to-end (`0x7`) | Pure SRAM (`0x2`) | HBM2 BW (`0x2`) | Mismatches |
|---|---:|---:|---:|---:|
| `16 × 8,192 × 10,240` | `2.028 ms` (`1.323 TOPS`) | `1.965 ms` (`1.366 TOPS`) | `22.01 GB/s` | **0** |
| `32 × 4,096 × 10,240` | `1.125 ms` (`2.387 TOPS`) | `1.055 ms` (`2.544 TOPS`) | `20.50 GB/s` | **0** |
| `64 × 2,048 × 20,480` | `1.288 ms` (`4.170 TOPS`) | `1.102 ms` (`4.871 TOPS`) | `19.62 GB/s` | **0** |
| `68 × 1,920 × 19,200` | **`1.183 ms` (`4.238 TOPS`)** | **`0.964 ms` (`5.200 TOPS`)** | `19.71 GB/s` | **0** |

**60-second thermal soak (`68 × 1,920 × 19,200`, `0x2`, `--max-temp 88`):**
- `59,076` 6-CU launches (`296.2 TOPs`) averaged **`4.936 TOPS`** (`4.892–4.975 TOPS`, zero
  throttling) with **`0` post-soak mismatches**.
- Sensors: FPGA `62 → 76 °C` (`12 °C` below `88 °C` warning), HBM2 `57 → 71 °C`, board power
  `53.0–54.9 W` (`~90–95 GOPS/W`, still `20 W` under U50's `75 W` slot limit).

**Key architectural lesson — single-clock hybrid diminishing returns:** adding `2` LUT CUs
(`+25%` MACs/cycle, `+116.7k` LUTs on `SLR1`) pulled the shared `DATA_CLK` down `−14.1%`
(`362 → 311 MHz`), netting `+4.2%` wall-clock TOPS (`4.990 → 5.200 TOPS`) and `+4.5 W`. Pure
`4×` packed DSP remains the efficiency sweet spot (`99 GOPS/W`, `11%` LUTs leaving `89%` free
for Lab 21's VPU & Lab 22's Sequencer), while hybrid LUT CUs only unlock their full `+1.2 TOPS`
value if placed on an independent slower clock domain (`ap_clk_2`).
