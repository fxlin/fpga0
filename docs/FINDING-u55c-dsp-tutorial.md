# FPGA DSP Units Deep Dive: Alveo U55C (AWS F2) vs. Alveo V80

## 1. Two Flagship FPGAs Side by Side

Most of an FPGA consists of general-purpose programmable logic (**LUTs** and flip-flops). You *can* build multipliers out of LUTs, but they consume huge area and run slowly. Instead, FPGAs embed thousands of dedicated, hardwired math engines called **DSP slices**.

This tutorial studies and compares the DSP architectures of two major AMD/Xilinx datacenter FPGAs:

- **Alveo U55C & AWS F2** — both use the exact same **Virtex UltraScale+ VU47P** silicon die (`XCU55C` / `XCVU47P`), powered by **DSP48E2** slices.
- **Alveo V80** — built on the next-generation **Versal HBM XCV80** die, powered by **DSP58** engines.

| Specification | Alveo U55C / AWS F2 | Alveo V80 |
| :--- | :--- | :--- |
| **Silicon / Architecture** | VU47P (Virtex UltraScale+) | XCV80 (Versal HBM) |
| **DSP Engine** | **DSP48E2** | **DSP58** |
| **Total DSP Count** | **9,024** (gross on F2) | **10,848** |
| **Chiplet Layout (SLRs)** | 3 SLRs (3,008 DSPs / SLR) | 3 SLRs (interconnected via hardened NoC) |
| **Fixed-Point Multiplier** | **27 × 18**-bit signed integer | **27 × 24**-bit signed integer |
| **Pre-Adder** | 27-bit signed integer | 27-bit signed integer |
| **Accumulator / ALU (`P`)** | **48-bit** signed integer | **58-bit** signed integer |
| **Native INT8 Vector Mode** | None (requires manual bit-packing) | **3× (9×8) INT8 dot product** in hardware |
| **Native Floating Point** | None (LUT-assisted only) | **Native FP32** (`DSPFP32` mode) |
| **HBM Memory** | 16 GiB HBM2 (~460 GB/s) | 32 GiB HBM2e (~820 GB/s) |
| **On-Chip URAM** | 960 blocks (~34.5 MiB / 270 Mb) | 541 Mb (~67.6 MiB) |

---

## 2. Inside the DSP Engines: `DSP48E2` vs. `DSP58`

Both `DSP48E2` and `DSP58` share the same 3-stage pipeline blueprint: a **27-bit pre-adder**, a **signed multiplier**, and a **wide ALU/accumulator**.

```mermaid
flowchart LR
    D["D (27-bit)"] --> PRE["Pre-Adder (D +/- A)"]
    A["A (27-bit)"] --> PRE
    PRE --> MUL["Signed Multiplier\nU55C: 27x18 | V80: 27x24"]
    B["B\nU55C: 18-bit | V80: 24-bit"] --> MUL
    MUL --> ALU["ALU / Accumulator\nU55C: 48-bit | V80: 58-bit"]
    C["C / PCIN\nU55C: 48b | V80: 58b"] --> ALU
    ALU --> P["P / PCOUT\nU55C: 48b | V80: 58b"]
    ALU -.->|"Accumulate"| ALU
```

In standard fixed-point mode, one slice computes a full Multiply-Accumulate (MAC) every clock cycle:

$$P = P + (D \pm A) \times B + C$$

> [!NOTE]
> **Why are they called `DSP48E2` and `DSP58`?**
> - **`48` vs. `58`** — the bit-width of the **signed integer accumulator/ALU** output (`P`): **48-bit integer** on `DSP48E2`, widened to **58-bit integer** on `DSP58` for extra dynamic range and accumulation headroom.
> - **`E`** — Xilinx's **"Enhanced"** DSP lineage (introduced in Virtex-5 with wider asymmetric multipliers and bitwise ALU modes, distinct from the smaller Spartan `DSP48A` line).
> - **`2`** — the **second revision** after `DSP48E`: `DSP48` (Virtex-4, 18×18) → `DSP48E` (Virtex-5, 25×18) → `DSP48E1` (7-Series, added 25-bit pre-adder) → **`DSP48E2`** (UltraScale/UltraScale+, widened to **27×18** with a 27-bit pre-adder) → **`DSP58`** (Versal, **27×24**, 58-bit acc, INT8 dot & FP32).

### Are `A`, `B`, `C`, `D`, and `P` All Integers?

- **On U55C / AWS F2 (`DSP48E2`): Yes — 100% signed two's-complement integers.**
  Every port (`A`, `B`, `C`, `D`, and `P`) is strictly a raw binary integer. If your algorithm uses fractional fixed-point numbers (e.g., Q8.8), the DSP doesn't know where the decimal point is—it simply multiplies and adds integers while your surrounding logic tracks the scale factor. There is **no native floating-point hardware**; FP16/BF16/FP32 requires building exponent alignment and normalization in LUTs around the DSPs.
- **On V80 (`DSP58`): Integers by default, plus a native FP32 mode.**
  - In **fixed-point mode (`DSP58`)**, `A`, `B`, `C`, `D`, and `P` are all signed two's-complement integers (with `P` widened to a 58-bit integer).
  - In **floating-point mode (`DSPFP32`)**, the same physical DSP block switches (per slice, at bitstream compile time) into a hardened IEEE-754 floating-point unit containing both a **Floating-Point Multiplier (FPM)** and a **Floating-Point Adder (FPA)**:
    - **Is everything FP32?** Almost—with built-in **FP16 mixed-precision** support. Each multiplier input (`A` and `B`/`D`) can independently accept either **FP32 (`binary32`)** or **FP16 (`binary16`)** (automatically upconverted inside the slice), while the adder input (`C`) and both outputs (`FPM` and `FPA`) are always **FP32**. That means `FP32 × FP32 + FP32` *and* mixed-precision `FP16 × FP16 → FP32` accumulate both work natively.
    - Widening port `B` from 18 bits to **24 bits** was deliberate: an FP32 significand is 24 bits (23 mantissa bits + 1 implicit leading bit), so the `27 × 24` multiplier directly supports FP32!
    - Because mode selection is **per DSP slice**, the same V80 chip can mix fixed-point/INT8 DSP58 slices and `DSPFP32` slices in the same design.

### Shared Superpower: Hardwired Vertical Cascades

On both U55C and V80, DSP slices are stacked in tall vertical columns with dedicated silicon wires connecting each slice directly to its neighbor (`ACIN→ACOUT`, `BCIN→BCOUT`, `PCIN→PCOUT`). Passing inputs or partial sums vertically bypasses general FPGA routing—letting **systolic arrays** achieve high clock speeds (400–600+ MHz locally, ~250–350+ MHz system-wide).

### Internal Pipeline and Double-Buffered Shadow Registers

Every `DSP48E2` and `DSP58` slice embeds configurable pipeline registers directly inside the hard math block—not in external fabric flip-flops:

| Stage | Registers | Clock enables | Role in a systolic PE |
|---|---|---|---|
| **Port `A` input** | `A1 → A2` (`AREG = 0\|1\|2`, `ACASCREG = 0\|1\|2`) | `CEA1`, `CEA2` | Input staging or vertical `ACIN→ACOUT` shift chain |
| **Port `B` input** | `B1 → B2` (`BREG = 0\|1\|2`, `BCASCREG = 0\|1\|2`) | `CEB1`, `CEB2` | **Double-buffered weight shadow (`B1`) + active weight (`B2`)** |
| **Pre-adder** | `DREG`, `ADREG` (`0\|1`) | `CED`, `CEAD` | Pipelines $D \pm A$ (used in 2× INT8 packing) |
| **Multiplier** | `MREG` (`0\|1`) | `CEM` | Splits multiplier (`~0.5 ns`) from ALU (`~0.6 ns`) for `450–500+ MHz` |
| **Port `C` / Output `P`** | `CREG`, `PREG` (`0\|1`) | `CEC`, `CEP` | Registers `p_out` feeding `PCOUT → PCIN` to the PE below |

**Why `B1 → B2` + `BCASCREG = 1` is a free double-buffer for weight-stationary MXUs:** `B1` and `B2` have independent clock enables (`CEB1`, `CEB2`), and setting `BCASCREG = 1` with `BREG = 2` taps `BCOUT` from **`B1`** while **`B2`** feeds the multiplier:

```text
  B / BCIN (from PE above)
     │
     ▼
  [ B1 (w_shadow) ] ──(CEB1 = load_w)──► BCOUT (to PE below, BCASCREG = 1)
         │
         ▼ (CEB2 = comp_en && swap_in)
  [ B2 (w_reg)    ] ───────────────────► Multiplier (zero combinational mux)
```

In [Lab 10b](../labs/lab10b_mxu/rtl/pe_ws.sv), `w_shadow` shifts the next weight tile top → bottom without disturbing the active multiplier, and `w_reg` latches `w_shadow` on a single clock edge—allowing Vivado to absorb the PE weight registers inside the `DSP48E2` silicon instead of burning `16k` fabric flip-flops across `1,024` PEs. (See [08-systolic-arrays.md](08-systolic-arrays.md) for the full wave-pipelined swap protocol.)

---

## 3. The Bit-Width Puzzle: Why 27 Bits, and What Happens with INT8?

### Wait — Why Did AMD Make Port `A` 27 Bits Wide?

`27` looks like an odd hardware number compared to powers of two (`8`, `16`, `32`), but it came directly from signal processing and floating-point math—long before INT8 deep learning took over:

1. **24-bit mantissas & signals + sign bit (`24 → 25`):** Standard audio/radar/ADC pipelines and **IEEE-754 FP32 significands** are **24 bits** wide (23 mantissa bits + 1 implicit leading `1`). Handling a 24-bit unsigned mantissa inside a *signed* two's-complement multiplier requires **25 bits** (which is why earlier 7-Series `DSP48E1` was `25 × 18`).
2. **Pre-adder bit growth (`25 → 27`):** Adding two numbers in the pre-adder ($D \pm A$) grows the sum by 1 bit. Widening `DSP48E2` from 25 to **27 bits** gave symmetric FIR filters, 5G/radar baseband pipelines, and custom/block-floating-point mantissas extra headroom so pre-addition doesn't overflow into slow LUTs.
3. **Asymmetry saves silicon (`27 × 18` vs. `27 × 27`):** In classic DSP filters, data samples need higher precision (24–27 bits) than filter coefficients (16–18 bits). Making only one side 27 bits saved ~33% multiplier area compared to a symmetric `27 × 27` design.
4. **Unexpected AI bonus (`27 = 3 × 9`):** When AMD later designed Versal's `DSP58`, keeping `A` at 27 bits and widening `B` to 24 bits (`3 × 8`) turned that "weird" 27-bit width into an exact fit for **three `9 × 8` INT8 dot-product lanes** with zero leftover bits.

### Running INT8 on a 27-Bit Port: Naive Waste vs. Smart Mapping

A natural question comes up immediately: **if port `A` is 27 bits wide and we are doing INT8 math, do we waste all the remaining bits?**

### The Naive Case: Yes, Most of the Multiplier Sits Idle

If you drop a single 8-bit signed integer into port `A` (27 bits) and a single 8-bit integer into port `B` (18 bits on U55C, 24 bits on V80), you must **sign-extend** the upper bits (copying the sign bit into the unused MSBs):

```text
Port A (27b): [ s s s s s s s s s s s s s s s s s s s | a7 a6 a5 a4 a3 a2 a1 a0 ]
                ◄─────────── 19 wasted bits ──────────► ◄──── 1 INT8 value ────►
```

You get only **1 INT8 MAC per DSP**, leaving >80% of the multiplier silicon doing zero useful work. How U55C and V80 solve this is the biggest architectural difference between the two chips.

---

### How U55C (`DSP48E2`) Reclaims Those Bits: Manual 2× INT8 Packing

On U55C, you reclaim the unused bits of the 27-bit port by **packing two 8-bit activations ($a_1, a_0$) into the same 27-bit input** and multiplying both by one shared 8-bit weight ($b$):

1. Use the pre-adder to combine $a_1$ and $a_0$ with zero LUT shift logic:
   - $D = a_1 \cdot 2^{18}$
   - $A = a_0$
2. Multiply by $B = b$:

$$(a_1 \cdot 2^{18} + a_0) \times b = (a_1 b) \cdot 2^{18} + (a_0 b)$$

Because each 8×8 product is 16 bits, the two results land in separate, non-overlapping bit lanes inside the 48-bit integer output `P`:

```text
47             34 33            18 17  16 15             0
┌────────────────┬────────────────┬──────┬────────────────┐
│   upper guard  │    a1 * b      │ gap  │    a0 * b      │
└────────────────┴────────────────┴──────┴────────────────┘
```

> [!WARNING]
> **Manual packing caveats on `DSP48E2`:**
> - **Signed-borrow fix:** If the lower signed product $a_0 b$ is negative, its sign extension borrows `1` from bit 18 (the upper lane), requiring a small 1-bit correction.
> - **Accumulation limit:** Only 2 guard bits sit between bits 15 and 18, so you can only accumulate a few cycles inside `P` before unpacking—otherwise the lower lane overflows into the upper lane.
> - **W4A8 advantage:** For 4-bit weights × 8-bit activations, each product is only **12 bits**, leaving much wider guard bands (allowing 2–3 ops/DSP), and spare LUTs can cheaply build additional 4×8 multipliers.

---

### How V80 (`DSP58`) Solves It in Silicon: Native 3× INT8 Dot Product (`DSP_MODE = "INT8"`)

On V80, AMD eliminated the manual packing hack by adding a dedicated **compile-time mode** on the `DSP58` primitive: setting the attribute **`DSP_MODE = "INT8"`** (instead of the default scalar mode `DSP_MODE = "INT24"`, or paired complex mode `CINT18`).

> [!NOTE]
> **How you enable it:** `DSP_MODE = "INT8"` is a **static bitstream configuration** per DSP slice—you don't toggle it dynamically cycle-by-cycle. You either instantiate the `DSP58` primitive with `DSP_MODE = "INT8"` in RTL, or write a 3-element INT8 dot-product pattern that Vivado/Vitis HLS maps into that mode.

In `DSP_MODE = "INT8"`, the `27 × 24` multiplier physically splits into **three independent `9 × 8` signed sub-multipliers**—using **every single bit** of both ports (`27 = 3 × 9` and `24 = 3 × 8`):

```text
Port A (27b): [   a2 (9b)   |   a1 (9b)   |   a0 (9b)   ]   ◄─ 3 × 9-bit = 27 bits (0 wasted)
Port B (24b): [  b2 (8b)  |  b1 (8b)  |  b0 (8b)  ]         ◄─ 3 × 8-bit = 24 bits (0 wasted)
```

In a single cycle, one `DSP58` computes the 3-element dot product and accumulates it into the 58-bit signed integer `P`:

$$P = P + (a_0 b_0 + a_1 b_1 + a_2 b_2)$$

- **Why 9 bits on `A` (unsigned 8-bit activations without losing a bit)?** Because the sub-multipliers are **signed two's-complement** hardware:
  - An **unsigned 8-bit** value (very common for post-ReLU activations or pixels) spans `[0, 255]`.
  - If you fed `200` (`1100_1000`) directly into an 8-bit *signed* port, the hardware would misread the leading `1` as negative (`-56`).
  - Prepending a `0` sign bit (`0_1100_1000`) makes it a positive **9-bit** signed number (`+200`). So a 9-bit signed lane (`[-256, +255]`) seamlessly accepts **either** signed INT8 `[-128, +127]` (sign-extended) **or** unsigned UINT8 `[0, 255]` (zero-extended)—while the 8-bit `B` lanes hold signed INT8 weights `[-128, +127]`.
- **No shared-weight constraint** ($b_0, b_1, b_2$ are all independent).
- **No sign-borrow hack** and **full 58-bit accumulation depth** without lane overflow.

---

## 4. Compute Throughput Comparison (U55C vs. V80)

Using a uniform **300 MHz** baseline for an apples-to-apples comparison (1 MAC = 2 ops):

| Workload / Mode | U55C / AWS F2 (9,024 DSP48E2) | Alveo V80 (10,848 DSP58) |
| :--- | :--- | :--- |
| **Naive INT8** (1 MAC/DSP) | **~5.4 TOPS** (wasted bits) | **~6.5 TOPS** (not recommended—use dot mode) |
| **Optimized INT8** | **~10.8 TOPS** (2× manual packing) | **~19.5 TOPS** (3× native dot product)* |
| **W4A8** (4b weight × 8b act) | **~10.8–16.2+ TOPS** (2–3 ops/DSP + LUTs) | **~19.5+ TOPS** (3× dot mode, sign-extended + LUTs) |
| **Native FP32** | Not native (heavy LUT overhead) | **~6.5 TFLOPS** (1 native FP32 MAC/DSP)* |

*\*Versal DSP58 columns also achieve higher fMAX than UltraScale+; running V80 at 450–500 MHz pushes native INT8 throughput to **~29–32.5 TOPS** and native FP32 to **~9.8–10.8 TFLOPS**.*

> [!NOTE]
> **Wait — with 4-bit weights (W4A8), can V80 split its 3× INT8 lanes into 6× W4A8 lanes?**
> **No—not inside `DSP_MODE = "INT8"`.** Each `B` lane is hardwired as an 8-bit multiplier input, so a 4-bit weight simply gets sign-extended to 8 bits, leaving the upper 4 bits of each `B` lane unused (still **3 MACs/DSP**). In practice, W4A8 is still a huge win on V80 for three reasons:
> 1. **HBM bandwidth is usually the bottleneck** (especially LLM decode): 4-bit weights cut weight traffic in half, roughly doubling token throughput even at 3 MACs/DSP.
> 2. **Cheap LUT multipliers:** `4 × 8` multipliers are tiny in LUT fabric, so compute-heavy designs add thousands of LUT-based W4A8 MACs alongside the DSPs.
> 3. **Optional `INT24` manual packing:** If you leave `"INT8"` mode and return to scalar `27 × 24` (`DSP_MODE = "INT24"`), you *can* manually pack 4× W4A8 multiplies (a 2×2 outer product of two symmetric INT4 weights × two INT8 activations in 11-bit lanes), though it sacrifices clean internal accumulation—so most designs stick with `DSP_MODE = "INT8"` + LUT multipliers.

---

## 5. Going Beyond DSPs: Hybrid DSP + LUT Multipliers (How It Works)

You might remember from Section 1 that building multipliers in LUTs is expensive—so why do quantized FPGA accelerators combine **manual DSP packing** *and* **LUT multipliers**?

### They Run in Parallel, Not in Series

First, the dataflow isn't "pack into DSPs, *then* feed into LUT multipliers." Instead, **both pools of silicon execute MACs side by side in parallel** on different lanes/tiles of the same matrix multiply:

```text
                    ┌─► Packed DSP48E2 / DSP58 Array  ──► Chunk A of output channels
  Activations +     │   (uses all ~9K–11K DSP slices)
  4-bit Weights ────┤
                    └─► LUT-Based 4×8 MAC Array       ──► Chunk B of output channels
                        (harvests spare LUT fabric)
```

Once your design uses up all 9,024 DSPs on a U55C, the chip still has **~1.3 million LUTs** (and V80 has **~2.5 million LUTs**). Rather than leaving hundreds of thousands of LUTs idle, hybrid arrays convert spare LUTs into extra narrow multipliers.

### Why LUT Multipliers Suddenly Make Sense at 4-Bit Weights

Multiplier area scales roughly with the product of operand bit-widths ($O(m \times n)$):

- A **`16 × 16`** LUT multiplier costs **~300+ LUTs** and runs slowly—a terrible deal compared to a DSP.
- A **`4 × 8`** (W4A8) LUT multiplier costs only **~35–45 LUTs** (just two 8-bit partial products + a fast carry chain—about **~50–60 LUTs** including a small accumulator) and easily hits 300+ MHz.
- **Scale on U55C:** Spending ~300K–500K spare LUTs (~25–40% of the chip, leaving plenty for routing, control, and HBM/AXI interfaces) gives you **~5,000–9,000 extra W4A8 MACs/cycle** running *alongside* your manually packed DSP48E2 array!

### How You Actually Build It in Code

You don't need to hand-wire individual LUT gates. You simply write normal integer multiply-accumulate logic and tell the compiler (Vivado / Vitis HLS) which compute lanes go to DSPs vs. LUT fabric:

- **SystemVerilog / Verilog:**
  ```systemverilog
  (* use_dsp = "no" *) logic signed [11:0] lut_prod;
  assign lut_prod = w4 * a8;   // Synthesizes a ~40-LUT fabric multiplier
  ```
- **Vitis HLS (C++):**
  ```cpp
  ap_int<12> prod = w4 * a8;
  #pragma HLS BIND_OP variable=prod op=mul impl=fabric
  ```

---

## 6. Practical Architecture Takeaways

> [!TIP]
> **U55C ↔ AWS F2 portability:** Because Alveo U55C and AWS F2 share the exact same VU47P silicon, any systolic array, DSP48E2 packing scheme, and 3-SLR floorplan designed for U55C maps 1-to-1 to AWS F2.

- **Budget for static Shell overhead:** Never size a kernel for 100% of the gross DSP count. The board's static shell (PCIe, DMA, HBM infrastructure) reserves part of the chip—AWS F2's shell takes a noticeably larger static slice than U55C's Vitis shell.
- **Design around 3 SLRs on both cards:** Both VU47P and XCV80 have 3 SLRs. Partitioning your compute into 3 SLR-local arrays avoids inter-SLR congestion and helps timing closure. On V80, the hardened **Network-on-Chip (NoC)** makes feeding HBM2e data across SLRs dramatically easier than on U55C.
- **Choosing between U55C and V80:**
  - **U55C / AWS F2** is widely accessible (especially on-demand in AWS cloud) and shines for **quantized integer accelerators (INT8 / W4A8)** when you combine **manual DSP48E2 packing** with **parallel LUT-based multipliers** (Section 5) to harvest both DSPs and spare LUT fabric.
  - **V80** delivers **~1.8×–3× higher native INT8 compute**, **~1.8× higher HBM bandwidth** (820 vs. 460 GB/s), **native FP32**, and much cleaner RTL/HLS because `DSP58` handles 3× INT8 dot products in hardware.
