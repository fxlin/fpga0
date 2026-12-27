# 01 · SystemVerilog crash course

Reference for the SystemVerilog subset used in this repo; keep it open alongside Lab 0.
Rule underneath everything: **you are describing a circuit, not writing a program.**

## 1. Modules: components with pins

A **`module`** is a hardware block with **ports** (pins) and optional **parameters** (compile-time
constants, like C++ template arguments):

```systemverilog
module mac_int8 #(                       // compile-time parameters
    parameter int W = 8
) (
    input  logic               clk,      // 1-bit clock pin
    input  logic signed [W-1:0] a,       // W-bit signed vector: bit W-1 is MSB, bit 0 is LSB
    output logic signed [31:0]  acc
);
    ...
endmodule
```

Instantiate one module inside another to build hierarchy (Lab 5):

```systemverilog
gemv_w4a8 #(
    .P (16)
) u_gemv (
    .clk    (clk),
    .rst    (rst),
    .w_data (beat[63:0]),
    ...
);
```

- `u_` is the standard prefix for sub-module instances.
- `.clk,` is shorthand for `.clk(clk),` when wire and port names match.

## 2. Data types and bit slicing

| Syntax | Meaning |
|---|---|
| `logic` | 4-state bit (`0`, `1`, `X` unknown, `Z` floating). Use for all wires and registers. |
| `logic [7:0] x` | 8-bit **unsigned** vector (`0..255`). |
| `logic signed [7:0] x` | 8-bit two's-complement **signed** vector (`-128..127`). |
| `logic [3:0][7:0] x` | **Packed 2-D array**: four 8-bit lanes in one 32-bit bus; `x[2]` selects lane 2. |
| `logic [7:0] mem [256]` | **Unpacked array**: 256 separate 8-bit words (a RAM or ROM). |
| `int` | 32-bit signed integer for parameters and `for`-loop indices. |
| `8'hFF`, `4'b1010`, `16'sd5` | Sized literals: `<width>'<base><value>` (`s` = signed). |
| `'0`, `'1` | All zeros / all ones, matching the target width. |

**Packed vs. unpacked:** brackets **left** of the name are **packed** (one contiguous bit-vector
— e.g., `x` above works as a 32-bit bus/value or lane-indexed via `x[2]`); brackets **right** of
the name are **unpacked** (separate elements accessed one at a time via `mem[addr]`, which
synthesizes to RAM/ROM rather than a giant bus).

To slice variable-indexed lanes from a packed bus, use **indexed part-select (`+:`)** (`w_data[4*p+3 : 4*p]`
is illegal when `p` is non-constant):

```systemverilog
w_data[4*p +: 4]    // 4 bits starting at bit 4*p (bits 4*p+3 down to 4*p)
```

## Three ways to describe logic

Synthesizable RTL maps directly to [combinational logic vs. flip-flops](00-fpga-concepts.md#registers-and-combinational-logic):

```systemverilog
// 1. Continuous assignment: combinational wire
assign sum = a + b;

// 2. Combinational block: if / case / for. Use BLOCKING `=`
always_comb begin
    y = '0;                              // default prevents latches
    if (sel) y = a;
    else     y = b;                      // 2:1 mux
end

// 3. Sequential block: flip-flops on rising clock edge. Use NON-BLOCKING `<=`
always_ff @(posedge clk) begin
    if (rst) count <= '0;
    else     count <= count + 1;         // register (one FF per bit)
end
```

- **`always_ff @(posedge clk)`** describes flip-flops active on every rising clock edge for the
  lifetime of the circuit (unlike `initial`, which runs once at time 0 in testbenches). Every
  signal assigned with `<=` becomes a register; `_ff` lets tools verify that intent.
- **`always_comb`** describes combinational gates whose outputs track inputs continuously.
- **Blocking (`=`) vs. non-blocking (`<=`):** `=` updates immediately in statement order (right
  for `always_comb`). `<=` samples all right-hand sides at the clock edge and updates all
  left-hand sides simultaneously — matching real flip-flops:
  ```systemverilog
  a <= b;
  b <= a;   // swaps a and b; with `=`, both would become b
  ```
  Never mix them (`=` in `always_comb`, `<=` in `always_ff`); `verilator -Wall` flags mistakes.
- **No latches:** every output in `always_comb` must be assigned on every branch (set defaults at
  the top). An unassigned branch implies holding old state, synthesizing an unwanted level-sensitive
  **latch**.

## 4. Loops are spatial, not temporal

Synthesizable `for` loops are unrolled at **elaboration** (compile-time expansion) into parallel
hardware copies:

```systemverilog
always_comb
    for (int p = 0; p < P; p++)
        prod[p] = a[p] * b[p];           // P physical multipliers running in the same cycle
```

There is no loop counter in silicon; iteration *over time* requires a counter register in
`always_ff`. To replicate `assign` statements or module instances at module scope, use a
`generate` loop with `genvar`:

```systemverilog
for (genvar p = 0; p < P; p++) begin : g_lane
    mac_int8 u_mac (.clk(clk), .a(a[p]), .acc(acc[p]));
end
```

## 5. Arithmetic traps

1. **Context-determined width (silent truncation).** `assign y = a * b;` evaluates at the width of
   the widest of `y`, `a`, `b`. If `y` is 8 bits for an `int8 × int8` product, the top 8 bits are
   dropped. Size results explicitly: `int8 × int8` → 16 bits; sum of $N$ terms → `16 + $clog2(N)`.
2. **Signedness is all-or-nothing.** An expression is signed only if *every* operand is signed; one
   unsigned operand turns the whole expression unsigned. Bit-slices (`x[7:0]`) are **always
   unsigned** — wrap them in `$signed(...)`:
   ```systemverilog
   prod = act * w_data[3:0];             // BUG: slice is unsigned -> entire multiply is unsigned
   prod = act * $signed(w_data[3:0]);    // FIX
   ```
3. **Sign extension vs. zero extension.** Zero-extending signed 8-bit `-1` (`8'hFF`) to 16 bits
   gives `+255` (`16'h00FF`). Replicate the sign bit or cast a signed expression (Lab 1 exercise):
   ```systemverilog
   assign x_ext = {{8{x[7]}}, x};        // replicate MSB 8 times
   assign x_ext = 16'(x);                // size cast on a signed signal
   ```
4. **Silent wraparound.** `8'd255 + 1 = 0`, signed `+127 + 1 = -128`. No exceptions or NaNs — only
   golden-model tests catch overflow.

## 6. Testbench constructs (simulation only)

Testbenches run only in the simulator (portable across `xsim`, `Verilator`, `Questa`, `VCS`):

| Construct | Use |
|---|---|
| `always #5 clk = ~clk;` | 100 MHz clock (10 ns period) |
| `@(posedge clk)`, `@(negedge clk)`, `#1` | Wait for clock edge or delay |
| `initial begin ... end` | Process running once from time 0 (multiple run concurrently) |
| `fork ... join` | Run blocks in parallel and wait for all to finish |
| `task automatic name(...)` | Reusable multi-cycle helper (e.g., AXI-Lite write) |
| `$readmemh("file.hex", mem)` | Load hex file into array (also synthesizable for ROM init) |
| `$urandom_range(lo, hi)` | Random stimulus and `valid`/`ready` stalls |
| `int q[$]; q.push_back(x); q.pop_front()` | Queue of expected outputs |
| `$display(...)`, `$fatal(1, ...)`, `$finish` | Log, fail, exit |

**Static-variable trap.** Variables initialized at declaration inside `initial` (or non-`automatic`
tasks) are *static* — the initializer runs **once at time 0**, not per loop iteration (hit in
Labs 2 and 5 while building the course):

```systemverilog
for (int i = 0; i < 10; i++) begin
    int expected = compute(i);   // BUG: runs only on i == 0 (Verilator: IMPLICITSTATIC)
end
// FIX: declare `int expected;` first, then `expected = compute(i);` (or use `automatic`).
```

## 7. Verilator lint warnings

`verilator -Wall` runs static checks before simulation:

| Warning | Meaning |
|---|---|
| `WIDTHTRUNC` / `WIDTHEXPAND` | Width mismatch — check for dropped MSBs |
| `UNOPTFLAT` | Signal depends on itself (real or apparent combinational loop) |
| `LATCH` | `always_comb` output unassigned on some branch |
| `BLKSEQ` | Blocking `=` inside `always_ff` |
| `UNUSEDSIGNAL` | Dead wire or typo |
| `IMPLICITSTATIC` | Static initializer inside a testbench loop (see above) |

## 8. Omitted features

Interfaces, structs, classes, SVA assertions, and UVM are omitted to stay within the portable
subset accepted by Vivado, Verilator, Icarus, and Yosys.

Next (alongside Lab 4): [02-fpga-memory.md](02-fpga-memory.md).
