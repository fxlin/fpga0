# 01 · SystemVerilog crash course

Just enough of the language to read and write every file in this repo. Keep it open next to
Lab 0. The rule underneath all of it: **you are describing a circuit, not writing a program.**

## A module is a component with pins

```systemverilog
module mac_int8 #(                      // parameters: compile-time constants, like template args
    parameter int W = 8
) (
    input  logic               clk,     // ports: the pins
    input  logic signed [W-1:0] a,      // [W-1:0] = a W-bit vector, bit W-1 is the MSB
    output logic signed [31:0]  acc
);
    ...
endmodule
```

Instantiate one inside another (that's how hierarchy is built, as in Lab 5):

```systemverilog
gemv_w4a8 #(.P(16)) u_gemv (.clk(clk), .rst(rst), .w_data(beat[63:0]), ...);
// .clk, is shorthand for .clk(clk) when names match
```

## Types you'll actually use

| Thing | Meaning |
|---|---|
| `logic` | a 4-state bit (0, 1, X unknown, Z floating). Use it for everything. |
| `logic [7:0] x` | 8-bit **unsigned** vector |
| `logic signed [7:0] x` | 8-bit two's-complement signed |
| `logic [3:0][7:0] x` | **packed** 2-D: four 8-bit lanes laid out in one 32-bit vector; `x[2]` is a lane |
| `logic [7:0] mem [256]` | **unpacked** array: 256 separate 8-bit words, i.e. a memory |
| `int` | 32-bit signed, for parameters and loop counters |
| `8'hFF`, `4'b1010`, `16'sd5` | sized literals: width ' base value (`s` = signed) |
| `'0`, `'1` | all zeros / all ones, whatever the width |

Packed arrays are how we pass "P lanes" through a single port: lane p of `w_data` is
`w_data[4*p +: 4]` (4 bits starting at bit 4p; `+:` is "indexed part-select").

## Three ways to describe logic

```systemverilog
// 1. continuous assignment: a wire driven by combinational logic
assign sum = a + b;

// 2. combinational block: same thing, with if/case/for. Use BLOCKING `=`
always_comb begin
    y = 0;
    if (sel) y = a; else y = b;          // a mux
end

// 3. sequential block: flip-flops. Use NON-BLOCKING `<=`
always_ff @(posedge clk) begin
    if (rst) count <= '0;
    else     count <= count + 1;
end
```

**The blocking/non-blocking rule.** In `always_ff` use `<=`: all right-hand sides are read
*before* any register updates, so `a <= b; b <= a;` swaps them, just like real flip-flops. In
`always_comb` use `=`: statements happen in order, like ordinary code. Mixing them up is the
classic beginner bug; Verilator's `-Wall` warns about it.

**No latches.** In `always_comb`, every output must be assigned on every path (give defaults
at the top). Otherwise the tool infers a latch: memory you didn't ask for, and a timing mess.

## Loops describe copies of hardware, not iterations in time

```systemverilog
always_comb
    for (int p = 0; p < P; p++)
        prod[p] = a[p] * b[p];           // P multipliers, all working in the same cycle
```

The loop is unrolled when the design is elaborated. There is no "loop counter" in the hardware.
To do something *over time*, you need a register (a counter) and a clock. `for (genvar ...)`
at module level does the same for `assign`s and instances ("generate" loops).

## Arithmetic: where bugs live

1. **Widths.** In `assign y = a * b;`, the multiply is computed at the width of the *widest of
   y, a, b* (the "context"). If `y` is 8 bits, the top half of the product is silently dropped.
   Size your results: int8 × int8 → 16 bits; + N terms → + log2(N) bits.
2. **Signedness.** An expression is signed only if *all* its operands are signed. One unsigned
   operand and the whole thing is unsigned. `$signed(x)` reinterprets the bits. A part-select
   like `x[7:0]` is always unsigned.
3. **Extension.** Sign-extend with `{{8{x[7]}}, x}` (replicate the sign bit) or a size cast
   `16'(x)` on a signed `x`. Zero-extending a negative number turns -1 into 255. Lab 1 has an
   exercise where you do this on purpose.
4. **Overflow wraps silently.** No exceptions, no NaNs: 8'd255 + 1 = 0. Your golden model and
   tests are the only things that will notice.

## Testbench constructs (simulation only)

The course's testbenches use a small, portable subset that runs in xsim, Verilator, Questa and VCS:

| Construct | Use |
|---|---|
| `always #5 clk = ~clk;` | a 100 MHz clock |
| `@(posedge clk)`, `@(negedge clk)`, `#1` | wait for an edge or a time |
| `initial begin ... end` | a process that runs once from time 0 (several run in parallel) |
| `fork ... join` | start blocks in parallel and wait for all of them |
| `task automatic name(...)` | a reusable sequence, e.g. "do one AXI-Lite write" |
| `$readmemh("file.hex", mem)` | load golden vectors (also synthesizable for ROM/RAM init) |
| `$urandom_range(lo, hi)` | random stimulus and random stalls |
| `int q[$]; q.push_back(x); q.pop_front()` | a queue of expected results |
| `$display(...)`, `$fatal(1, ...)`, `$finish` | report, fail, end |

**The static-variable trap.** Variables declared inside an `initial` block (or a non-automatic
task) are *static*: `int n = f();` inside a loop runs its initializer **once at time 0**, not on
every iteration. Two of this course's testbenches hit it while being written (Labs 2 and 5): one
silently accumulated expected values, one hung waiting for a job of zero rows. Declare first, assign
in the loop, or use `automatic`. Verilator flags it as `IMPLICITSTATIC`; read your lint warnings.

## Reading a lint warning

Verilator with `-Wall` is strict and its warnings are free bug reports:

| Warning | Usually means |
|---|---|
| `WIDTHTRUNC` / `WIDTHEXPAND` | widths don't match: check you aren't losing bits |
| `UNOPTFLAT` | a signal appears to depend on itself (a real or apparent combinational loop) |
| `LATCH` | an `always_comb` output isn't assigned on every path |
| `BLKSEQ` | blocking `=` inside `always_ff` |
| `UNUSEDSIGNAL` | dead logic, or a typo in a name |
| `IMPLICITSTATIC` | a testbench variable with an initializer that only runs once (see above) |

## What's not here

Interfaces, structs, classes, assertions (SVA), UVM: all useful, none needed for this course.
The labs deliberately use a conservative subset that Verilator, Icarus, and Yosys all accept.
