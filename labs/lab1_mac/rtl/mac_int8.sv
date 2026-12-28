// Lab 1: an INT8 multiply-accumulate (MAC) unit, the atom of every matmul engine.
//
//   acc <- (clear ? 0 : acc) + a * b        once per cycle when in_valid
//
// Things to notice:
//   * Bit growth: int8 * int8 needs 16 bits (-128 * -128 = +16384 doesn't fit in 15).
//     Summing N products needs 16 + ceil(log2 N) bits. A 32-bit accumulator is safe for
//     up to 2^31 / 2^14 = 131072 worst-case products.
//   * Signedness: an expression is signed ONLY if every operand is signed. Mix in one
//     unsigned signal and Verilog silently does unsigned math. Declare `signed` explicitly.
//   * On an AMD FPGA this whole module fits in one DSP slice (DSP48E2 / DSP58), which has a
//     hard multiplier and a 48-bit accumulator built in. Vivado only maps it there when asked
//     with (* use_dsp = "yes" *); by default it builds an 8x8 multiply from LUTs (see README).
module mac_int8 (
    input  logic               clk, // fxl: a "port", clk from external source
    input  logic               rst,
    input  logic               in_valid,
    input  logic               clear,      // with in_valid: start a new sum with this product
    input  logic signed [7:0]  a,
    input  logic signed [7:0]  b,
    output logic signed [31:0] acc
);
    logic signed [15:0] prod;
    logic signed [31:0] prod_ext;
    logic signed [31:0] base;   // running sum so far

    // fxl: wire lefthand signals to the output on the right
    assign prod     = a * b;                       // signed x signed -> 16-bit signed
    assign prod_ext = {{16{prod[15]}}, prod};      // explicit sign extension to 32 bits
    assign base     = clear ? 32'sd0 : acc;     // fxl: from acc, or 32bit signed zeros if "clear"

    // fxl: clock out the result ... 
    //  always_ff means "this block always runs, and describes flipflops
    always_ff @(posedge clk) begin
        if (rst) begin
            acc <= '0;
        end else if (in_valid) begin
            acc <= base + prod_ext;
        end
    end
endmodule
