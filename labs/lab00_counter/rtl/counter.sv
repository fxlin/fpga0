// Lab 0: the "hello world" of hardware: a counter.
//
// Two kinds of logic exist in every synchronous design:
//   * sequential (always_ff): flip-flops that update only on the rising clock edge
//   * combinational (assign / always_comb): pure functions of current signal values,
//     recomputed instantly whenever an input changes (in hardware: gates/LUTs)
//   fxl: below "count" is ff, "wrap" is combinational... 
module counter #(
    parameter int WIDTH = 8                 // elaboration-time constant, like a C++ template arg
) (
    input  logic             clk,
    input  logic             rst,           // synchronous, active-high reset
    input  logic             en,            // count only when en == 1
    output logic [WIDTH-1:0] count,
    output logic             wrap           // high during the cycle in which count will wrap to 0
);
    // Sequential: this block describes WIDTH flip-flops plus an adder in front of them.
    // `<=` is a non-blocking assignment: every always_ff block in the design samples its
    // inputs at the edge, then all registers update together. Always use <= in always_ff.
    always_ff @(posedge clk) begin
        if (rst) begin
            count <= '0;                    // '0 = "all zeros, whatever the width"
        end else if (en) begin
            count <= count + 1'b1;          // wraps naturally: 8'hFF + 1 = 8'h00
        end
    end

    // Combinational: no clock. This is a comparator (an AND of WIDTH bits) and an AND gate.
    assign wrap = en && (count == {WIDTH{1'b1}});
endmodule
