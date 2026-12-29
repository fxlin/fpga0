// Lab 10: Weight-Stationary Processing Element (PE) for a 2D systolic GEMM array.
//
// Each PE holds one stationary int8 weight (w_reg) and performs one signed int8 x int8 MAC
// per active cycle, forwarding activations horizontally (left -> right) and partial sums
// vertically (top -> bottom) strictly to its immediate neighbors:
//
//                       w_in, p_in (from PE above)
//                             │
//                             ▼
//                 ┌───────────────────────┐
//   a_in (left) ─►│  w_reg (stationary)   ├─► a_out (right, 1 cycle later)
//                 │  p_out <= p_in + a*w  │
//                 └───────────┬───────────┘
//                             │
//                             ▼
//                       w_out, p_out (to PE below)
//
// Zero wide broadcast buses, zero global adder trees: every wire is a single registered hop
// to an adjacent PE, so critical-path delay stays constant as the array scales.
module pe_ws #(
    parameter int ACC_W = 32
) (
    input  logic                    clk,
    input  logic                    rst,
    input  logic                    load_w,     // 1: shift stationary weights top -> bottom
    input  logic                    advance,    // 1: pipeline advances (backpressure freeze when 0)
    input  logic signed [7:0]       w_in,
    output logic signed [7:0]       w_out,
    input  logic signed [7:0]       a_in,
    output logic signed [7:0]       a_out,
    input  logic signed [ACC_W-1:0] p_in,
    output logic signed [ACC_W-1:0] p_out
);
    logic signed [7:0]         w_reg;
    logic signed [15:0]        prod;
    logic signed [ACC_W-1:0]   prod_ext;

    assign w_out    = w_reg;
    assign prod     = a_in * w_reg;                           // signed int8 x int8 -> int16
    assign prod_ext = {{(ACC_W-16){prod[15]}}, prod};         // explicit sign extension

    always_ff @(posedge clk) begin
        if (rst) begin
            w_reg <= '0;
            a_out <= '0;
            p_out <= '0;
        end else if (load_w) begin
            w_reg <= w_in;                                    // vertical shift-chain weight load
        end else if (advance) begin
            a_out <= a_in;                                    // horizontal hop (left -> right)
            p_out <= p_in + prod_ext;                         // vertical MAC cascade (top -> bottom)
        end
    end
endmodule
