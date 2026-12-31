// Lab 10: Weight-Stationary Processing Element (PE) for a 2D systolic GEMM array.
//
// Each PE holds one stationary signed weight (w_reg, W_BITS wide: 4 for W4A8 or 8 for W8A8)
// and performs one signed int8 x int{W_BITS} MAC per active cycle, forwarding activations
// horizontally (left -> right) and partial sums vertically (top -> bottom) strictly to its
// immediate neighbors:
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
// USE_DSP=0 maps MACs into LUTs+CARRY8 (area-efficient for W4A8); USE_DSP=1 maps 1 DSP48E2/PE.
// DOUBLE_BUF_W=1 adds a background weight shadow register (w_shadow) so the next tile shifts
// top -> bottom concurrently with compute, and a diagonal pre-swap pulse (swap_in, riding
// alongside a_in) atomically latches w_reg <= w_shadow on the last token of the prior tile
// with zero combinational mux on the MAC multiplier input.
module pe_ws #(
    parameter int W_BITS       = 8,     // weight bit width: 4 (W4A8) or 8 (W8A8)
    parameter int ACC_W        = 32,    // vertical partial-sum bit width
    parameter bit USE_DSP      = 1'b0,  // 0: LUT+CARRY8 MACs, 1: 1 DSP48E2 per PE
    parameter bit DOUBLE_BUF_W = 1'b0   // 1: background w_shadow shift + diagonal swap_in
) (
    input  logic                      clk,
    input  logic                      rst,
    input  logic                      load_w,   // 1: shift weights top -> bottom (w_shadow if DBUF)
    input  logic                      comp_en,  // 1: advance datapath
    input  logic                      swap_in,  // DBUF: latch w_reg <= w_shadow at this posedge
    output logic                      swap_out, // DBUF: horizontal hop aligned with a_out
    input  logic signed [W_BITS-1:0]  w_in,
    output logic signed [W_BITS-1:0]  w_out,
    input  logic signed [7:0]         a_in,
    output logic signed [7:0]         a_out,
    input  logic signed [ACC_W-1:0]   p_in,
    output logic signed [ACC_W-1:0]   p_out
);
    localparam int PW = W_BITS + 8;

    logic signed [W_BITS-1:0]  w_reg;
    logic signed [ACC_W-1:0]   p_next;

    if (USE_DSP) begin : g_dsp
        (* use_dsp = "yes" *) logic signed [PW-1:0]    prod;
        (* use_dsp = "yes" *) logic signed [ACC_W-1:0] p_sum;
        assign prod   = a_in * w_reg;
        assign p_sum  = p_in + {{(ACC_W-PW){prod[PW-1]}}, prod};
        assign p_next = p_sum;
    end else begin : g_lut
        (* use_dsp = "no" *)  logic signed [PW-1:0]    prod;
        (* use_dsp = "no" *)  logic signed [ACC_W-1:0] p_sum;
        assign prod   = a_in * w_reg;
        assign p_sum  = p_in + {{(ACC_W-PW){prod[PW-1]}}, prod};
        assign p_next = p_sum;
    end

    if (DOUBLE_BUF_W) begin : g_dbuf
        logic signed [W_BITS-1:0] w_shadow;

        assign w_out = w_shadow;

        always_ff @(posedge clk) begin
            if (rst) begin
                w_shadow <= '0;
            end else if (load_w) begin
                w_shadow <= w_in;       // background vertical shift-chain weight load
            end
        end

        always_ff @(posedge clk) begin
            if (rst) begin
                w_reg    <= '0;
                swap_out <= 1'b0;
            end else if (comp_en) begin
                if (swap_in) w_reg <= w_shadow; // zero-mux pre-swap for next cycle's token 0
                swap_out <= swap_in;
            end
        end
    end else begin : g_sbuf
        wire _unused_swap = &{1'b0, swap_in};
        assign w_out    = w_reg;
        assign swap_out = 1'b0;

        always_ff @(posedge clk) begin
            if (rst) begin
                w_reg <= '0;
            end else if (load_w) begin
                w_reg <= w_in;          // vertical shift-chain weight load
            end
        end
    end

    always_ff @(posedge clk) begin
        if (rst) begin
            a_out <= '0;
            p_out <= '0;
        end else if (comp_en) begin
            a_out <= a_in;              // horizontal hop (left -> right)
            p_out <= p_next;            // vertical MAC cascade (top -> bottom)
        end
    end
endmodule
