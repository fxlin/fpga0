// Lab 6: a timing harness so place-and-route can measure the GEMV engine's maximum clock.
//
// The engine has ~280 I/O bits, more than a small FPGA package has pins. P&R also needs the
// engine's inputs to come from somewhere and its outputs to go somewhere, or synthesis deletes
// the logic as unused. Standard trick: feed the inputs from an on-chip pseudo-random generator
// (an LFSR) and fold all outputs into one register driving a single pin. Every path inside
// the engine is then a real register-to-register path that the timing analyzer reports on.
module timing_harness #(
    parameter int P        = 16,
    parameter bit REG_PROD = 1
) (
    input  logic clk,
    input  logic rst,
    output logic out_bit
);
    // 64-bit Fibonacci LFSR (taps 64, 63, 61, 60): new pseudo-random bits every cycle.
    logic [63:0] lfsr;
    always_ff @(posedge clk) begin
        if (rst) lfsr <= 64'h1;
        else     lfsr <= {lfsr[62:0], lfsr[63] ^ lfsr[62] ^ lfsr[60] ^ lfsr[59]};
    end

    // Spread the 64 random bits over the wide input buses.
    logic [4*P-1:0] w_data;
    logic [8*P-1:0] act_wdata;
    for (genvar i = 0; i < 4*P; i++) begin : g_w
        assign w_data[i] = lfsr[(i * 7) % 64];
    end
    for (genvar i = 0; i < 8*P; i++) begin : g_a
        assign act_wdata[i] = lfsr[(i * 13 + 5) % 64];
    end

    logic        y_valid;
    logic [47:0] y_data;
    gemv_w4a8 #(.P(P), .MAX_K_BEATS(16), .REG_PROD(REG_PROD)) u_engine (
        .clk, .rst,
        .clear    (1'b0),
        .cfg_k_beats   (8'd16),
        .cfg_g_beats   (8'd2),
        .act_we   (lfsr[3]),
        .act_addr (lfsr[7:4]),
        .act_wdata,
        .w_valid  (1'b1),
        .w_ready  (),
        .w_data,
        .w_scale  (lfsr[47:32]),
        .y_valid,
        .y_ready  (1'b1),
        .y_data
    );

    always_ff @(posedge clk) begin
        if (y_valid) out_bit <= ^y_data;    // XOR-reduce: every output bit stays "used"
    end
endmodule
