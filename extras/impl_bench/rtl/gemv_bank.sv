// A Vivado compile-time benchmark, not a useful circuit.
//
// N copies of the Lab 3 GEMV engine, each fed by its own 64-bit LFSR so synthesis cannot
// constant-fold anything, with every output folded into a systolic XOR chain so trimming
// cannot remove anything. One N knob scales the design from a speck to most of the device;
// the interesting outputs are Vivado's wall time and peak memory per stage, not the circuit.
//
// The fold chain is one 48-bit XOR per stage (engine i's result into stage i's register),
// so the harness adds no long paths of its own: the critical path stays inside the engines,
// as in Lab 6, no matter how large N gets.
module gemv_bank #(
    parameter int N = 16,                       // number of engine instances
    parameter int P = 16                        // lanes per engine (gemv_w4a8's P)
) (
    input  logic clk,
    input  logic rst,
    output logic out                            // XOR of every fold register: keeps it all alive
);
    localparam int ACC_W = 48;
    localparam int AREP  = (8 * P + 63) / 64;   // 64-bit LFSR replications to fill the act bus
    localparam int WREP  = (4 * P + 63) / 64;   // ... and the weight bus

    logic [N-1:0][ACC_W-1:0] fold_q;

    for (genvar i = 0; i < N; i++) begin : g_eng
        // one maximal-length 64-bit LFSR per engine (taps 64,63,61,60), distinct odd seed
        localparam logic [63:0] SEED = 64'h9E37_79B9_7F4A_7C15 * 64'(i + 1);
        logic [63:0] lfsr;
        always_ff @(posedge clk) begin
            if (rst) lfsr <= SEED;
            else     lfsr <= {lfsr[62:0], lfsr[63] ^ lfsr[62] ^ lfsr[60] ^ lfsr[59]};
        end

        logic [64*AREP-1:0] arnd;
        logic [64*WREP-1:0] wrnd;
        assign arnd = {AREP{lfsr}};
        assign wrnd = {WREP{lfsr}};

        logic                     w_ready, y_valid;
        logic signed [ACC_W-1:0]  y_data;
        gemv_w4a8 #(.P(P)) u_gemv (
            .clk      (clk),
            .rst      (rst),
            .clear    (1'b0),
            .cfg_k_beats   (8'd8),
            .cfg_g_beats   (8'd4),
            .act_we   (lfsr[1]),
            .act_addr (lfsr[5:2]),
            .act_wdata(arnd[8*P-1:0]),
            .w_valid  (w_ready),                // fire on every cycle the engine can accept
            .w_ready  (w_ready),
            .w_data   (wrnd[4*P-1:0]),
            .w_scale  (lfsr[15:0]),
            .y_valid  (y_valid),
            .y_ready  (lfsr[0]),                // varying backpressure
            .y_data   (y_data)
        );

        // systolic fold: one XOR deep per stage, never a wide reduction
        logic [ACC_W-1:0] prev;
        if (i == 0) begin : g_head
            assign prev = '0;
        end else begin : g_link
            assign prev = fold_q[i-1];
        end
        always_ff @(posedge clk) begin
            if (rst) fold_q[i] <= '0;
            else     fold_q[i] <= prev ^ (y_valid ? unsigned'(y_data) : '0);
        end
    end

    logic out_q;
    always_ff @(posedge clk) begin
        if (rst) out_q <= 1'b0;
        else     out_q <= ^fold_q[N-1];
    end
    assign out = out_q;
endmodule
