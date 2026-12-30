// Lab 10: N x N Weight-Stationary Systolic GEMM Array (TPU-style, for prefill & batched decode).
//
// Computes Y[t, n] = sum_{k=0}^{N-1} X[t, k] * W[n, k]  (Y = X @ W^T, matching PyTorch nn.Linear
// and Labs 3-9's y = W x convention: each row W[n, :] is output neuron n's weight vector).
//
//   Physical mapping onto the N x N PE grid (row k = input channel, col n = output neuron):
//     * PE column n holds weight row W[n, 0..N-1] vertically (PE[k][n].w_reg = W[n, k]),
//       accumulating Y[t, n] top -> bottom along vertical FPGA DSP cascade columns.
//     * PE row k streams activation element X[t, k] left -> right across all N output neurons.
//
//   1. Weight load phase (N cycles with load_w = 1, in_valid = 0):
//      Feed W column by column from k = N-1 down to 0 (= rows of W^T bottom-to-top) on w_in:
//      cycle 0: W[:, N-1], ..., cycle N-1: W[:, 0].
//      Weights shift vertically top -> bottom into PE[k][n].w_reg = W[n, k] with zero broadcast.
//
//   2. Compute phase (load_w = 0, valid/ready streaming):
//      Present one full input vector X[t, 0..N-1] per beat on in_a.
//      * Triangular input skew registers delay row k by k cycles so X[t, k] meets the matching
//        partial sum at PE[k][n] on cycle (t + k + n).
//      * Triangular output deskew registers delay column n by (N - 1 - n) cycles so all N
//        outputs Y[t, 0..N-1] emerge aligned on the same cycle.
//      * Latency: 2*N - 1 cycles. Steady-state throughput: 1 vector/cycle = N*N MACs/cycle.
//      * Backpressure: global stall (advance = !(out_valid && !out_ready)), matching Labs 2-3.
module systolic_gemm #(
    parameter int N       = 4,                  // array dimension: N x N PEs (N^2 MACs/cycle)
    parameter int W_BITS  = 8,                  // weight bit width: 4 (W4A8) or 8 (W8A8)
    parameter int ACC_W   = 32,                 // output partial-sum bit width
    parameter bit USE_DSP = 1'b0                // 0: LUT+CARRY8 PEs, 1: 1 DSP48E2/PE
) (
    input  logic                  clk,
    input  logic                  rst,
    // weight shift-load interface (feeds W[:, k] = row k of W^T, from k = N-1 down to 0)
    input  logic                  load_w,
    input  logic [W_BITS*N-1:0]   w_in,         // col n = w_in[W_BITS*n +: W_BITS] = W[n, k]
    // activation input stream: one K=N token vector per beat
    input  logic                  in_valid,
    output logic                  in_ready,
    input  logic [8*N-1:0]        in_a,         // row k = in_a[8*k +: 8] = X[t, k], signed int8
    // output stream: one N_out=N result vector per beat (aligned across all N columns)
    output logic                  out_valid,
    input  logic                  out_ready,
    output logic [ACC_W*N-1:0]    out_y         // col n = out_y[ACC_W*n +: ACC_W] = Y[t, n]
);
    localparam int LAT = 2 * N - 1;             // total pipeline latency in cycles

    // ------------------------------------------------------------------ flow control
    logic advance;
    assign advance  = !(out_valid && !out_ready);
    assign in_ready = advance && !load_w;

    // ------------------------------------------------------------------ input skew (row r: r cycles)
    logic signed [7:0] a_skew [N];

    for (genvar r = 0; r < N; r++) begin : g_in_skew
        if (r == 0) begin : g_zero
            assign a_skew[0] = $signed(in_a[7:0]);
        end else begin : g_delay
            logic signed [7:0] sr [r];
            always_ff @(posedge clk) begin
                if (rst) begin
                    for (int i = 0; i < r; i++) sr[i] <= '0;
                end else if (advance && !load_w) begin
                    sr[0] <= $signed(in_a[8*r +: 8]);
                    for (int i = 1; i < r; i++) sr[i] <= sr[i-1];
                end
            end
            assign a_skew[r] = sr[r-1];
        end
    end

    // ------------------------------------------------------------------ N x N systolic PE grid
    // Interconnect grids:
    //   a_grid[r][c] : activation entering PE[r][c] from the left   (c = 0..N)
    //   p_grid[r][c] : partial sum entering PE[r][c] from the top   (r = 0..N)
    //   w_grid[r][c] : weight shifting into PE[r][c] from the top   (r = 0..N)
    logic signed [7:0]         a_grid [N][N+1];
    logic signed [ACC_W-1:0]   p_grid [N+1][N];
    logic signed [W_BITS-1:0]  w_grid [N+1][N];

    for (genvar r = 0; r < N; r++) begin : g_left_edge
        assign a_grid[r][0] = a_skew[r];
    end
    for (genvar c = 0; c < N; c++) begin : g_top_edge
        assign p_grid[0][c] = '0;
        assign w_grid[0][c] = $signed(w_in[W_BITS*c +: W_BITS]);
    end

    for (genvar r = 0; r < N; r++) begin : g_row
        for (genvar c = 0; c < N; c++) begin : g_col
            pe_ws #(
                .W_BITS  (W_BITS),
                .ACC_W   (ACC_W),
                .USE_DSP (USE_DSP)
            ) u_pe (
                .clk    (clk),
                .rst    (rst),
                .load_w (load_w),
                .advance(advance),
                .w_in   (w_grid[r][c]),
                .w_out  (w_grid[r+1][c]),
                .a_in   (a_grid[r][c]),
                .a_out  (a_grid[r][c+1]),
                .p_in   (p_grid[r][c]),
                .p_out  (p_grid[r+1][c])
            );
        end
    end

    // ------------------------------------------------------------------ output deskew (col c: N-1-c cycles)
    for (genvar c = 0; c < N; c++) begin : g_out_deskew
        localparam int D = N - 1 - c;
        if (D == 0) begin : g_zero
            assign out_y[ACC_W*c +: ACC_W] = p_grid[N][c];
        end else begin : g_delay
            logic signed [ACC_W-1:0] sr [D];
            always_ff @(posedge clk) begin
                if (rst) begin
                    for (int i = 0; i < D; i++) sr[i] <= '0;
                end else if (advance && !load_w) begin
                    sr[0] <= p_grid[N][c];
                    for (int i = 1; i < D; i++) sr[i] <= sr[i-1];
                end
            end
            assign out_y[ACC_W*c +: ACC_W] = sr[D-1];
        end
    end

    // ------------------------------------------------------------------ valid pipeline (LAT = 2N-1)
    logic [LAT-1:0] v_pipe;
    always_ff @(posedge clk) begin
        if (rst) begin
            v_pipe <= '0;
        end else if (advance && !load_w) begin
            v_pipe <= {v_pipe[LAT-2:0], in_valid};
        end
    end
    assign out_valid = v_pipe[LAT-1];
endmodule
