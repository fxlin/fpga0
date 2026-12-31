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
    parameter int N            = 4,             // array dimension: N x N PEs (N^2 MACs/cycle)
    parameter int W_BITS       = 8,             // weight bit width: 4 (W4A8) or 8 (W8A8)
    parameter int ACC_W        = 32,            // output partial-sum bit width
    parameter bit USE_DSP      = 1'b0,          // 0: LUT+CARRY8 PEs, 1: 1 DSP48E2/PE
    parameter bit PIPE_CTRL    = 1'b0,          // 1: 2-stage replicated rst/load_w/comp_en tree (out_ready=1)
    parameter bit DOUBLE_BUF_W = 1'b0           // 1: background w_shadow load + diagonal wave pre-swap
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
    output logic [ACC_W*N-1:0]    out_y,        // col n = out_y[ACC_W*n +: ACC_W] = Y[t, n]
    // double-buffer pre-swap pulse (asserted 1 cycle before token 0 of a new tile enters in_a)
    input  logic                  in_swap = 1'b0
);
    localparam int LAT            = 2 * N - 1;  // systolic wavefront latency in cycles
    localparam int N_RGRP         = (N >= 16) ? (N / 16) : 1;
    localparam int ROWS_PER_RGRP  = N / N_RGRP;
    localparam int N_CLUST        = (N >= 8)  ? 8 : N;
    localparam int COLS_PER_CLUST = N / N_CLUST;

    // ------------------------------------------------------------------ flow control & fanout tree
    logic advance;
    assign advance  = !(out_valid && !out_ready);
    assign in_ready = DOUBLE_BUF_W ? advance : (advance && !load_w);

    logic                 rst_eff     [N_RGRP][N];
    logic                 load_w_eff  [N_RGRP][N];
    logic                 comp_en_eff [N_RGRP][N];
    logic [W_BITS*N-1:0]  w_in_eff;
    logic [8*N-1:0]       in_a_eff;
    logic                 in_valid_eff;
    logic                 in_swap_eff;

    if (PIPE_CTRL) begin : g_pipe_ctrl
        // 2-level registered broadcast tree (max 16 PEs/leaf FF) + aligned edge-data pipeline.
        // Eliminates cross-SLR high-fanout nets on rst, load_w, and DSP48E2 CE at N=32/64.
        (* dont_touch = "true" *) logic [N_CLUST-1:0] rst_l1, comp_en_l1;
        (* dont_touch = "true" *) logic               rst_l2     [N_RGRP][N];
        (* dont_touch = "true" *) logic               load_w_l2  [N_RGRP][N];
        (* dont_touch = "true" *) logic               comp_en_l2 [N_RGRP][N];

        logic [W_BITS*N-1:0] w_in_d1, w_in_d2;
        logic [8*N-1:0]      in_a_d1, in_a_d2;
        logic                in_valid_d1, in_valid_d2;
        logic                in_swap_d1,  in_swap_d2;

        always_ff @(posedge clk) begin
            rst_l1      <= {N_CLUST{rst}};
            comp_en_l1  <= {N_CLUST{rst ? 1'b0 : (DOUBLE_BUF_W ? 1'b1 : !load_w)}};
            w_in_d1     <= w_in;
            w_in_d2     <= w_in_d1;
            in_a_d1     <= in_a;
            in_a_d2     <= in_a_d1;
            in_valid_d1 <= rst ? 1'b0 : in_valid;
            in_valid_d2 <= rst_l1[0] ? 1'b0 : in_valid_d1;
            in_swap_d1  <= rst ? 1'b0 : in_swap;
            in_swap_d2  <= rst_l1[0] ? 1'b0 : in_swap_d1;

            for (int rg = 0; rg < N_RGRP; rg++) begin
                for (int c = 0; c < N; c++) begin
                    rst_l2[rg][c]     <= rst_l1[c / COLS_PER_CLUST];
                    comp_en_l2[rg][c] <= comp_en_l1[c / COLS_PER_CLUST];
                end
            end
        end

        if (DOUBLE_BUF_W) begin : g_lw_col_skew
            // Column-skewed load_w (2+c cycles) matching diagonal swap wave (r+c):
            // lets column c start loading w_shadow at swap+N+1+c, cutting min tile cadence
            // from 3N to 2N+2 while removing horizontal load_w fanout.
            logic load_w_d1;
            logic [N-1:0] load_w_skew;

            always_ff @(posedge clk) begin
                load_w_d1 <= rst ? 1'b0 : load_w;
                for (int c = 1; c < N; c++) begin
                    load_w_skew[c] <= rst_l1[0] ? 1'b0 : load_w_skew[c-1];
                end
                for (int rg = 0; rg < N_RGRP; rg++) begin
                    for (int c = 0; c < N; c++) begin
                        load_w_l2[rg][c] <= (c == 0) ? load_w_d1 : load_w_skew[c];
                    end
                end
            end
            assign load_w_skew[0] = load_w_d1;
        end else begin : g_lw_bcast
            (* dont_touch = "true" *) logic [N_CLUST-1:0] load_w_l1;
            always_ff @(posedge clk) begin
                load_w_l1 <= {N_CLUST{rst ? 1'b0 : load_w}};
                for (int rg = 0; rg < N_RGRP; rg++) begin
                    for (int c = 0; c < N; c++) begin
                        load_w_l2[rg][c] <= load_w_l1[c / COLS_PER_CLUST];
                    end
                end
            end
        end

        for (genvar rg = 0; rg < N_RGRP; rg++) begin : g_rg_map
            for (genvar c = 0; c < N; c++) begin : g_c_map
                assign rst_eff[rg][c]     = rst_l2[rg][c];
                assign load_w_eff[rg][c]  = load_w_l2[rg][c];
                assign comp_en_eff[rg][c] = comp_en_l2[rg][c];
            end
        end
        assign w_in_eff     = w_in_d2;
        assign in_a_eff     = in_a_d2;
        assign in_valid_eff = in_valid_d2;
        assign in_swap_eff  = in_swap_d2;
    end else begin : g_direct_ctrl
        wire comp_en_raw = DOUBLE_BUF_W ? advance : (advance && !load_w);
        if (DOUBLE_BUF_W) begin : g_lw_col_skew_dir
            logic [N-1:0] load_w_skew;
            assign load_w_skew[0] = load_w;
            always_ff @(posedge clk) begin
                for (int c = 1; c < N; c++) begin
                    load_w_skew[c] <= rst ? 1'b0 : load_w_skew[c-1];
                end
            end
            for (genvar rg = 0; rg < N_RGRP; rg++) begin : g_rg_map
                for (genvar c = 0; c < N; c++) begin : g_c_map
                    assign rst_eff[rg][c]     = rst;
                    assign load_w_eff[rg][c]  = load_w_skew[c];
                    assign comp_en_eff[rg][c] = comp_en_raw;
                end
            end
        end else begin : g_lw_direct
            for (genvar rg = 0; rg < N_RGRP; rg++) begin : g_rg_map
                for (genvar c = 0; c < N; c++) begin : g_c_map
                    assign rst_eff[rg][c]     = rst;
                    assign load_w_eff[rg][c]  = load_w;
                    assign comp_en_eff[rg][c] = comp_en_raw;
                end
            end
        end
        assign w_in_eff     = w_in;
        assign in_a_eff     = in_a;
        assign in_valid_eff = in_valid;
        assign in_swap_eff  = in_swap;
    end

    // ------------------------------------------------------------------ input skew (row r: r cycles)
    logic signed [7:0] a_skew    [N];
    logic              swap_skew [N];

    for (genvar r = 0; r < N; r++) begin : g_in_skew
        if (r == 0) begin : g_zero
            assign a_skew[0]    = $signed(in_a_eff[7:0]);
            assign swap_skew[0] = DOUBLE_BUF_W ? in_swap_eff : 1'b0;
        end else begin : g_delay
            logic signed [7:0] sr [r];
            always_ff @(posedge clk) begin
                if (rst_eff[r / ROWS_PER_RGRP][0]) begin
                    for (int i = 0; i < r; i++) sr[i] <= '0;
                end else if (comp_en_eff[r / ROWS_PER_RGRP][0]) begin
                    sr[0] <= $signed(in_a_eff[8*r +: 8]);
                    for (int i = 1; i < r; i++) sr[i] <= sr[i-1];
                end
            end
            assign a_skew[r] = sr[r-1];

            if (DOUBLE_BUF_W) begin : g_swap_sr
                if (r == 1) begin : g_sw1
                    logic sw_sr;
                    always_ff @(posedge clk) begin
                        if (rst_eff[r / ROWS_PER_RGRP][0]) sw_sr <= 1'b0;
                        else if (comp_en_eff[r / ROWS_PER_RGRP][0]) sw_sr <= in_swap_eff;
                    end
                    assign swap_skew[r] = sw_sr;
                end else begin : g_swn
                    logic [r-1:0] sw_sr;
                    always_ff @(posedge clk) begin
                        if (rst_eff[r / ROWS_PER_RGRP][0]) sw_sr <= '0;
                        else if (comp_en_eff[r / ROWS_PER_RGRP][0])
                            sw_sr <= {sw_sr[r-2:0], in_swap_eff};
                    end
                    assign swap_skew[r] = sw_sr[r-1];
                end
            end else begin : g_no_swap_sr
                assign swap_skew[r] = 1'b0;
            end
        end
    end

    wire _unused_swap_eff = &{1'b0, in_swap_eff};

    // ------------------------------------------------------------------ N x N systolic PE grid
    // Interconnect grids:
    //   a_grid[r][c]    : activation entering PE[r][c] from the left   (c = 0..N)
    //   swap_grid[r][c] : pre-swap pulse entering PE[r][c] from left   (c = 0..N)
    //   p_grid[r][c]    : partial sum entering PE[r][c] from the top   (r = 0..N)
    //   w_grid[r][c]    : weight shifting into PE[r][c] from the top   (r = 0..N)
    logic signed [7:0]         a_grid    [N][N+1];
    logic                      swap_grid [N][N+1];
    logic signed [ACC_W-1:0]   p_grid    [N+1][N];
    logic signed [W_BITS-1:0]  w_grid    [N+1][N];

    for (genvar r = 0; r < N; r++) begin : g_left_edge
        assign a_grid[r][0]    = a_skew[r];
        assign swap_grid[r][0] = swap_skew[r];
    end
    for (genvar c = 0; c < N; c++) begin : g_top_edge
        assign p_grid[0][c] = '0;
        if (DOUBLE_BUF_W && (c > 0)) begin : g_w_skew
            // Delay w_in[c] by c cycles to align with load_w_skew[c]. No reset so Vivado maps
            // this cleanly to SRL16E/SRLC32E shift registers (~256 LUTs at N=32).
            logic signed [W_BITS-1:0] w_sr [c];
            always_ff @(posedge clk) begin
                w_sr[0] <= $signed(w_in_eff[W_BITS*c +: W_BITS]);
                for (int i = 1; i < c; i++) w_sr[i] <= w_sr[i-1];
            end
            assign w_grid[0][c] = w_sr[c-1];
        end else begin : g_w_direct
            assign w_grid[0][c] = $signed(w_in_eff[W_BITS*c +: W_BITS]);
        end
    end

    for (genvar r = 0; r < N; r++) begin : g_row
        for (genvar c = 0; c < N; c++) begin : g_col
            pe_ws #(
                .W_BITS       (W_BITS),
                .ACC_W        (ACC_W),
                .USE_DSP      (USE_DSP),
                .DOUBLE_BUF_W (DOUBLE_BUF_W)
            ) u_pe (
                .clk     (clk),
                .rst     (rst_eff[r / ROWS_PER_RGRP][c]),
                .load_w  (load_w_eff[r / ROWS_PER_RGRP][c]),
                .comp_en (comp_en_eff[r / ROWS_PER_RGRP][c]),
                .swap_in (swap_grid[r][c]),
                .swap_out(swap_grid[r][c+1]),
                .w_in    (w_grid[r][c]),
                .w_out   (w_grid[r+1][c]),
                .a_in    (a_grid[r][c]),
                .a_out   (a_grid[r][c+1]),
                .p_in    (p_grid[r][c]),
                .p_out   (p_grid[r+1][c])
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
                if (rst_eff[N_RGRP - 1][c]) begin
                    for (int i = 0; i < D; i++) sr[i] <= '0;
                end else if (comp_en_eff[N_RGRP - 1][c]) begin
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
        if (rst_eff[0][0]) begin
            v_pipe <= '0;
        end else if (comp_en_eff[0][0]) begin
            v_pipe <= {v_pipe[LAT-2:0], in_valid_eff};
        end
    end
    assign out_valid = v_pipe[LAT-1];
endmodule
