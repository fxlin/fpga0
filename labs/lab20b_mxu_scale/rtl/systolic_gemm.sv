// Lab 20b: Parameterized N x N (or N x 2N Packed) Weight-Stationary Systolic MXU Array.
//
// Builds on Lab 20's wave-pipelined double-buffered MXU with:
//   * PACK_W2 = 1 (default when USE_DSP=1): each physical DSP column holds two 4-bit weights
//     (w1, w0) per PE, turning an N x N DSP grid into an N x 2N logical W4A8 systolic array
//     (2x MACs/cycle with 0 extra PE DSPs and identical T >= 2N + 2 tile cadence).
//     At the bottom of each column, a single sign-borrow fix unpacks the 36-bit cascade into
//     two exact signed OUT_W-bit partial sums:
//       S0 = sign_ext(raw[17:0]),  S1 = sign_ext(raw[35:18]) + raw[17]
//   * PIPE_MREG = 1 (default when USE_DSP=1): enables DSP48E2 MREG (2-cycle MAC), adding +1
//     cycle to LAT (2N instead of 2N-1) with zero extra input/output skew registers.
//   * Runtime W8A8 mode (mode_w8=1, SUPPORT_W8=1): drives N unpacked int8 columns into the
//     lower N lanes of out_y (bits [0 .. OUT_W*N-1]).
module systolic_gemm #(
    parameter int N            = 4,             // physical PE grid: N rows x N columns
    parameter int W_BITS       = 8,             // shift-chain width per physical column (4 or 8)
    parameter int OUT_W        = 24,            // unpacked output partial-sum width per lane
    parameter bit USE_DSP      = 1'b1,          // 0: LUT+CARRY8 PEs, 1: 1 DSP48E2/PE
    parameter bit PIPE_CTRL    = 1'b0,          // 1: 2-stage replicated control tree (out_ready=1)
    parameter bit DOUBLE_BUF_W = 1'b0,          // 1: background w_shadow load + diagonal swap
    parameter bit PACK_W2      = USE_DSP,       // 1: 2x W4A8 weight packing (M_LANES = 2*N)
    parameter bit SUPPORT_W8   = USE_DSP,       // 1: runtime W8A8 mode (mode_w8=1 -> N lanes)
    parameter bit PIPE_MREG    = USE_DSP,       // 1: 2-cycle DSP48E2 MREG + PREG
    localparam int M_LANES     = PACK_W2 ? (2 * N) : N
) (
    input  logic                     clk,
    input  logic                     rst,
    input  logic                     mode_w8   = 1'b0,
    // weight shift-load interface: k = N-1 down to 0, W_BITS*N bits per beat
    //   PACK_W2=1, mode_w8=0: byte c = {W[2c+1, k][3:0], W[2c, k][3:0]}
    //   PACK_W2=1, mode_w8=1: byte c = W[c, k][7:0]
    input  logic                     load_w,
    input  logic [W_BITS*N-1:0]      w_in,
    // activation input stream: one K=N token vector per beat
    input  logic                     in_valid,
    output logic                     in_ready,
    input  logic [8*N-1:0]           in_a,
    // unpacked output stream: M_LANES results of OUT_W bits each
    output logic                     out_valid,
    input  logic                     out_ready,
    output logic [OUT_W*M_LANES-1:0] out_y,
    // double-buffer pre-swap pulse (asserted on last token of outgoing tile)
    input  logic                     in_swap   = 1'b0
);
    localparam int PE_ACC_W       = PACK_W2 ? 36 : OUT_W;
    localparam int LAT            = 2 * N - 1 + int'(PIPE_MREG);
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
    logic                 mode_w8_eff [N_RGRP][N];
    logic [W_BITS*N-1:0]  w_in_eff;
    logic [8*N-1:0]       in_a_eff;
    logic                 in_valid_eff;
    logic                 in_swap_eff;

    if (PIPE_CTRL) begin : g_pipe_ctrl
        (* dont_touch = "true" *) logic [N_CLUST-1:0] rst_l1, comp_en_l1, mode_w8_l1;
        (* dont_touch = "true" *) logic               rst_l2     [N_RGRP][N];
        (* dont_touch = "true" *) logic               load_w_l2  [N_RGRP][N];
        (* dont_touch = "true" *) logic               comp_en_l2 [N_RGRP][N];
        (* dont_touch = "true" *) logic               mode_w8_l2 [N_RGRP][N];

        logic [W_BITS*N-1:0] w_in_d1, w_in_d2;
        logic [8*N-1:0]      in_a_d1, in_a_d2;
        logic                in_valid_d1, in_valid_d2;
        logic                in_swap_d1,  in_swap_d2;

        always_ff @(posedge clk) begin
            rst_l1      <= {N_CLUST{rst}};
            comp_en_l1  <= {N_CLUST{rst ? 1'b0 : (DOUBLE_BUF_W ? 1'b1 : !load_w)}};
            mode_w8_l1  <= {N_CLUST{SUPPORT_W8 && mode_w8}};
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
                    mode_w8_l2[rg][c] <= mode_w8_l1[c / COLS_PER_CLUST];
                end
            end
        end

        if (DOUBLE_BUF_W) begin : g_lw_col_skew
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
                assign mode_w8_eff[rg][c] = mode_w8_l2[rg][c];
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
                    assign mode_w8_eff[rg][c] = SUPPORT_W8 && mode_w8;
                end
            end
        end else begin : g_lw_direct
            for (genvar rg = 0; rg < N_RGRP; rg++) begin : g_rg_map
                for (genvar c = 0; c < N; c++) begin : g_c_map
                    assign rst_eff[rg][c]     = rst;
                    assign load_w_eff[rg][c]  = load_w;
                    assign comp_en_eff[rg][c] = comp_en_raw;
                    assign mode_w8_eff[rg][c] = SUPPORT_W8 && mode_w8;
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
    logic signed [7:0]          a_grid    [N][N+1];
    logic                       swap_grid [N][N+1];
    logic signed [PE_ACC_W-1:0] p_grid    [N+1][N];
    logic signed [W_BITS-1:0]   w_grid    [N+1][N];

    for (genvar r = 0; r < N; r++) begin : g_left_edge
        assign a_grid[r][0]    = a_skew[r];
        assign swap_grid[r][0] = swap_skew[r];
    end
    for (genvar c = 0; c < N; c++) begin : g_top_edge
        assign p_grid[0][c] = '0;
        if (DOUBLE_BUF_W && (c > 0)) begin : g_w_skew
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
                .ACC_W        (PE_ACC_W),
                .USE_DSP      (USE_DSP),
                .DOUBLE_BUF_W (DOUBLE_BUF_W),
                .PACK_W2      (PACK_W2),
                .SUPPORT_W8   (SUPPORT_W8),
                .PIPE_MREG    (PIPE_MREG)
            ) u_pe (
                .clk     (clk),
                .rst     (rst_eff[r / ROWS_PER_RGRP][c]),
                .load_w  (load_w_eff[r / ROWS_PER_RGRP][c]),
                .comp_en (comp_en_eff[r / ROWS_PER_RGRP][c]),
                .mode_w8 (mode_w8_eff[r / ROWS_PER_RGRP][c]),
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

    // ------------------------------------------------------------------ output deskew + unpack
    logic signed [PE_ACC_W-1:0] deskew_y [N];

    for (genvar c = 0; c < N; c++) begin : g_out_deskew
        localparam int D = N - 1 - c;
        if (D == 0) begin : g_zero
            assign deskew_y[c] = p_grid[N][c];
        end else begin : g_delay
            logic signed [PE_ACC_W-1:0] sr [D];
            always_ff @(posedge clk) begin
                if (rst_eff[N_RGRP - 1][c]) begin
                    for (int i = 0; i < D; i++) sr[i] <= '0;
                end else if (comp_en_eff[N_RGRP - 1][c]) begin
                    sr[0] <= p_grid[N][c];
                    for (int i = 1; i < D; i++) sr[i] <= sr[i-1];
                end
            end
            assign deskew_y[c] = sr[D-1];
        end
    end

    if (PACK_W2) begin : g_unpack_p2
        // Unpack 36-bit packed cascade into 2N lanes (W4A8) or lower N lanes (W8A8).
        // Exact signed-borrow correction: S0 = raw[17:0], S1 = raw[35:18] + raw[17].
        logic signed [17:0] s0_v   [N];
        logic signed [17:0] s1_raw [N];
        logic signed [17:0] s1_v   [N];

        for (genvar c = 0; c < N; c++) begin : g_s_unpack
            assign s0_v[c]   = $signed(deskew_y[c][17:0]);
            assign s1_raw[c] = $signed(deskew_y[c][35:18]);
            assign s1_v[c]   = s1_raw[c] + (deskew_y[c][17] ? 18'sd1 : 18'sd0);
        end

        always_comb begin
            out_y = '0;
            if (SUPPORT_W8 && mode_w8_eff[N_RGRP - 1][0]) begin
                for (int c = 0; c < N; c++) begin
                    out_y[OUT_W*c +: OUT_W] = deskew_y[c][OUT_W-1:0];
                end
            end else begin
                for (int c = 0; c < N; c++) begin
                    out_y[OUT_W*(2*c)     +: OUT_W] = {{(OUT_W-18){s0_v[c][17]}}, s0_v[c]};
                    out_y[OUT_W*(2*c + 1) +: OUT_W] = {{(OUT_W-18){s1_v[c][17]}}, s1_v[c]};
                end
            end
        end
    end else begin : g_unpack_std
        for (genvar c = 0; c < N; c++) begin : g_pass
            assign out_y[OUT_W*c +: OUT_W] = deskew_y[c];
        end
    end

    // ------------------------------------------------------------------ valid pipeline (LAT)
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
