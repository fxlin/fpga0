// Lab 20b self-checking standalone array TB: verifies 2x DSP weight packing (PACK_W2=1)
// and PIPE_MREG=1 in both W4A8 packed mode (N x 2N outputs/cyc) and W8A8 mode (N outputs/cyc),
// including worst-case signed corners (-8 x -128 across all N rows), random stalls, and peak rate.
module tb;
    parameter int N         = 4;
    parameter int OUT_W     = 24;
    parameter bit PACK_W2   = 1'b1;
    parameter bit PIPE_MREG = 1'b1;
    parameter int VALID_PCT = 70;
    parameter int READY_PCT = 60;

    localparam int M_LANES = PACK_W2 ? (2 * N) : N;
    localparam int LAT     = 2 * N - 1 + int'(PIPE_MREG);

    logic                     clk = 1'b0, rst = 1'b1;
    logic                     mode_w8 = 1'b0;
    logic                     load_w = 1'b0;
    logic [8*N-1:0]           w_in   = '0;
    logic                     in_valid = 1'b0;
    logic                     in_ready;
    logic [8*N-1:0]           in_a   = '0;
    logic                     out_valid;
    logic                     out_ready = 1'b0;
    logic [OUT_W*M_LANES-1:0] out_y;

    always #5 clk = ~clk;

    systolic_gemm #(
        .N            (N),
        .W_BITS       (8),
        .OUT_W        (OUT_W),
        .USE_DSP      (1'b1),
        .PIPE_CTRL    (1'b0),
        .DOUBLE_BUF_W (1'b0),
        .PACK_W2      (PACK_W2),
        .SUPPORT_W8   (1'b1),
        .PIPE_MREG    (PIPE_MREG)
    ) dut (
        .clk, .rst, .mode_w8, .load_w, .w_in,
        .in_valid, .in_ready, .in_a,
        .out_valid, .out_ready, .out_y
    );

    task automatic load_w4_packed_tile(input logic signed [3:0] w_mat [M_LANES][N]);
        int k, c;
        logic [8*N-1:0] word;
        @(negedge clk);
        mode_w8 = 1'b0;
        for (k = N - 1; k >= 0; k--) begin
            @(negedge clk);
            load_w   = 1'b1;
            in_valid = 1'b0;
            word     = '0;
            for (c = 0; c < N; c++) begin
                if (PACK_W2) begin
                    word[8*c +: 4]     = w_mat[2*c][k];
                    word[8*c + 4 +: 4] = w_mat[2*c + 1][k];
                end else begin
                    word[8*c +: 8]     = {{4{w_mat[c][k][3]}}, w_mat[c][k]};
                end
            end
            w_in = word;
            @(posedge clk);
        end
        @(negedge clk);
        load_w = 1'b0;
        w_in   = '0;
    endtask

    task automatic load_w8_tile(input logic signed [7:0] w_mat [N][N]);
        int k, c;
        logic [8*N-1:0] word;
        @(negedge clk);
        mode_w8 = 1'b1;
        for (k = N - 1; k >= 0; k--) begin
            @(negedge clk);
            load_w   = 1'b1;
            in_valid = 1'b0;
            word     = '0;
            for (c = 0; c < N; c++) word[8*c +: 8] = w_mat[c][k];
            w_in = word;
            @(posedge clk);
        end
        @(negedge clk);
        load_w = 1'b0;
        w_in   = '0;
    endtask

    task automatic run_stream(
        input  int                 T,
        input  int                 active_m,
        input  int                 v_pct,
        input  int                 r_pct,
        input  logic signed [7:0]  x_mat [64][N],
        input  logic signed [31:0] want  [64][M_LANES],
        output int                 cycles_used
    );
        int sent, recvd, cyc, k, m;
        logic holding;
        logic [8*N-1:0] a_word;
        logic signed [OUT_W-1:0] got_v;

        sent    = 0;
        recvd   = 0;
        cyc     = 0;
        holding = 1'b0;

        while (recvd < T) begin
            @(negedge clk);
            if (sent < T) begin
                if (!holding) begin
                    if ($urandom_range(0, 99) < v_pct) begin
                        a_word = '0;
                        for (k = 0; k < N; k++) a_word[8*k +: 8] = x_mat[sent][k];
                        in_a     = a_word;
                        in_valid = 1'b1;
                        holding  = 1'b1;
                    end else begin
                        in_valid = 1'b0;
                    end
                end
            end else begin
                in_valid = 1'b0;
                holding  = 1'b0;
            end
            out_ready = ($urandom_range(0, 99) < r_pct);

            #1;
            if (in_valid && in_ready) begin
                sent++;
                holding = 1'b0;
            end
            if (out_valid && out_ready) begin
                for (m = 0; m < active_m; m++) begin
                    got_v = $signed(out_y[OUT_W*m +: OUT_W]);
                    if (32'(got_v) !== want[recvd][m])
                        $fatal(1, "FAIL mode_w8=%0d tok=%0d lane=%0d: got %0d, exp %0d",
                               mode_w8, recvd, m, got_v, want[recvd][m]);
                end
                recvd++;
            end
            @(posedge clk);
            cyc++;
        end
        @(negedge clk);
        in_valid  = 1'b0;
        out_ready = 1'b0;
        cycles_used = cyc;
    endtask

    initial begin
        logic signed [3:0]  w4_mat [M_LANES][N];
        logic signed [7:0]  w8_mat [N][N];
        logic signed [7:0]  x_mat  [64][N];
        logic signed [31:0] want   [64][M_LANES];
        int cyc, r, c, t, acc, trial, T_cur;

        repeat (3) @(posedge clk);
        @(negedge clk) rst = 1'b0;

        // 1) Random W4A8 packed trials with stalls/backpressure
        for (trial = 0; trial < 8; trial++) begin
            T_cur = (trial == 0) ? 1 : int'($urandom_range(2, 24));
            for (r = 0; r < M_LANES; r++)
                for (c = 0; c < N; c++)
                    w4_mat[r][c] = 4'($urandom_range(0, 15) - 8);
            for (t = 0; t < T_cur; t++)
                for (c = 0; c < N; c++)
                    x_mat[t][c] = 8'($urandom_range(0, 255) - 128);
            for (t = 0; t < T_cur; t++)
                for (r = 0; r < M_LANES; r++) begin
                    acc = 0;
                    for (c = 0; c < N; c++) acc += int'(x_mat[t][c]) * int'(w4_mat[r][c]);
                    want[t][r] = acc;
                end
            load_w4_packed_tile(w4_mat);
            run_stream(T_cur, M_LANES, VALID_PCT, READY_PCT, x_mat, want, cyc);
        end

        // 2) Worst-case signed W4A8 corner (-8 * -128 = +1024 and -8 * +127 = -1016, borrow stress)
        for (r = 0; r < M_LANES; r++)
            for (c = 0; c < N; c++)
                w4_mat[r][c] = ((r & 1) == 0) ? -4'sd8 : (((r & 2) == 0) ? -4'sd8 : 4'sd7);
        for (t = 0; t < 16; t++)
            for (c = 0; c < N; c++)
                x_mat[t][c] = (t % 2 == 0) ? -8'sd128 : 8'sd127;
        for (t = 0; t < 16; t++)
            for (r = 0; r < M_LANES; r++) begin
                acc = 0;
                for (c = 0; c < N; c++) acc += int'(x_mat[t][c]) * int'(w4_mat[r][c]);
                want[t][r] = acc;
            end
        load_w4_packed_tile(w4_mat);
        run_stream(16, M_LANES, VALID_PCT, READY_PCT, x_mat, want, cyc);

        // 3) W8A8 runtime mode (N outputs/cycle)
        for (r = 0; r < N; r++)
            for (c = 0; c < N; c++)
                w8_mat[r][c] = 8'($urandom_range(0, 255) - 128);
        for (t = 0; t < 20; t++)
            for (c = 0; c < N; c++)
                x_mat[t][c] = 8'($urandom_range(0, 255) - 128);
        for (t = 0; t < 20; t++)
            for (r = 0; r < N; r++) begin
                acc = 0;
                for (c = 0; c < N; c++) acc += int'(x_mat[t][c]) * int'(w8_mat[r][c]);
                want[t][r] = acc;
            end
        load_w8_tile(w8_mat);
        run_stream(20, N, VALID_PCT, READY_PCT, x_mat, want, cyc);

        // 4) Peak no-stall W4A8 throughput (64 tokens -> exactly 64 + LAT cycles)
        for (r = 0; r < M_LANES; r++)
            for (c = 0; c < N; c++)
                w4_mat[r][c] = 4'($urandom_range(0, 15) - 8);
        for (t = 0; t < 64; t++)
            for (c = 0; c < N; c++)
                x_mat[t][c] = 8'($urandom_range(0, 255) - 128);
        for (t = 0; t < 64; t++)
            for (r = 0; r < M_LANES; r++) begin
                acc = 0;
                for (c = 0; c < N; c++) acc += int'(x_mat[t][c]) * int'(w4_mat[r][c]);
                want[t][r] = acc;
            end
        load_w4_packed_tile(w4_mat);
        run_stream(64, M_LANES, 100, 100, x_mat, want, cyc);

        $display("N=%0d M_LANES=%0d PACK_W2=%0d PIPE_MREG=%0d: peak 64 tok in %0d cyc (%.1f/%0d MACs/cyc, LAT=%0d)",
                 N, M_LANES, PACK_W2, PIPE_MREG, cyc,
                 real'(64 * N * M_LANES) / real'(cyc), N * M_LANES, LAT);
        if (cyc != 64 + LAT)
            $fatal(1, "FAIL throughput: expected %0d cycles, got %0d", 64 + LAT, cyc);

        $display("TEST PASSED");
        $finish;
    end
endmodule
