// Lab 10 self-checking testbench: single-tile GEMM under random bubbles/backpressure,
// worst-case signed corners, back-to-back weight reload, tiled 2N x 2N GEMM, and peak throughput.
module tb;
    parameter int N         = 4;
    parameter int ACC_W     = 32;
    parameter int VALID_PCT = 70;
    parameter int READY_PCT = 60;

    localparam int LAT = 2 * N - 1;

    logic                 clk = 1'b0, rst = 1'b1;
    logic                 load_w = 1'b0;
    logic [8*N-1:0]       w_in   = '0;
    logic                 in_valid = 1'b0;
    logic                 in_ready;
    logic [8*N-1:0]       in_a   = '0;
    logic                 out_valid;
    logic                 out_ready = 1'b0;
    logic [ACC_W*N-1:0]   out_y;

    always #5 clk = ~clk;

    systolic_gemm #(.N(N), .ACC_W(ACC_W)) dut (
        .clk, .rst, .load_w, .w_in,
        .in_valid, .in_ready, .in_a,
        .out_valid, .out_ready, .out_y
    );

    // Load an (N_out=N, K=N) weight tile in PyTorch/Labs 3-9 layout (row n = output neuron n).
    // Shifts W^T top-down (column W[:, N-1] first, W[:, 0] last) so PE column n holds W[n, :].
    task automatic load_weight_tile(input logic signed [7:0] w_mat [N][N]);
        int k, n;
        logic [8*N-1:0] word;
        for (k = N - 1; k >= 0; k--) begin
            @(negedge clk);
            load_w   = 1'b1;
            in_valid = 1'b0;
            word     = '0;
            for (n = 0; n < N; n++) word[8*n +: 8] = w_mat[n][k];
            w_in = word;
            @(posedge clk);
        end
        @(negedge clk);
        load_w = 1'b0;
        w_in   = '0;
    endtask

    // Stream T input rows through the array with configurable stall/bubble rates,
    // checking every output vector bit-for-bit against golden Y = X @ W^T.
    task automatic run_gemm_tile(
        input  int                  T,
        input  int                  v_pct,
        input  int                  r_pct,
        input  logic signed [7:0]   x_mat [64][N],
        input  logic signed [7:0]   w_mat [N][N],
        output int                  cycles_used,
        output logic signed [31:0]  got_y [64][N]
    );
        int sent, recvd, cyc;
        int k, n, acc;
        logic holding;
        logic [8*N-1:0] a_word;
        logic signed [31:0] want [64][N];
        logic signed [31:0] got_val;

        for (int t = 0; t < T; t++) begin
            for (n = 0; n < N; n++) begin
                acc = 0;
                for (k = 0; k < N; k++) acc += int'(x_mat[t][k]) * int'(w_mat[n][k]);
                want[t][n] = acc;
            end
        end

        sent    = 0;
        recvd   = 0;
        cyc     = 0;
        holding = 1'b0;
        a_word  = '0;

        while (recvd < T) begin
            @(negedge clk);
            // Producer: obey valid-stability rule once valid is high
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

            // Consumer: randomized backpressure
            out_ready = ($urandom_range(0, 99) < r_pct);

            // Sample handshake just before rising edge
            #1;
            if (in_valid && in_ready) begin
                sent++;
                holding = 1'b0;
            end
            if (out_valid && out_ready) begin
                for (n = 0; n < N; n++) begin
                    got_val = $signed(out_y[ACC_W*n +: ACC_W]);
                    got_y[recvd][n] = got_val;
                    if (got_val !== want[recvd][n])
                        $fatal(1, "FAIL token=%0d out_n=%0d: got %0d, expected %0d",
                               recvd, n, got_val, want[recvd][n]);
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
        logic signed [7:0]  w_mat  [N][N];
        logic signed [7:0]  x_mat  [64][N];
        logic signed [31:0] got_y  [64][N];
        logic signed [7:0]  big_x  [16][2*N];
        logic signed [7:0]  big_w  [2*N][2*N];
        logic signed [31:0] big_y  [16][2*N];
        int cyc, r, c, t, kt, mt, acc, total_tokens;

        repeat (3) @(posedge clk);
        @(negedge clk) rst = 1'b0;
        total_tokens = 0;

        // --------------------------------------------------------------
        // Test 1: 10 random weight tiles, random T in [1..32], random stalls
        // --------------------------------------------------------------
        for (int trial = 0; trial < 10; trial++) begin
            int T_cur;
            T_cur = (trial == 0) ? 1 : int'($urandom_range(2, 32));
            for (r = 0; r < N; r++)
                for (c = 0; c < N; c++)
                    w_mat[r][c] = 8'($urandom_range(0, 255) - 128);
            for (t = 0; t < T_cur; t++)
                for (r = 0; r < N; r++)
                    x_mat[t][r] = 8'($urandom_range(0, 255) - 128);

            load_weight_tile(w_mat);
            run_gemm_tile(T_cur, VALID_PCT, READY_PCT, x_mat, w_mat, cyc, got_y);
            total_tokens += T_cur;
        end

        // --------------------------------------------------------------
        // Test 2: worst-case signed corner (-128 * -128 = +16384 per PE)
        // --------------------------------------------------------------
        for (r = 0; r < N; r++)
            for (c = 0; c < N; c++)
                w_mat[r][c] = -8'sd128;
        for (t = 0; t < 8; t++)
            for (r = 0; r < N; r++)
                x_mat[t][r] = (t % 2 == 0) ? -8'sd128 : 8'sd127;
        load_weight_tile(w_mat);
        run_gemm_tile(8, VALID_PCT, READY_PCT, x_mat, w_mat, cyc, got_y);
        total_tokens += 8;

        // --------------------------------------------------------------
        // Test 3: tiled GEMM Y = X @ W^T for X (16 x 2N), W (2N x 2N)
        // --------------------------------------------------------------
        for (t = 0; t < 16; t++)
            for (r = 0; r < 2*N; r++)
                big_x[t][r] = 8'($urandom_range(0, 255) - 128);
        for (r = 0; r < 2*N; r++)
            for (c = 0; c < 2*N; c++)
                big_w[r][c] = 8'($urandom_range(0, 255) - 128);
        for (t = 0; t < 16; t++)
            for (c = 0; c < 2*N; c++)
                big_y[t][c] = 0;

        // big_w[n][k]: row n = output neuron, col k = input feature (PyTorch / Labs 3-9 layout)
        for (mt = 0; mt < 2; mt++) begin
            for (kt = 0; kt < 2; kt++) begin
                for (r = 0; r < N; r++)
                    for (c = 0; c < N; c++)
                        w_mat[r][c] = big_w[mt*N + r][kt*N + c];
                for (t = 0; t < 16; t++)
                    for (c = 0; c < N; c++)
                        x_mat[t][c] = big_x[t][kt*N + c];
                load_weight_tile(w_mat);
                run_gemm_tile(16, 100, 100, x_mat, w_mat, cyc, got_y);
                for (t = 0; t < 16; t++)
                    for (r = 0; r < N; r++)
                        big_y[t][mt*N + r] += got_y[t][r];
            end
        end

        for (t = 0; t < 16; t++) begin
            for (r = 0; r < 2*N; r++) begin
                acc = 0;
                for (c = 0; c < 2*N; c++) acc += int'(big_x[t][c]) * int'(big_w[r][c]);
                if (big_y[t][r] !== acc)
                    $fatal(1, "FAIL tiled GEMM (%0d,%0d): got %0d, expected %0d",
                           t, r, big_y[t][r], acc);
            end
        end

        // --------------------------------------------------------------
        // Test 4: no-stall peak throughput (64 tokens -> ~N^2 MACs/cycle)
        // --------------------------------------------------------------
        for (r = 0; r < N; r++)
            for (c = 0; c < N; c++)
                w_mat[r][c] = 8'($urandom_range(0, 255) - 128);
        for (t = 0; t < 64; t++)
            for (r = 0; r < N; r++)
                x_mat[t][r] = 8'($urandom_range(0, 255) - 128);
        load_weight_tile(w_mat);
        run_gemm_tile(64, 100, 100, x_mat, w_mat, cyc, got_y);

        // Expect exactly 64 + LAT = 64 + (2N - 1) cycles from first accepted beat to last output
        $display("N=%0d (%0d PEs): %0d random+corner tokens + tiled (16x%0d)@(%0dx%0d)^T bit-exact",
                 N, N*N, total_tokens, 2*N, 2*N, 2*N);
        $display("peak stream: 64 tokens in %0d cycles (%.3f vec/cycle = %.1f MACs/cycle, latency=%0d)",
                 cyc, real'(64) / real'(cyc), real'(64 * N * N) / real'(cyc), LAT);
        if (cyc != 64 + LAT)
            $fatal(1, "FAIL throughput: expected %0d cycles, got %0d", 64 + LAT, cyc);

        $display("TEST PASSED");
        $finish;
    end
endmodule
