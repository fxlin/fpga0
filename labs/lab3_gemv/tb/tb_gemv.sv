// Lab 3 testbench: replay golden vectors through the W4A8 GEMV engine.
//
// Vectors come from gen_vectors.py (numpy). For each test: configure, load the activation
// buffer, then a producer streams weight beats (with random idle cycles) while a consumer
// collects outputs (with random backpressure) and compares them bit for bit.
// The last test runs with no stalls and reports throughput.
`timescale 1ns/1ps

module tb #(
    parameter bit REG_PROD  = 1,
    parameter int VALID_PCT = 70,
    parameter int READY_PCT = 60
);
    `include "params.svh"                     // VEC_* sizes, written by gen_vectors.py
    localparam int P      = VEC_P;
    localparam int MAX_K_BEATS = 16;

    // ------------------------------------------------------------------ golden vectors
    logic [31:0]      tests    [VEC_N_TESTS*6];
    logic [8*P-1:0]   act_mem  [VEC_N_ACT];
    logic [16+4*P-1:0] beat_mem [VEC_N_BEATS];
    logic [47:0]      y_mem    [VEC_N_Y];
    initial begin
        $readmemh("build/vectors/tests.hex",    tests);
        $readmemh("build/vectors/act.hex",      act_mem);
        $readmemh("build/vectors/beats.hex",    beat_mem);
        $readmemh("build/vectors/expected.hex", y_mem);
    end

    // ------------------------------------------------------------------ DUT
    logic                    clk = 1'b0, rst = 1'b1, clear = 1'b0;
    logic [7:0]              cfg_k_beats = 8'd1, cfg_g_beats = 8'd1;
    logic                    act_we = 1'b0;
    logic [$clog2(MAX_K_BEATS)-1:0] act_addr = '0;
    logic [8*P-1:0]          act_wdata = '0;
    logic                    w_valid = 1'b0, w_ready;
    logic [4*P-1:0]          w_data = '0;
    logic [15:0]             w_scale = '0;
    logic                    y_valid, y_ready = 1'b0;
    logic signed [47:0]      y_data;

    always #5 clk = ~clk;
    gemv_w4a8 #(.P(P), .MAX_K_BEATS(MAX_K_BEATS), .REG_PROD(REG_PROD)) dut (.*);

    longint cycle = 0;
    always @(posedge clk) cycle <= cycle + 1;
    int errors = 0;

    // ------------------------------------------------------------------ one GEMV
    task automatic run_test(input int t, input int vpct, input int rpct, output longint cycles);
        int n_rows   = tests[6*t + 0];
        int kb       = tests[6*t + 1];
        int gb       = tests[6*t + 2];
        int act_off  = tests[6*t + 3];
        int beat_off = tests[6*t + 4];
        int y_off    = tests[6*t + 5];
        int n_beats  = n_rows * kb;
        longint t0;

        // configure + load activations (one 8P-bit word per cycle)
        @(negedge clk);
        clear = 1'b1; cfg_k_beats = 8'(kb); cfg_g_beats = 8'(gb);
        @(negedge clk);
        clear = 1'b0;
        for (int i = 0; i < kb; i++) begin
            act_we = 1'b1; act_addr = i[$clog2(MAX_K_BEATS)-1:0]; act_wdata = act_mem[act_off + i];
            @(negedge clk);
        end
        act_we = 1'b0;
        t0 = cycle;

        fork
            begin : producer
                for (int i = 0; i < n_beats; i++) begin
                    {w_scale, w_data} = beat_mem[beat_off + i];
                    while ($urandom_range(0, 99) >= vpct) begin   // idle before offering
                        w_valid = 1'b0;
                        @(negedge clk);
                    end
                    w_valid = 1'b1;
                    do @(posedge clk); while (!(w_valid && w_ready));
                    @(negedge clk);
                end
                w_valid = 1'b0;
            end
            begin : consumer
                for (int r = 0; r < n_rows; ) begin
                    @(negedge clk);
                    y_ready = ($urandom_range(0, 99) < rpct);
                    @(posedge clk);
                    if (y_valid && y_ready) begin
                        if (y_data !== y_mem[y_off + r]) begin
                            $display("ERROR test %0d row %0d: got %0d want %0d",
                                     t, r, y_data, $signed(y_mem[y_off + r]));
                            errors++;
                        end
                        r++;
                    end
                end
            end
        join
        cycles = cycle - t0;
        $display("test %2d: N=%3d K=%3d G=%2d  %5d beats in %5d cycles  %s", t, n_rows, kb * P,
                 gb * P, n_beats, cycles, (errors == 0) ? "bit-exact" : "MISMATCH");
    endtask

    initial begin
        longint cycles;
        int beats;
        repeat (3) @(negedge clk);
        rst = 1'b0;
        for (int t = 0; t < VEC_N_TESTS - 1; t++) run_test(t, VALID_PCT, READY_PCT, cycles);
        run_test(VEC_N_TESTS - 1, 100, 100, cycles);                  // throughput test
        beats = tests[6*(VEC_N_TESTS-1)] * tests[6*(VEC_N_TESTS-1) + 1];
        $display("REG_PROD=%0d throughput: %0d beats in %0d cycles = %.1f%% of peak",
                 REG_PROD, beats, cycles, 100.0 * real'(beats) / real'(cycles));
        if (errors == 0) $display("TEST PASSED");
        else             $fatal(1, "TEST FAILED with %0d errors", errors);
        $finish;
    end
endmodule
