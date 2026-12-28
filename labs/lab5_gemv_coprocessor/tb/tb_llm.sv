// Lab 5 testbench: replay the tiny LLM's GEMV trace through the gemv_coprocessor SoC.
//
// The testbench plays the role of the host CPU + driver. For each recorded call it:
//   1. writes the int8 activation vector into the accelerator (one 128-bit word per cycle)
//   2. issues the command (weight base address, beats, rows, K/P, G/P) and pulses start
//   3. waits for `done`, then reads every result row back and compares it bit for bit
// Weights were preloaded into the accelerator's memory from build/weights.hex.
`timescale 1ns/1ps

module tb;
    `include "params.svh"                     // VEC_* sizes, written by make_trace.py
    localparam int P = VEC_P, MAX_K_BEATS = 16, OBUF_DEPTH = 512;

    logic [31:0]  calls    [VEC_N_CALLS*7];
    logic [8*P-1:0] act_mem [VEC_N_ACT];
    logic [47:0]  y_mem    [VEC_N_Y];
    initial begin
        $readmemh("build/vectors/calls.hex",    calls);
        $readmemh("build/vectors/act.hex",      act_mem);
        $readmemh("build/vectors/expected.hex", y_mem);
    end

    logic                          clk = 1'b0, rst = 1'b1, start = 1'b0;
    logic [15:0]                   cmd_base = '0, cmd_beats = '0, cmd_rows = '0;
    logic [7:0]                    cmd_kb = '0, cmd_gb = '0;
    logic                          busy, done;   // busy is unused here; Lab 9's driver polls it
    logic [31:0]                   perf_cycles;
    logic                          act_we = 1'b0;
    logic [$clog2(MAX_K_BEATS)-1:0]     act_addr = '0;
    logic [8*P-1:0]                act_wdata = '0;
    logic [$clog2(OBUF_DEPTH)-1:0] rd_addr = '0;
    logic signed [47:0]            rd_data;

    always #5 clk = ~clk;
    gemv_coprocessor #(.P(P), .MAX_K_BEATS(MAX_K_BEATS), .OBUF_DEPTH(OBUF_DEPTH), .WMEM_FILE("build/weights.hex")) dut (.*);

    longint cycle = 0;
    always @(posedge clk) cycle <= cycle + 1;

    initial begin
        automatic int     errors = 0;
        automatic longint engine_cycles = 0, beats = 0, t0 = 0;
        repeat (3) @(negedge clk);
        rst = 1'b0;
        t0 = cycle;
        for (int c = 0; c < VEC_N_CALLS; c++) begin
            int rows, kb, act_off, y_off;        // static: assign every iteration, never initialize
            rows    = calls[7*c + 2];
            kb      = calls[7*c + 3];
            act_off = calls[7*c + 5];
            y_off   = calls[7*c + 6];
            // 1. activations
            for (int i = 0; i < kb; i++) begin
                @(negedge clk);
                act_we = 1'b1; act_addr = i[$clog2(MAX_K_BEATS)-1:0]; act_wdata = act_mem[act_off + i];
            end
            // 2. command
            @(negedge clk);
            act_we    = 1'b0;
            cmd_base  = 16'(calls[7*c + 0]); cmd_beats = 16'(calls[7*c + 1]); cmd_rows = 16'(rows);
            cmd_kb    = 8'(kb);              cmd_gb    = 8'(calls[7*c + 4]);
            start     = 1'b1;
            @(negedge clk);
            start = 1'b0;
            // 3. wait, then read back (registered read port: address now, data next cycle)
            do @(negedge clk); while (!done);
            engine_cycles += longint'(perf_cycles);
            beats         += longint'(calls[7*c + 1]);
            for (int r = 0; r < rows; r++) begin
                rd_addr = r[$clog2(OBUF_DEPTH)-1:0];
                @(negedge clk);
                if (rd_data !== y_mem[y_off + r]) begin
                    if (errors < 10) $display("ERROR call %0d row %0d: got %0d want %0d",
                                              c, r, rd_data, $signed(y_mem[y_off + r]));
                    errors++;
                end
            end
        end
        $display("%0d GEMV calls (%0d decode steps) replayed, %0d result mismatches",
                 VEC_N_CALLS, VEC_N_TOK, errors);
        $display("weight beats / token  : %0d", beats / longint'(VEC_N_TOK));
        $display("engine cycles / token : %0d  (engine busy %.1f%% streaming weights)",
                 engine_cycles / longint'(VEC_N_TOK), 100.0 * real'(beats) / real'(engine_cycles));
        $display("total cycles / token  : %0d  (incl. host-side activation writes and result reads)",
                 (cycle - t0) / longint'(VEC_N_TOK));
        if (errors == 0) $display("TEST PASSED");
        else             $fatal(1, "TEST FAILED with %0d errors", errors);
        $finish;
    end
    initial begin                                // watchdog: a hung handshake should fail, not hang
        #100ms $fatal(1, "TEST FAILED: timeout");
    end
endmodule
