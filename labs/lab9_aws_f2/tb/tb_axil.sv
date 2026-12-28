// Lab 9 testbench: drive llm_accel_axil ONLY through its AXI4-Lite port, exactly as the host
// will over PCIe on F2: load all weights through registers, then replay the Lab 5 GEMV trace.
`timescale 1ns/1ps

module tb #(
    parameter int N_RUN = 0                      // GEMV calls to replay; 0 = all
);
    `include "params.svh"                        // from labs/lab5_gemv_coprocessor/make_trace.py
    localparam int P = VEC_P;

    // ------------------------------------------------------------------ vectors
    logic [16+4*P-1:0] weights [8192];
    logic [31:0]       calls   [VEC_N_CALLS*7];
    logic [8*P-1:0]    act_mem [VEC_N_ACT];
    logic [47:0]       y_mem   [VEC_N_Y];
    initial begin
        $readmemh("../lab5_gemv_coprocessor/build/vectors/weights.hex",  weights);
        $readmemh("../lab5_gemv_coprocessor/build/vectors/calls.hex",    calls);
        $readmemh("../lab5_gemv_coprocessor/build/vectors/act.hex",      act_mem);
        $readmemh("../lab5_gemv_coprocessor/build/vectors/expected.hex", y_mem);
    end

    // ------------------------------------------------------------------ DUT
    logic        clk = 1'b0, rst = 1'b1;
    logic [31:0] s_axil_awaddr = '0, s_axil_wdata = '0, s_axil_araddr = '0;
    logic        s_axil_awvalid = 1'b0, s_axil_wvalid = 1'b0, s_axil_bready = 1'b0;
    logic        s_axil_arvalid = 1'b0, s_axil_rready = 1'b0;
    logic [3:0]  s_axil_wstrb = 4'hF;
    logic        s_axil_awready, s_axil_wready, s_axil_bvalid, s_axil_arready, s_axil_rvalid;
    logic [1:0]  s_axil_bresp, s_axil_rresp;
    logic [31:0] s_axil_rdata;

    always #5 clk = ~clk;
    llm_accel_axil #(.P(P)) dut (.*);

    // ------------------------------------------------------------------ AXI4-Lite master (the "host")
    task automatic axil_write(input logic [31:0] addr, input logic [31:0] data);
        @(negedge clk);
        s_axil_awaddr = addr; s_axil_awvalid = 1'b1;
        s_axil_wdata  = data; s_axil_wvalid  = 1'b1;
        fork
            begin do @(posedge clk); while (!(s_axil_awvalid && s_axil_awready)); @(negedge clk); s_axil_awvalid = 1'b0; end
            begin do @(posedge clk); while (!(s_axil_wvalid  && s_axil_wready));  @(negedge clk); s_axil_wvalid  = 1'b0; end
        join
        s_axil_bready = 1'b1;
        do @(posedge clk); while (!s_axil_bvalid);
        @(negedge clk);
        s_axil_bready = 1'b0;
    endtask

    task automatic axil_read(input logic [31:0] addr, output logic [31:0] data);
        @(negedge clk);
        s_axil_araddr = addr; s_axil_arvalid = 1'b1;
        do @(posedge clk); while (!(s_axil_arvalid && s_axil_arready));
        @(negedge clk);
        s_axil_arvalid = 1'b0; s_axil_rready = 1'b1;
        do @(posedge clk); while (!s_axil_rvalid);
        data = s_axil_rdata;
        @(negedge clk);
        s_axil_rready = 1'b0;
    endtask

    localparam logic [31:0] ID = 32'h00, CTRL = 32'h04, STATUS = 32'h08, PERF = 32'h0C,
        CMD_BASE = 32'h10, CMD_BEATS = 32'h14, CMD_ROWS = 32'h18, CMD_KB = 32'h1C, CMD_GB = 32'h20,
        W_ADDR = 32'h30, W_D0 = 32'h34, W_D1 = 32'h38, W_D2 = 32'h3C,
        A_ADDR = 32'h40, A_D0 = 32'h44, A_D1 = 32'h48, A_D2 = 32'h4C, A_D3 = 32'h50,
        R_ADDR = 32'h60, R_LO = 32'h64, R_HI = 32'h68;

    longint cycle = 0;
    always @(posedge clk) cycle <= cycle + 1;

    initial begin
        automatic int     errors = 0, n_run, n_beats_total = 0, n_tok;
        automatic longint engine = 0, t0;
        logic [31:0] v, lo, hi;
        n_run = (N_RUN == 0 || N_RUN > VEC_N_CALLS) ? VEC_N_CALLS : N_RUN;
        repeat (3) @(negedge clk);
        rst = 1'b0;

        axil_read(ID, v);
        if (v != 32'h4C4C4D31) begin $display("ERROR: bad ID %h", v); errors++; end

        // ---- load every weight beat: 3 register writes each (W_D2 commits + advances W_ADDR)
        t0 = cycle;
        axil_write(W_ADDR, 0);
        for (int i = 0; i < 6916; i++) begin
            axil_write(W_D0, weights[i][31:0]);
            axil_write(W_D1, weights[i][63:32]);
            axil_write(W_D2, 32'(weights[i][79:64]));
        end
        $display("weights loaded through AXI-Lite: 6916 beats in %0d cycles", cycle - t0);

        // ---- replay the GEMV trace
        t0 = cycle;
        for (int c = 0; c < n_run; c++) begin
            int rows, kb, act_off, y_off;
            rows = calls[7*c + 2]; kb = calls[7*c + 3]; act_off = calls[7*c + 5]; y_off = calls[7*c + 6];
            axil_write(A_ADDR, 0);
            for (int i = 0; i < kb; i++) begin
                axil_write(A_D0, act_mem[act_off + i][31:0]);
                axil_write(A_D1, act_mem[act_off + i][63:32]);
                axil_write(A_D2, act_mem[act_off + i][95:64]);
                axil_write(A_D3, act_mem[act_off + i][127:96]);
            end
            axil_write(CMD_BASE,  calls[7*c + 0]);
            axil_write(CMD_BEATS, calls[7*c + 1]);
            axil_write(CMD_ROWS,  rows);
            axil_write(CMD_KB,    kb);
            axil_write(CMD_GB,    calls[7*c + 4]);
            axil_write(CTRL, 1);
            do axil_read(STATUS, v); while (!v[1]);
            axil_read(PERF, v);
            engine += longint'(v);
            n_beats_total += calls[7*c + 1];
            axil_write(R_ADDR, 0);
            for (int r = 0; r < rows; r++) begin
                axil_read(R_LO, lo);
                axil_read(R_HI, hi);                       // also advances R_ADDR
                if ({hi[15:0], lo} !== y_mem[y_off + r]) begin
                    if (errors < 10) $display("ERROR call %0d row %0d: got %h%h want %h", c, r, hi[15:0], lo, y_mem[y_off + r]);
                    errors++;
                end
            end
        end
        n_tok = (n_run + 8) / 9;
        $display("%0d GEMV calls (~%0d tokens) through AXI-Lite, %0d mismatches", n_run, n_tok, errors);
        $display("engine cycles / token: %0d   total cycles / token incl. register traffic: %0d",
                 engine / longint'(n_tok), (cycle - t0) / longint'(n_tok));
        if (errors == 0) $display("TEST PASSED");
        else             $fatal(1, "TEST FAILED with %0d errors", errors);
        $finish;
    end

    initial begin #1s $fatal(1, "TEST FAILED: timeout"); end
endmodule
