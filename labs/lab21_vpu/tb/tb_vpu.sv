// Lab 21: Self-checking testbench for vpu_core across all 6 VPU ops.
// Models synchronous 2-cycle URAM288 OREG read latency for out_sram and gamma_sram.
`timescale 1ns/1ps
module tb #(
    parameter int N           = 32,
    parameter int SRAM_DEPTH  = 1024,
    parameter int GAMMA_DEPTH = 256,
    parameter int MAX_TOKENS  = 256
);
    localparam int SRAM_AW  = $clog2(SRAM_DEPTH);
    localparam int GAMMA_AW = $clog2(GAMMA_DEPTH);
    localparam int TOK_AW   = $clog2(MAX_TOKENS);

    logic clk = 1'b0;
    always #5 clk = ~clk;

    logic rst_n = 1'b0;

    // VPU control ports
    logic                cmd_start;
    logic [2:0]          cfg_op;
    logic [3:0]          cfg_flags;
    logic [15:0]         cfg_T, cfg_d_tiles;
    logic [SRAM_AW-1:0]  cfg_in0_base, cfg_in1_base, cfg_dst_base, cfg_act_base;
    logic [GAMMA_AW-1:0] cfg_gam_base;
    logic [15:0]         cfg_mul_q, cfg_aux;
    logic [5:0]          cfg_rshift;
    logic                busy, done;
    logic [31:0]         perf_cycles;

    // SRAM interfaces
    logic [SRAM_AW-1:0]  out_raddr, out_waddr, act_waddr;
    logic [48*N-1:0]     out_rdata, out_wdata;
    logic                out_we, act_we;
    logic [8*N-1:0]      act_wdata;
    logic [GAMMA_AW-1:0] gam_raddr;
    logic [16*N-1:0]     gam_rdata;

    logic                tok_we = 1'b0;
    logic [TOK_AW-1:0]   tok_addr = '0;
    logic [15:0]         tok_wdata = 16'd0;
    logic [15:0]         tok_rdata;

    vpu_core #(
        .N           (N),
        .SRAM_DEPTH  (SRAM_DEPTH),
        .GAMMA_DEPTH (GAMMA_DEPTH),
        .MAX_TOKENS  (MAX_TOKENS)
    ) dut (
        .clk                (clk),
        .rst_n              (rst_n),
        .cmd_start          (cmd_start),
        .cfg_op             (cfg_op),
        .cfg_flags          (cfg_flags),
        .cfg_T              (cfg_T),
        .cfg_d_tiles        (cfg_d_tiles),
        .cfg_in0_base       (cfg_in0_base),
        .cfg_in1_base       (cfg_in1_base),
        .cfg_dst_base       (cfg_dst_base),
        .cfg_act_base       (cfg_act_base),
        .cfg_gam_base       (cfg_gam_base),
        .cfg_mul_q          (cfg_mul_q),
        .cfg_rshift         (cfg_rshift),
        .cfg_aux            (cfg_aux),
        .busy               (busy),
        .done               (done),
        .perf_cycles        (perf_cycles),
        .out_raddr          (out_raddr),
        .out_rdata          (out_rdata),
        .out_we             (out_we),
        .out_waddr          (out_waddr),
        .out_wdata          (out_wdata),
        .act_we             (act_we),
        .act_waddr          (act_waddr),
        .act_wdata          (act_wdata),
        .gam_raddr          (gam_raddr),
        .gam_rdata          (gam_rdata),
        .tok_amax_host_we   (tok_we),
        .tok_amax_host_addr (tok_addr),
        .tok_amax_host_wdata(tok_wdata),
        .tok_amax_host_rdata(tok_rdata)
    );

    // -------------------------------------------------------------------------
    // Behavioral SRAMs with exact 2-cycle URAM288 OREG read latency
    // -------------------------------------------------------------------------
    logic [48*N-1:0] out_mem [SRAM_DEPTH];
    logic [48*N-1:0] out_raw;
    always_ff @(posedge clk) begin
        if (out_we) out_mem[out_waddr] <= out_wdata;
        out_raw   <= out_mem[out_raddr];
        out_rdata <= out_raw;
    end

    logic [8*N-1:0] act_mem [SRAM_DEPTH];
    always_ff @(posedge clk) begin
        if (act_we) act_mem[act_waddr] <= act_wdata;
    end

    logic [16*N-1:0] gam_mem [GAMMA_DEPTH];
    logic [16*N-1:0] gam_raw;
    always_ff @(posedge clk) begin
        gam_raw   <= gam_mem[gam_raddr];
        gam_rdata <= gam_raw;
    end

    // Expected vectors & case descriptors
    logic [48*N-1:0] exp_out [SRAM_DEPTH];
    logic [8*N-1:0]  exp_act [SRAM_DEPTH];
    logic [31:0]     cases   [256];

    initial begin
        int n_cases, c, d, t, i, row_idx, out_err, act_err, total_err, wd;
        int op, flags, T, dt, in0, in1, dst, act, gam, mul_q, rsh, aux, o_off, a_off, chk_a;
        logic [48*N-1:0] got_o, want_o;
        logic [8*N-1:0]  got_a, want_a;
        logic signed [47:0] gl_o, wl_o;
        logic signed [7:0]  gl_a, wl_a;

        for (i = 0; i < SRAM_DEPTH; i++) act_mem[i] = '0;
        $readmemh("build/vectors/out_init.hex", out_mem);
        $readmemh("build/vectors/gam_init.hex", gam_mem);
        $readmemh("build/vectors/exp_out.hex",  exp_out);
        $readmemh("build/vectors/exp_act.hex",  exp_act);
        $readmemh("build/vectors/cases.hex",    cases);

        cmd_start    = 1'b0;
        cfg_op       = 3'd0;
        cfg_flags    = 4'd0;
        cfg_T        = 16'd0;
        cfg_d_tiles  = 16'd0;
        cfg_in0_base = '0;
        cfg_in1_base = '0;
        cfg_dst_base = '0;
        cfg_act_base = '0;
        cfg_gam_base = '0;
        cfg_mul_q    = 16'd0;
        cfg_rshift   = 6'd0;
        cfg_aux      = 16'd0;

        repeat (5) @(posedge clk);
        rst_n = 1'b1;
        repeat (2) @(posedge clk);

        n_cases   = int'(cases[0]);
        total_err = 0;

        for (c = 0; c < n_cases; c++) begin
            op    = int'(cases[1 + c*16 + 0]);
            flags = int'(cases[1 + c*16 + 1]);
            T     = int'(cases[1 + c*16 + 2]);
            dt    = int'(cases[1 + c*16 + 3]);
            in0   = int'(cases[1 + c*16 + 4]);
            in1   = int'(cases[1 + c*16 + 5]);
            dst   = int'(cases[1 + c*16 + 6]);
            act   = int'(cases[1 + c*16 + 7]);
            gam   = int'(cases[1 + c*16 + 8]);
            mul_q = int'(cases[1 + c*16 + 9]);
            rsh   = int'(cases[1 + c*16 + 10]);
            aux   = int'(cases[1 + c*16 + 11]);
            o_off = int'(cases[1 + c*16 + 12]);
            a_off = int'(cases[1 + c*16 + 13]);
            chk_a = int'(cases[1 + c*16 + 14]);

            @(negedge clk);
            cfg_op       = op[2:0];
            cfg_flags    = flags[3:0];
            cfg_T        = T[15:0];
            cfg_d_tiles  = dt[15:0];
            cfg_in0_base = in0[SRAM_AW-1:0];
            cfg_in1_base = in1[SRAM_AW-1:0];
            cfg_dst_base = dst[SRAM_AW-1:0];
            cfg_act_base = act[SRAM_AW-1:0];
            cfg_gam_base = gam[GAMMA_AW-1:0];
            cfg_mul_q    = mul_q[15:0];
            cfg_rshift   = rsh[5:0];
            cfg_aux      = aux[15:0];
            cmd_start    = 1'b1;
            @(posedge clk);
            @(negedge clk);
            cmd_start    = 1'b0;

            wd = 0;
            while (!done) begin
                @(posedge clk);
                wd++;
                if (wd > 50000) $fatal(1, "TIMEOUT in case %0d (op=%0d)", c, op);
            end
            @(posedge clk);

            out_err = 0;
            act_err = 0;
            for (d = 0; d < dt; d++) begin
                for (t = 0; t < T; t++) begin
                    row_idx = d * T + t;
                    got_o   = out_mem[dst + row_idx];
                    want_o  = exp_out[o_off + row_idx];
                    if (got_o !== want_o) begin
                        for (i = 0; i < N; i++) begin
                            gl_o = $signed(got_o[48*i +: 48]);
                            wl_o = $signed(want_o[48*i +: 48]);
                            if (gl_o !== wl_o) begin
                                if (out_err < 6)
                                    $display("  OUT MISMATCH c=%0d op=%0d t=%0d d=%0d lane=%0d: got %0d, exp %0d",
                                             c, op, t, d, i, gl_o, wl_o);
                                out_err++;
                            end
                        end
                    end
                    if (chk_a != 0) begin
                        got_a  = act_mem[act + row_idx];
                        want_a = exp_act[a_off + row_idx];
                        if (got_a !== want_a) begin
                            for (i = 0; i < N; i++) begin
                                gl_a = $signed(got_a[8*i +: 8]);
                                wl_a = $signed(want_a[8*i +: 8]);
                                if (gl_a !== wl_a) begin
                                    if (act_err < 6)
                                        $display("  ACT MISMATCH c=%0d op=%0d t=%0d d=%0d lane=%0d: got %0d, exp %0d",
                                                 c, op, t, d, i, gl_a, wl_a);
                                    act_err++;
                                end
                            end
                        end
                    end
                end
            end

            $display("case %0d (op=%0d flags=0x%0x): T=%2d D=%3d  cyc=%5d  out_err=%0d  act_err=%0d",
                     c, op, flags, T, dt * N, perf_cycles, out_err, act_err);
            total_err += out_err + act_err;
        end

        if (total_err != 0) $fatal(1, "FAIL: %0d total mismatches", total_err);
        $display("TEST PASSED");
        $finish;
    end
endmodule
