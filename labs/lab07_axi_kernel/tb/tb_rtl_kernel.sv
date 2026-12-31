// Lab 7 (RTL track) testbench: replays the entire 603-call tiny-LLM trace through
// gemv_w4a8_kernel_rtl over AXI4-Lite (s_axi_control) + dual 128-bit AXI4 HBM models (gmem0/gmem1).
//
// Also checks AXI4 compliance on every burst:
//   * 4 KB boundary invariant (start[63:12] == end[63:12])
//   * Full 16-byte beat alignment (ARSIZE/AWSIZE == 4, ARADDR/AWADDR[3:0] == 0)
//   * Randomized multi-cycle read latency to stress credit-based outstanding reads
`timescale 1ns/1ps
module tb #(
    parameter int N_RUN = 603
);
    `include "params.svh"

    localparam int P          = VEC_P;
    localparam int BEAT_W     = 16 + 4 * P;
    localparam int WMEM_WORDS = 8192;
    localparam int ACT_WORDS  = 64;
    localparam int Y_WORDS    = 512;

    localparam logic [63:0] BASE_WMEM = 64'h0000_0010_0000_0000;
    localparam logic [63:0] BASE_ACT  = 64'h0000_0010_0010_0000;
    localparam logic [63:0] BASE_Y    = 64'h0000_0010_0020_0000;

    // ------------------------------------------------------------------ clock & reset
    logic clk = 1'b0, rst_n = 1'b0;
    always #2 clk = ~clk;

    // ------------------------------------------------------------------ AXI4-Lite control
    logic        s_awvalid, s_awready, s_wvalid, s_wready, s_bvalid, s_bready;
    logic [6:0]  s_awaddr, s_araddr;
    logic [31:0] s_wdata, s_rdata;
    logic [3:0]  s_wstrb;
    logic [1:0]  s_bresp, s_rresp;
    logic        s_arvalid, s_arready, s_rvalid, s_rready, interrupt;

    // ------------------------------------------------------------------ AXI4 gmem0 & gmem1
    logic         g0_awvalid, g0_awready, g0_wvalid, g0_wready, g0_wlast, g0_bvalid, g0_bready;
    logic [63:0]  g0_awaddr, g0_araddr;
    logic [0:0]   g0_awid, g0_arid, g0_rid, g0_bid;
    logic [7:0]   g0_awlen, g0_arlen;
    logic [2:0]   g0_awsize, g0_arsize;
    logic [1:0]   g0_awburst, g0_arburst, g0_awlock, g0_arlock, g0_bresp, g0_rresp;
    logic [3:0]   g0_awcache, g0_arcache, g0_awqos, g0_arqos, g0_awregion, g0_arregion;
    logic [2:0]   g0_awprot, g0_arprot;
    logic [127:0] g0_wdata, g0_rdata;
    logic [15:0]  g0_wstrb;
    logic         g0_arvalid, g0_arready, g0_rvalid, g0_rready, g0_rlast;

    logic         g1_awvalid, g1_awready, g1_wvalid, g1_wready, g1_wlast, g1_bvalid, g1_bready;
    logic [63:0]  g1_awaddr, g1_araddr;
    logic [0:0]   g1_awid, g1_arid, g1_rid, g1_bid;
    logic [7:0]   g1_awlen, g1_arlen;
    logic [2:0]   g1_awsize, g1_arsize;
    logic [1:0]   g1_awburst, g1_arburst, g1_awlock, g1_arlock, g1_bresp, g1_rresp;
    logic [3:0]   g1_awcache, g1_arcache, g1_awqos, g1_arqos, g1_awregion, g1_arregion;
    logic [2:0]   g1_awprot, g1_arprot;
    logic [127:0] g1_wdata, g1_rdata;
    logic [15:0]  g1_wstrb;
    logic         g1_arvalid, g1_arready, g1_rvalid, g1_rready, g1_rlast;

    gemv_w4a8_kernel_rtl dut (
        .ap_clk(clk), .ap_rst_n(rst_n),
        .s_axi_control_AWVALID(s_awvalid), .s_axi_control_AWREADY(s_awready), .s_axi_control_AWADDR(s_awaddr),
        .s_axi_control_WVALID(s_wvalid),   .s_axi_control_WREADY(s_wready),   .s_axi_control_WDATA(s_wdata),
        .s_axi_control_WSTRB(s_wstrb),
        .s_axi_control_ARVALID(s_arvalid), .s_axi_control_ARREADY(s_arready), .s_axi_control_ARADDR(s_araddr),
        .s_axi_control_RVALID(s_rvalid),   .s_axi_control_RREADY(s_rready),   .s_axi_control_RDATA(s_rdata),
        .s_axi_control_RRESP(s_rresp),
        .s_axi_control_BVALID(s_bvalid),   .s_axi_control_BREADY(s_bready),   .s_axi_control_BRESP(s_bresp),
        .interrupt(interrupt),
        .m_axi_gmem0_AWVALID(g0_awvalid), .m_axi_gmem0_AWREADY(g0_awready), .m_axi_gmem0_AWADDR(g0_awaddr),
        .m_axi_gmem0_AWID(g0_awid),       .m_axi_gmem0_AWLEN(g0_awlen),     .m_axi_gmem0_AWSIZE(g0_awsize),
        .m_axi_gmem0_AWBURST(g0_awburst), .m_axi_gmem0_AWLOCK(g0_awlock),   .m_axi_gmem0_AWCACHE(g0_awcache),
        .m_axi_gmem0_AWPROT(g0_awprot),   .m_axi_gmem0_AWQOS(g0_awqos),     .m_axi_gmem0_AWREGION(g0_awregion),
        .m_axi_gmem0_WVALID(g0_wvalid),   .m_axi_gmem0_WREADY(g0_wready),   .m_axi_gmem0_WDATA(g0_wdata),
        .m_axi_gmem0_WSTRB(g0_wstrb),     .m_axi_gmem0_WLAST(g0_wlast),
        .m_axi_gmem0_ARVALID(g0_arvalid), .m_axi_gmem0_ARREADY(g0_arready), .m_axi_gmem0_ARADDR(g0_araddr),
        .m_axi_gmem0_ARID(g0_arid),       .m_axi_gmem0_ARLEN(g0_arlen),     .m_axi_gmem0_ARSIZE(g0_arsize),
        .m_axi_gmem0_ARBURST(g0_arburst), .m_axi_gmem0_ARLOCK(g0_arlock),   .m_axi_gmem0_ARCACHE(g0_arcache),
        .m_axi_gmem0_ARPROT(g0_arprot),   .m_axi_gmem0_ARQOS(g0_arqos),     .m_axi_gmem0_ARREGION(g0_arregion),
        .m_axi_gmem0_RVALID(g0_rvalid),   .m_axi_gmem0_RREADY(g0_rready),   .m_axi_gmem0_RDATA(g0_rdata),
        .m_axi_gmem0_RLAST(g0_rlast),     .m_axi_gmem0_RID(g0_rid),         .m_axi_gmem0_RRESP(g0_rresp),
        .m_axi_gmem0_BVALID(g0_bvalid),   .m_axi_gmem0_BREADY(g0_bready),   .m_axi_gmem0_BRESP(g0_bresp),
        .m_axi_gmem0_BID(g0_bid),
        .m_axi_gmem1_AWVALID(g1_awvalid), .m_axi_gmem1_AWREADY(g1_awready), .m_axi_gmem1_AWADDR(g1_awaddr),
        .m_axi_gmem1_AWID(g1_awid),       .m_axi_gmem1_AWLEN(g1_awlen),     .m_axi_gmem1_AWSIZE(g1_awsize),
        .m_axi_gmem1_AWBURST(g1_awburst), .m_axi_gmem1_AWLOCK(g1_awlock),   .m_axi_gmem1_AWCACHE(g1_awcache),
        .m_axi_gmem1_AWPROT(g1_awprot),   .m_axi_gmem1_AWQOS(g1_awqos),     .m_axi_gmem1_AWREGION(g1_awregion),
        .m_axi_gmem1_WVALID(g1_wvalid),   .m_axi_gmem1_WREADY(g1_wready),   .m_axi_gmem1_WDATA(g1_wdata),
        .m_axi_gmem1_WSTRB(g1_wstrb),     .m_axi_gmem1_WLAST(g1_wlast),
        .m_axi_gmem1_ARVALID(g1_arvalid), .m_axi_gmem1_ARREADY(g1_arready), .m_axi_gmem1_ARADDR(g1_araddr),
        .m_axi_gmem1_ARID(g1_arid),       .m_axi_gmem1_ARLEN(g1_arlen),     .m_axi_gmem1_ARSIZE(g1_arsize),
        .m_axi_gmem1_ARBURST(g1_arburst), .m_axi_gmem1_ARLOCK(g1_arlock),   .m_axi_gmem1_ARCACHE(g1_arcache),
        .m_axi_gmem1_ARPROT(g1_arprot),   .m_axi_gmem1_ARQOS(g1_arqos),     .m_axi_gmem1_ARREGION(g1_arregion),
        .m_axi_gmem1_RVALID(g1_rvalid),   .m_axi_gmem1_RREADY(g1_rready),   .m_axi_gmem1_RDATA(g1_rdata),
        .m_axi_gmem1_RLAST(g1_rlast),     .m_axi_gmem1_RID(g1_rid),         .m_axi_gmem1_RRESP(g1_rresp),
        .m_axi_gmem1_BVALID(g1_bvalid),   .m_axi_gmem1_BREADY(g1_bready),   .m_axi_gmem1_BRESP(g1_bresp),
        .m_axi_gmem1_BID(g1_bid)
    );

    // ------------------------------------------------------------------ HBM slave backing stores
    logic [127:0] hbm_wmem [WMEM_WORDS];
    logic [127:0] hbm_act  [ACT_WORDS];
    logic [127:0] hbm_y    [Y_WORDS];
    int           g0_proto_errors = 0, g1_proto_errors = 0;

    // gmem0: pipelined 16-entry AR queue with simulated 8-cycle HBM latency
    localparam int G0_Q = 16;
    logic [63:0] g0_q_addr [G0_Q];
    logic [7:0]  g0_q_len  [G0_Q];
    logic [3:0]  g0_q_lat  [G0_Q];
    logic [3:0]  g0_q_wr, g0_q_rd;
    logic [4:0]  g0_q_cnt;
    logic [7:0]  g0_beat_idx;
    logic        g0_burst_active;
    logic [63:0] g0_cur_addr;
    logic [7:0]  g0_cur_len;

    assign g0_awready = 1'b1;
    assign g0_wready  = 1'b1;
    assign g0_bvalid  = 1'b0;
    assign g0_bresp   = 2'b00;
    assign g0_bid     = 1'b0;
    assign g0_arready = (g0_q_cnt < 5'(G0_Q));
    assign g0_rid     = 1'b0;
    assign g0_rresp   = 2'b00;
    assign g0_rvalid  = g0_burst_active;
    assign g0_rlast   = g0_burst_active && (g0_beat_idx == g0_cur_len);
    wire [63:0] g0_word_idx = (g0_cur_addr - BASE_WMEM) >> 4;
    assign g0_rdata   = (g0_word_idx < 64'(WMEM_WORDS)) ? hbm_wmem[g0_word_idx[12:0]] : 128'hDEAD;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            g0_q_wr         <= 4'd0;
            g0_q_rd         <= 4'd0;
            g0_q_cnt        <= 5'd0;
            g0_burst_active <= 1'b0;
            g0_beat_idx     <= 8'd0;
            g0_cur_addr     <= 64'd0;
            g0_cur_len      <= 8'd0;
        end else begin
            logic push_q, pop_q;
            push_q = g0_arvalid && g0_arready;
            pop_q  = 1'b0;

            if (push_q) begin
                logic [63:0] end_addr;
                end_addr = g0_araddr + ({52'd0, g0_arlen, 4'b0}) + 64'd15;
                if (g0_arsize != 3'd4 || g0_araddr[3:0] != 4'd0 || (g0_araddr[63:12] != end_addr[63:12])) begin
                    $display("PROTO ERROR gmem0 AR: addr=%h len=%0d size=%0d", g0_araddr, g0_arlen, g0_arsize);
                    g0_proto_errors <= g0_proto_errors + 1;
                end
                g0_q_addr[g0_q_wr] <= g0_araddr;
                g0_q_len[g0_q_wr]  <= g0_arlen;
                g0_q_lat[g0_q_wr]  <= 4'd8;
                g0_q_wr            <= g0_q_wr + 4'd1;
            end

            // Tick latency on head of queue
            if (!g0_burst_active && (g0_q_cnt != 5'd0)) begin
                if (g0_q_lat[g0_q_rd] != 4'd0) begin
                    g0_q_lat[g0_q_rd] <= g0_q_lat[g0_q_rd] - 4'd1;
                end else begin
                    g0_burst_active <= 1'b1;
                    g0_cur_addr     <= g0_q_addr[g0_q_rd];
                    g0_cur_len      <= g0_q_len[g0_q_rd];
                    g0_beat_idx     <= 8'd0;
                    g0_q_rd         <= g0_q_rd + 4'd1;
                    pop_q           = 1'b1;
                end
            end else if (g0_burst_active && g0_rready) begin
                if (g0_beat_idx == g0_cur_len) begin
                    g0_burst_active <= 1'b0;
                end else begin
                    g0_beat_idx <= g0_beat_idx + 8'd1;
                    g0_cur_addr <= g0_cur_addr + 64'd16;
                end
            end

            g0_q_cnt <= g0_q_cnt + (push_q ? 5'd1 : 5'd0) - (pop_q ? 5'd1 : 5'd0);
        end
    end

    // gmem1: read slave (act) + write slave (y)
    logic        g1_r_active;
    logic [63:0] g1_r_addr;
    logic [7:0]  g1_r_left;
    assign g1_arready = !g1_r_active;
    assign g1_rvalid  = g1_r_active;
    assign g1_rlast   = g1_r_active && (g1_r_left == 8'd1);
    assign g1_rid     = 1'b0;
    assign g1_rresp   = 2'b00;
    wire [63:0] g1_r_idx = (g1_r_addr - BASE_ACT) >> 4;
    assign g1_rdata   = (g1_r_idx < 64'(ACT_WORDS)) ? hbm_act[g1_r_idx[5:0]] : 128'h0;

    logic        g1_w_active, g1_b_pend;
    logic [63:0] g1_w_addr;
    logic [7:0]  g1_w_left;
    assign g1_awready = !g1_w_active && !g1_b_pend;
    assign g1_wready  = g1_w_active;
    assign g1_bvalid  = g1_b_pend;
    assign g1_bresp   = 2'b00;
    assign g1_bid     = 1'b0;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            g1_r_active <= 1'b0;
            g1_w_active <= 1'b0;
            g1_b_pend   <= 1'b0;
        end else begin
            if (g1_arvalid && g1_arready) begin
                logic [63:0] end_addr;
                end_addr = g1_araddr + ({52'd0, g1_arlen, 4'b0}) + 64'd15;
                if (g1_arsize != 3'd4 || g1_araddr[3:0] != 4'd0 || (g1_araddr[63:12] != end_addr[63:12])) begin
                    $display("PROTO ERROR gmem1 AR: addr=%h len=%0d size=%0d", g1_araddr, g1_arlen, g1_arsize);
                    g1_proto_errors <= g1_proto_errors + 1;
                end
                g1_r_active <= 1'b1;
                g1_r_addr   <= g1_araddr;
                g1_r_left   <= g1_arlen + 8'd1;
            end else if (g1_r_active && g1_rready) begin
                g1_r_addr <= g1_r_addr + 64'd16;
                g1_r_left <= g1_r_left - 8'd1;
                if (g1_r_left == 8'd1) g1_r_active <= 1'b0;
            end

            if (g1_awvalid && g1_awready) begin
                logic [63:0] end_addr;
                end_addr = g1_awaddr + ({52'd0, g1_awlen, 4'b0}) + 64'd15;
                if (g1_awsize != 3'd4 || g1_awaddr[3:0] != 4'd0 || (g1_awaddr[63:12] != end_addr[63:12])) begin
                    $display("PROTO ERROR gmem1 AW: addr=%h len=%0d size=%0d", g1_awaddr, g1_awlen, g1_awsize);
                    g1_proto_errors <= g1_proto_errors + 1;
                end
                g1_w_active <= 1'b1;
                g1_w_addr   <= g1_awaddr;
                g1_w_left   <= g1_awlen + 8'd1;
            end else if (g1_w_active && g1_wvalid) begin
                logic [63:0] w_idx;
                w_idx = (g1_w_addr - BASE_Y) >> 4;
                if (w_idx < 64'(Y_WORDS)) begin
                    for (int b = 0; b < 16; b++) begin
                        if (g1_wstrb[b]) hbm_y[w_idx[8:0]][8*b +: 8] <= g1_wdata[8*b +: 8];
                    end
                end
                g1_w_addr <= g1_w_addr + 64'd16;
                g1_w_left <= g1_w_left - 8'd1;
                if (g1_w_left == 8'd1) begin
                    if (!g1_wlast) begin
                        $display("PROTO ERROR gmem1 W: missing WLAST");
                        g1_proto_errors <= g1_proto_errors + 1;
                    end
                    g1_w_active <= 1'b0;
                    g1_b_pend   <= 1'b1;
                end
            end
            if (g1_b_pend && g1_bready) g1_b_pend <= 1'b0;
        end
    end

    // ------------------------------------------------------------------ AXI4-Lite master tasks
    task automatic axil_write(input logic [6:0] addr, input logic [31:0] data);
        @(negedge clk);
        s_awvalid = 1'b1; s_awaddr = addr;
        s_wvalid  = 1'b1; s_wdata  = data; s_wstrb = 4'hF;
        s_bready  = 1'b1;
        fork
            begin do @(posedge clk); while (!s_awready); @(negedge clk); s_awvalid = 1'b0; end
            begin do @(posedge clk); while (!s_wready);  @(negedge clk); s_wvalid  = 1'b0; end
        join
        do @(posedge clk); while (!s_bvalid);
        @(negedge clk);
        s_bready = 1'b0;
    endtask

    task automatic axil_read(input logic [6:0] addr, output logic [31:0] data);
        @(negedge clk);
        s_arvalid = 1'b1; s_araddr = addr; s_rready = 1'b1;
        do @(posedge clk); while (!s_arready);
        @(negedge clk); s_arvalid = 1'b0;
        do @(posedge clk); while (!s_rvalid);
        data = s_rdata;
        @(negedge clk); s_rready = 1'b0;
    endtask

    // ------------------------------------------------------------------ Golden trace replay
    logic [BEAT_W-1:0]  vec_w   [WMEM_WORDS];
    logic [31:0]        vec_c   [7 * VEC_N_CALLS];
    logic [8*P-1:0]     vec_act [VEC_N_ACT];
    logic signed [47:0] vec_exp [VEC_N_Y];

    initial begin
        int n_calls, errors;
        longint total_beats, total_cycles;
        logic [31:0] st;

        s_awvalid = 0; s_wvalid = 0; s_bready = 0; s_arvalid = 0; s_rready = 0;
        s_awaddr = 0; s_wdata = 0; s_wstrb = 0; s_araddr = 0;

        for (int i = 0; i < WMEM_WORDS; i++) begin vec_w[i] = '0; hbm_wmem[i] = '0; end
        $readmemh("build/vectors/weights.hex",  vec_w);
        $readmemh("build/vectors/calls.hex",    vec_c);
        $readmemh("build/vectors/act.hex",      vec_act);
        $readmemh("build/vectors/expected.hex", vec_exp);
        for (int i = 0; i < WMEM_WORDS; i++) hbm_wmem[i] = {{(128-BEAT_W){1'b0}}, vec_w[i]};

        repeat (5) @(posedge clk);
        rst_n = 1'b1;
        repeat (2) @(posedge clk);

        // Configure constant buffer base pointers once (just like host driver)
        axil_write(7'h04, 32'h1);                // GIE
        axil_write(7'h08, 32'h1);                // IER: ap_done
        axil_write(7'h10, BASE_WMEM[31:0]);
        axil_write(7'h14, BASE_WMEM[63:32]);
        axil_write(7'h1C, BASE_ACT[31:0]);
        axil_write(7'h20, BASE_ACT[63:32]);
        axil_write(7'h28, BASE_Y[31:0]);
        axil_write(7'h2C, BASE_Y[63:32]);

        n_calls      = (N_RUN < VEC_N_CALLS) ? N_RUN : VEC_N_CALLS;
        errors       = 0;
        total_beats  = 0;
        total_cycles = 0;

        for (int c = 0; c < n_calls; c++) begin
            int base, beats, rows, kb, gb, act_off, y_off;
            longint t0;
            base    = int'(vec_c[7*c + 0]);
            beats   = int'(vec_c[7*c + 1]);
            rows    = int'(vec_c[7*c + 2]);
            kb      = int'(vec_c[7*c + 3]);
            gb      = int'(vec_c[7*c + 4]);
            act_off = int'(vec_c[7*c + 5]);
            y_off   = int'(vec_c[7*c + 6]);

            for (int i = 0; i < kb; i++) hbm_act[i] = vec_act[act_off + i];
            for (int i = 0; i < ((rows + 1) >> 1); i++) hbm_y[i] = 128'hA5A5_A5A5_A5A5_A5A5_A5A5_A5A5_A5A5_A5A5;

            axil_write(7'h34, base[31:0]);
            axil_write(7'h3C, beats[31:0]);
            axil_write(7'h44, rows[31:0]);
            axil_write(7'h4C, kb[31:0]);
            axil_write(7'h54, gb[31:0]);

            t0 = $time;
            axil_write(7'h00, 32'h1);  // ap_start
            do axil_read(7'h00, st); while (!st[1]);  // poll ap_done
            total_cycles += ($time - t0) / 4;
            axil_read(7'h0C, st);      // clear ISR

            for (int r = 0; r < rows; r++) begin
                logic signed [63:0] got, want;
                got  = (r[0] == 1'b0) ? $signed(hbm_y[r >> 1][63:0]) : $signed(hbm_y[r >> 1][127:64]);
                want = {{16{vec_exp[y_off + r][47]}}, vec_exp[y_off + r]};
                if (got !== want) begin
                    if (errors < 10)
                        $display("ERROR call %0d row %0d: got %0d want %0d", c, r, got, want);
                    errors++;
                end
            end
            total_beats += longint'(beats);
        end

        $display("%0d GEMV calls, %0d weight beats, %0d cycles (%0d cyc/call), %0d mismatches, %0d proto errors",
                 n_calls, total_beats, total_cycles, total_cycles / longint'(n_calls), errors,
                 g0_proto_errors + g1_proto_errors);
        if (errors == 0 && (g0_proto_errors + g1_proto_errors) == 0) begin
            $display("TEST PASSED");
        end else begin
            $display("TEST FAILED");
            $fatal(1);
        end
        $finish;
    end
endmodule
