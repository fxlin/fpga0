// Lab 7 (4x row-parallel RTL track) testbench: repacks the 9 tiny-LLM layers into
// 4-row-interleaved 512-bit words and replays all 603 calls over dual 512-bit AXI4 HBM models.
//
// Checks strict AXI4 compliance on every burst:
//   * Full 64-byte width & alignment (ARSIZE/AWSIZE == 6, ARADDR/AWADDR[5:0] == 0)
//   * 4 KB boundary invariant (start[63:12] == end[63:12])
//   * Multi-cycle simulated HBM read latency to stress credit-based outstanding reads
`timescale 1ns/1ps
module tb #(
    parameter int N_RUN = 603
);
    `include "params.svh"

    localparam int P              = VEC_P;
    localparam int N_ENG          = 4;
    localparam int BEAT_W         = 16 + 4 * P;
    localparam int WMEM_WORDS_512 = 2048;
    localparam int ACT_WORDS_512  = 16;
    localparam int Y_WORDS_512    = 64;

    localparam logic [63:0] BASE_WMEM = 64'h0000_0010_0000_0000;
    localparam logic [63:0] BASE_ACT  = 64'h0000_0010_0010_0000;
    localparam logic [63:0] BASE_Y    = 64'h0000_0010_0020_0000;

    logic clk = 1'b0, rst_n = 1'b0;
    always #2 clk = ~clk;

    logic        s_awvalid, s_awready, s_wvalid, s_wready, s_bvalid, s_bready;
    logic [6:0]  s_awaddr, s_araddr;
    logic [31:0] s_wdata, s_rdata;
    logic [3:0]  s_wstrb;
    logic [1:0]  s_bresp, s_rresp;
    logic        s_arvalid, s_arready, s_rvalid, s_rready, interrupt;

    logic         g0_awvalid, g0_awready, g0_wvalid, g0_wready, g0_wlast, g0_bvalid, g0_bready;
    logic [63:0]  g0_awaddr, g0_araddr;
    logic [0:0]   g0_awid, g0_arid, g0_rid, g0_bid;
    logic [7:0]   g0_awlen, g0_arlen;
    logic [2:0]   g0_awsize, g0_arsize;
    logic [1:0]   g0_awburst, g0_arburst, g0_awlock, g0_arlock, g0_bresp, g0_rresp;
    logic [3:0]   g0_awcache, g0_arcache, g0_awqos, g0_arqos, g0_awregion, g0_arregion;
    logic [2:0]   g0_awprot, g0_arprot;
    logic [511:0] g0_wdata, g0_rdata;
    logic [63:0]  g0_wstrb;
    logic         g0_arvalid, g0_arready, g0_rvalid, g0_rready, g0_rlast;

    logic         g1_awvalid, g1_awready, g1_wvalid, g1_wready, g1_wlast, g1_bvalid, g1_bready;
    logic [63:0]  g1_awaddr, g1_araddr;
    logic [0:0]   g1_awid, g1_arid, g1_rid, g1_bid;
    logic [7:0]   g1_awlen, g1_arlen;
    logic [2:0]   g1_awsize, g1_arsize;
    logic [1:0]   g1_awburst, g1_arburst, g1_awlock, g1_arlock, g1_bresp, g1_rresp;
    logic [3:0]   g1_awcache, g1_arcache, g1_awqos, g1_arqos, g1_awregion, g1_arregion;
    logic [2:0]   g1_awprot, g1_arprot;
    logic [511:0] g1_wdata, g1_rdata;
    logic [63:0]  g1_wstrb;
    logic         g1_arvalid, g1_arready, g1_rvalid, g1_rready, g1_rlast;

    gemv_w4a8_kernel_4x_rtl dut (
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

    // ------------------------------------------------------------------ 512-bit HBM backing stores
    logic [511:0] hbm_wmem [WMEM_WORDS_512];
    logic [511:0] hbm_act  [ACT_WORDS_512];
    logic [511:0] hbm_y    [Y_WORDS_512];
    int           g0_proto_errors = 0, g1_proto_errors = 0, tb_proto_errors = 0;

    // gmem0: pipelined 16-entry AR queue with 8-cycle simulated HBM latency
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

    wire [63:0] g0_word_idx = (g0_cur_addr - BASE_WMEM) >> 6;
    assign g0_rdata = (g0_burst_active && g0_word_idx < 64'(WMEM_WORDS_512))
                    ? hbm_wmem[g0_word_idx[10:0]] : 512'd0;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            g0_q_wr <= 4'd0; g0_q_rd <= 4'd0; g0_q_cnt <= 5'd0;
            g0_burst_active <= 1'b0; g0_beat_idx <= 8'd0;
            g0_cur_addr <= 64'd0; g0_cur_len <= 8'd0;
        end else begin
            logic push_g0, pop_g0;
            push_g0 = g0_arvalid && g0_arready;
            pop_g0  = 1'b0;
            for (int i = 0; i < G0_Q; i++) begin
                if (g0_q_lat[i] != 4'd0) g0_q_lat[i] <= g0_q_lat[i] - 4'd1;
            end
            if (push_g0) begin
                logic [63:0] end_addr;
                end_addr = g0_araddr + ({56'd0, g0_arlen} << 6);
                if (g0_arsize !== 3'd6 || g0_araddr[5:0] !== 6'd0) begin
                    $display("PROTO ERR gmem0 AR align/size: addr=%h size=%0d", g0_araddr, g0_arsize);
                    g0_proto_errors <= g0_proto_errors + 1;
                end
                if (g0_araddr[63:12] !== end_addr[63:12]) begin
                    $display("PROTO ERR gmem0 AR 4KB cross: start=%h end=%h", g0_araddr, end_addr);
                    g0_proto_errors <= g0_proto_errors + 1;
                end
                g0_q_addr[g0_q_wr] <= g0_araddr;
                g0_q_len[g0_q_wr]  <= g0_arlen;
                g0_q_lat[g0_q_wr]  <= 4'd8;
                g0_q_wr            <= g0_q_wr + 4'd1;
            end
            if (!g0_burst_active) begin
                if (g0_q_cnt != 5'd0 && g0_q_lat[g0_q_rd] == 4'd0) begin
                    g0_burst_active <= 1'b1;
                    g0_cur_addr     <= g0_q_addr[g0_q_rd];
                    g0_cur_len      <= g0_q_len[g0_q_rd];
                    g0_beat_idx     <= 8'd0;
                    g0_q_rd         <= g0_q_rd + 4'd1;
                    pop_g0          = 1'b1;
                end
            end else if (g0_rvalid && g0_rready) begin
                if (g0_rlast) begin
                    g0_burst_active <= 1'b0;
                end else begin
                    g0_cur_addr <= g0_cur_addr + 64'd64;
                    g0_beat_idx <= g0_beat_idx + 8'd1;
                end
            end
            g0_q_cnt <= g0_q_cnt + (push_g0 ? 5'd1 : 5'd0) - (pop_g0 ? 5'd1 : 5'd0);
        end
    end

    // gmem1: 512-bit read (act) + write (y) slave with strict 64B & 4 KB assertions
    logic        g1_r_active;
    logic [63:0] g1_r_addr;
    logic [7:0]  g1_r_len, g1_r_idx;
    logic        g1_w_active;
    logic [63:0] g1_w_addr;
    logic [7:0]  g1_w_len, g1_w_idx;
    logic        g1_b_pending;

    assign g1_arready = !g1_r_active;
    assign g1_rvalid  = g1_r_active;
    assign g1_rlast   = g1_r_active && (g1_r_idx == g1_r_len);
    assign g1_rid     = 1'b0;
    assign g1_rresp   = 2'b00;
    wire [63:0] g1_r_word = (g1_r_addr - BASE_ACT) >> 6;
    assign g1_rdata   = (g1_r_active && g1_r_word < 64'(ACT_WORDS_512))
                      ? hbm_act[g1_r_word[3:0]] : 512'd0;

    assign g1_awready = !g1_w_active && !g1_b_pending;
    assign g1_wready  = g1_w_active;
    assign g1_bvalid  = g1_b_pending;
    assign g1_bresp   = 2'b00;
    assign g1_bid     = 1'b0;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            g1_r_active <= 1'b0; g1_r_addr <= 64'd0; g1_r_len <= 8'd0; g1_r_idx <= 8'd0;
            g1_w_active <= 1'b0; g1_w_addr <= 64'd0; g1_w_len <= 8'd0; g1_w_idx <= 8'd0;
            g1_b_pending <= 1'b0;
        end else begin
            if (g1_arvalid && g1_arready) begin
                logic [63:0] end_a;
                end_a = g1_araddr + ({56'd0, g1_arlen} << 6);
                if (g1_arsize !== 3'd6 || g1_araddr[5:0] !== 6'd0 || g1_araddr[63:12] !== end_a[63:12]) begin
                    $display("PROTO ERR gmem1 AR: addr=%h len=%0d size=%0d", g1_araddr, g1_arlen, g1_arsize);
                    g1_proto_errors <= g1_proto_errors + 1;
                end
                g1_r_active <= 1'b1; g1_r_addr <= g1_araddr; g1_r_len <= g1_arlen; g1_r_idx <= 8'd0;
            end else if (g1_rvalid && g1_rready) begin
                if (g1_rlast) g1_r_active <= 1'b0;
                else begin g1_r_addr <= g1_r_addr + 64'd64; g1_r_idx <= g1_r_idx + 8'd1; end
            end

            if (g1_awvalid && g1_awready) begin
                logic [63:0] end_w;
                end_w = g1_awaddr + ({56'd0, g1_awlen} << 6);
                if (g1_awsize !== 3'd6 || g1_awaddr[5:0] !== 6'd0 || g1_awaddr[63:12] !== end_w[63:12]) begin
                    $display("PROTO ERR gmem1 AW: addr=%h len=%0d size=%0d", g1_awaddr, g1_awlen, g1_awsize);
                    g1_proto_errors <= g1_proto_errors + 1;
                end
                g1_w_active <= 1'b1; g1_w_addr <= g1_awaddr; g1_w_len <= g1_awlen; g1_w_idx <= 8'd0;
            end else if (g1_wvalid && g1_wready) begin
                logic [63:0] w_word;
                w_word = (g1_w_addr - BASE_Y) >> 6;
                if (w_word < 64'(Y_WORDS_512)) begin
                    for (int b = 0; b < 64; b++) begin
                        if (g1_wstrb[b]) hbm_y[w_word[5:0]][8*b +: 8] <= g1_wdata[8*b +: 8];
                    end
                end
                if (g1_wlast) begin
                    if (g1_w_idx !== g1_w_len) g1_proto_errors <= g1_proto_errors + 1;
                    g1_w_active  <= 1'b0;
                    g1_b_pending <= 1'b1;
                end else begin
                    g1_w_addr <= g1_w_addr + 64'd64;
                    g1_w_idx  <= g1_w_idx + 8'd1;
                end
            end
            if (g1_bvalid && g1_bready) g1_b_pending <= 1'b0;
        end
    end

    // ------------------------------------------------------------------ AXI4-Lite tasks
    task automatic axil_write(input logic [6:0] addr, input logic [31:0] data);
        logic aw_ok, w_ok;
        aw_ok = 1'b0; w_ok = 1'b0;
        @(posedge clk);
        s_awaddr <= addr; s_awvalid <= 1'b1;
        s_wdata  <= data; s_wstrb <= 4'hF; s_wvalid <= 1'b1;
        s_bready <= 1'b1;
        while (!(aw_ok && w_ok)) begin
            @(posedge clk);
            if (s_awvalid && s_awready) begin s_awvalid <= 1'b0; aw_ok = 1'b1; end
            if (s_wvalid  && s_wready)  begin s_wvalid  <= 1'b0; w_ok  = 1'b1; end
        end
        while (!s_bvalid) @(posedge clk);
        @(posedge clk);
        s_bready <= 1'b0;
    endtask

    task automatic axil_read(input logic [6:0] addr, output logic [31:0] data);
        @(posedge clk);
        s_araddr <= addr; s_arvalid <= 1'b1; s_rready <= 1'b1;
        @(posedge clk);
        while (!s_arready) @(posedge clk);
        s_arvalid <= 1'b0;
        while (!s_rvalid) @(posedge clk);
        data = s_rdata;
        @(posedge clk);
        s_rready <= 1'b0;
    endtask

    // ------------------------------------------------------------------ vectors & replay
    logic [BEAT_W-1:0] w_raw   [0:8191];
    logic [127:0]      act_raw [0:VEC_N_ACT-1];
    logic [47:0]       exp_raw [0:VEC_N_Y-1];
    logic [31:0]       calls   [0:VEC_N_CALLS*7-1];

    // Map each unique layer's 1x base -> 512-bit packed base
    int layer_base1x [0:15];
    int layer_base512[0:15];
    int n_layers;

    initial begin
        int n_run, mismatches, total_beats512, total_cycles;
        int c, b, r, rg, e, found, b512, row_groups, beats512, next_b512;
        int base1x, rows, kb, gb, act_off, y_off, cyc_start, cyc_now;
        logic [31:0] ctrl_v;
        logic [63:0] got64, exp64;
        logic [511:0] mw;

        $readmemh("build/vectors/weights.hex",  w_raw);
        $readmemh("build/vectors/act.hex",      act_raw);
        $readmemh("build/vectors/expected.hex", exp_raw);
        $readmemh("build/vectors/calls.hex",    calls);

        for (int i = 0; i < WMEM_WORDS_512; i++) hbm_wmem[i] = 512'd0;
        for (int i = 0; i < ACT_WORDS_512;  i++) hbm_act[i]  = 512'd0;
        for (int i = 0; i < Y_WORDS_512;    i++) hbm_y[i]    = 512'd0;

        n_run     = (N_RUN == 0 || N_RUN > VEC_N_CALLS) ? VEC_N_CALLS : N_RUN;
        n_layers  = 0;
        next_b512 = 0;

        // Pack each unique layer into 4-row-interleaved 512-bit words
        for (c = 0; c < n_run; c++) begin
            base1x = int'(calls[7*c + 0]);
            rows   = int'(calls[7*c + 2]);
            kb     = int'(calls[7*c + 3]);
            found  = -1;
            for (int l = 0; l < n_layers; l++) if (layer_base1x[l] == base1x) found = l;
            if (found < 0) begin
                layer_base1x[n_layers]  = base1x;
                layer_base512[n_layers] = next_b512;
                n_layers++;
                row_groups = (rows + N_ENG - 1) / N_ENG;
                for (rg = 0; rg < row_groups; rg++) begin
                    for (b = 0; b < kb; b++) begin
                        mw = 512'd0;
                        for (e = 0; e < N_ENG; e++) begin
                            r = rg * N_ENG + e;
                            if (r < rows) mw[128*e +: BEAT_W] = w_raw[base1x + r * kb + b];
                        end
                        hbm_wmem[next_b512 + rg * kb + b] = mw;
                    end
                end
                next_b512 += row_groups * kb;
            end
        end

        s_awvalid = 0; s_wvalid = 0; s_bready = 0; s_arvalid = 0; s_rready = 0;
        s_awaddr = 0; s_wdata = 0; s_wstrb = 4'hF; s_araddr = 0;
        rst_n = 1'b0;
        repeat (8) @(posedge clk);
        rst_n = 1'b1;
        repeat (4) @(posedge clk);

        axil_write(7'h04, 32'h1);
        axil_write(7'h08, 32'h1);
        axil_write(7'h10, BASE_WMEM[31:0]); axil_write(7'h14, BASE_WMEM[63:32]);
        axil_write(7'h1C, BASE_ACT[31:0]);  axil_write(7'h20, BASE_ACT[63:32]);
        axil_write(7'h28, BASE_Y[31:0]);    axil_write(7'h2C, BASE_Y[63:32]);

        mismatches = 0; total_beats512 = 0; total_cycles = 0;
        cyc_now = 0;

        for (c = 0; c < n_run; c++) begin
            base1x  = int'(calls[7*c + 0]);
            rows    = int'(calls[7*c + 2]);
            kb      = int'(calls[7*c + 3]);
            gb      = int'(calls[7*c + 4]);
            act_off = int'(calls[7*c + 5]);
            y_off   = int'(calls[7*c + 6]);

            b512 = 0;
            for (int l = 0; l < n_layers; l++) if (layer_base1x[l] == base1x) b512 = layer_base512[l];
            beats512 = ((rows + N_ENG - 1) / N_ENG) * kb;

            for (int w = 0; w < ACT_WORDS_512; w++) hbm_act[w] = 512'd0;
            for (b = 0; b < kb; b++) hbm_act[b >> 2][128*(b & 3) +: 128] = act_raw[act_off + b];
            // Pre-poison hbm_y to verify WSTRB does not clobber past `rows`
            for (int w = 0; w < Y_WORDS_512; w++) hbm_y[w] = {64{8'hA5}};

            axil_write(7'h34, 32'(b512));
            axil_write(7'h3C, 32'(beats512));
            axil_write(7'h44, 32'(rows));
            axil_write(7'h4C, 32'(kb));
            axil_write(7'h54, 32'(gb));

            cyc_start = $time / 4;
            axil_write(7'h00, 32'h1);

            do axil_read(7'h00, ctrl_v); while (!ctrl_v[1]);
            cyc_now = $time / 4;
            total_cycles += (cyc_now - cyc_start);
            axil_read(7'h0C, ctrl_v);

            for (r = 0; r < rows; r++) begin
                got64 = hbm_y[r >> 3][64*(r & 7) +: 64];
                exp64 = {{16{exp_raw[y_off + r][47]}}, exp_raw[y_off + r]};
                if (got64 !== exp64) begin
                    if (mismatches < 10)
                        $display("MISMATCH call %0d row %0d: got=%h exp=%h", c, r, got64, exp64);
                    mismatches++;
                end
            end
            // Verify tail row(s) in final 512-bit beat were untouched (WSTRB masked)
            if ((rows & 7) != 0) begin
                got64 = hbm_y[rows >> 3][64*(rows & 7) +: 64];
                if (got64 !== 64'hA5A5_A5A5_A5A5_A5A5) begin
                    $display("WSTRB CLOBBER call %0d row %0d: got=%h", c, rows, got64);
                    tb_proto_errors++;
                end
            end
            total_beats512 += beats512;
        end

        $display("%0d GEMV calls, %0d 512-bit weight beats, %0d cycles (%0d cyc/call), %0d mismatches, %0d proto errors",
                 n_run, total_beats512, total_cycles, total_cycles / n_run, mismatches,
                 g0_proto_errors + g1_proto_errors + tb_proto_errors);
        if (mismatches == 0 && (g0_proto_errors + g1_proto_errors + tb_proto_errors) == 0) begin
            $display("TEST PASSED");
            $finish;
        end else begin
            $fatal(1, "TEST FAILED");
        end
    end
endmodule
