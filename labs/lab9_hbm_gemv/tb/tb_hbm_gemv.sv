// Lab 9 testbench: verifies gemv_hbm_u50_top (C=4 parallel 512-bit HBM channels, R=8 rows/PC,
// P=16 lanes/row = 512 MACs/cycle) against 4 independent 512-bit AXI4 HBM read models and a
// 512-bit I/O model with simulated HBM read latency and strict protocol checks:
//   * ARSIZE == 6, AWSIZE == 6 (full 64-byte beats; SUPPORTS_NARROW_BURST=0 safe)
//   * AxADDR[5:0] == 0 (64-byte aligned)
//   * Zero 4 KB (0x1000) burst boundary crossings
//   * Bit-exact match against common/quant.py gemv_w4a8_golden across small and K=4096 shapes
`timescale 1ns/1ps

module tb;
    `include "params.svh"

    localparam int C = 4;
    localparam int R = 8;
    localparam int P = 16;

    logic clk = 1'b0;
    always #2 clk = ~clk;  // 250 MHz (4 ns)
    logic rst_n = 1'b0;

    // AXI4-Lite control signals
    logic        s_awvalid = 0, s_awready;
    logic [7:0]  s_awaddr  = 0;
    logic        s_wvalid  = 0, s_wready;
    logic [31:0] s_wdata   = 0;
    logic [3:0]  s_wstrb   = 4'hF;
    logic        s_arvalid = 0, s_arready;
    logic [7:0]  s_araddr  = 0;
    logic        s_rvalid, s_rready = 0;
    logic [31:0] s_rdata;
    logic [1:0]  s_rresp, s_bresp;
    logic        s_bvalid, s_bready = 0;
    logic        interrupt;

    // Shared 512-bit I/O AXI4 signals
    logic         io_awvalid, io_awready = 1;
    logic [63:0]  io_awaddr;
    logic [0:0]   io_awid;
    logic [7:0]   io_awlen;
    logic [2:0]   io_awsize;
    logic [1:0]   io_awburst, io_awlock;
    logic [3:0]   io_awcache, io_awqos, io_awregion;
    logic [2:0]   io_awprot;
    logic         io_wvalid, io_wready = 1, io_wlast;
    logic [511:0] io_wdata;
    logic [63:0]  io_wstrb;
    logic         io_bvalid = 0, io_bready;
    logic         io_arvalid, io_arready = 1;
    logic [63:0]  io_araddr;
    logic [0:0]   io_arid;
    logic [7:0]   io_arlen;
    logic [2:0]   io_arsize;
    logic [1:0]   io_arburst, io_arlock;
    logic [3:0]   io_arcache, io_arqos, io_arregion;
    logic [2:0]   io_arprot;
    logic         io_rvalid = 0, io_rready, io_rlast = 0;
    logic [511:0] io_rdata = '0;

    // 4 parallel 512-bit HBM weight channels
    logic [C-1:0]        w_arvalid, w_arready, w_rvalid, w_rready, w_rlast;
    logic [C-1:0][63:0]  w_araddr;
    logic [C-1:0][0:0]   w_arid;
    logic [C-1:0][7:0]   w_arlen;
    logic [C-1:0][2:0]   w_arsize;
    logic [C-1:0][1:0]   w_arburst, w_arlock;
    logic [C-1:0][3:0]   w_arcache, w_arqos, w_arregion;
    logic [C-1:0][2:0]   w_arprot;
    logic [C-1:0][511:0] w_rdata;

    gemv_hbm_u50_top dut (
        .ap_clk               (clk),
        .ap_rst_n             (rst_n),
        .s_axi_control_AWVALID(s_awvalid), .s_axi_control_AWREADY(s_awready), .s_axi_control_AWADDR(s_awaddr),
        .s_axi_control_WVALID (s_wvalid),  .s_axi_control_WREADY (s_wready),  .s_axi_control_WDATA (s_wdata),
        .s_axi_control_WSTRB  (s_wstrb),
        .s_axi_control_ARVALID(s_arvalid), .s_axi_control_ARREADY(s_arready), .s_axi_control_ARADDR(s_araddr),
        .s_axi_control_RVALID (s_rvalid),  .s_axi_control_RREADY (s_rready),  .s_axi_control_RDATA (s_rdata),
        .s_axi_control_RRESP  (s_rresp),
        .s_axi_control_BVALID (s_bvalid),  .s_axi_control_BREADY (s_bready),  .s_axi_control_BRESP (s_bresp),
        .interrupt            (interrupt),

        .m_axi_io_AWVALID(io_awvalid), .m_axi_io_AWREADY(io_awready), .m_axi_io_AWADDR(io_awaddr),
        .m_axi_io_AWID(io_awid), .m_axi_io_AWLEN(io_awlen), .m_axi_io_AWSIZE(io_awsize),
        .m_axi_io_AWBURST(io_awburst), .m_axi_io_AWLOCK(io_awlock), .m_axi_io_AWCACHE(io_awcache),
        .m_axi_io_AWPROT(io_awprot), .m_axi_io_AWQOS(io_awqos), .m_axi_io_AWREGION(io_awregion),
        .m_axi_io_WVALID(io_wvalid), .m_axi_io_WREADY(io_wready), .m_axi_io_WDATA(io_wdata),
        .m_axi_io_WSTRB(io_wstrb), .m_axi_io_WLAST(io_wlast),
        .m_axi_io_BVALID(io_bvalid), .m_axi_io_BREADY(io_bready), .m_axi_io_BRESP(2'b00), .m_axi_io_BID(1'b0),
        .m_axi_io_ARVALID(io_arvalid), .m_axi_io_ARREADY(io_arready), .m_axi_io_ARADDR(io_araddr),
        .m_axi_io_ARID(io_arid), .m_axi_io_ARLEN(io_arlen), .m_axi_io_ARSIZE(io_arsize),
        .m_axi_io_ARBURST(io_arburst), .m_axi_io_ARLOCK(io_arlock), .m_axi_io_ARCACHE(io_arcache),
        .m_axi_io_ARPROT(io_arprot), .m_axi_io_ARQOS(io_arqos), .m_axi_io_ARREGION(io_arregion),
        .m_axi_io_RVALID(io_rvalid), .m_axi_io_RREADY(io_rready), .m_axi_io_RDATA(io_rdata),
        .m_axi_io_RLAST(io_rlast), .m_axi_io_RID(1'b0), .m_axi_io_RRESP(2'b00),

        .m_axi_w0_ARVALID(w_arvalid[0]), .m_axi_w0_ARREADY(w_arready[0]), .m_axi_w0_ARADDR(w_araddr[0]),
        .m_axi_w0_ARID(w_arid[0]), .m_axi_w0_ARLEN(w_arlen[0]), .m_axi_w0_ARSIZE(w_arsize[0]),
        .m_axi_w0_ARBURST(w_arburst[0]), .m_axi_w0_ARLOCK(w_arlock[0]), .m_axi_w0_ARCACHE(w_arcache[0]),
        .m_axi_w0_ARPROT(w_arprot[0]), .m_axi_w0_ARQOS(w_arqos[0]), .m_axi_w0_ARREGION(w_arregion[0]),
        .m_axi_w0_RVALID(w_rvalid[0]), .m_axi_w0_RREADY(w_rready[0]), .m_axi_w0_RDATA(w_rdata[0]),
        .m_axi_w0_RLAST(w_rlast[0]), .m_axi_w0_RID(1'b0), .m_axi_w0_RRESP(2'b00),

        .m_axi_w1_ARVALID(w_arvalid[1]), .m_axi_w1_ARREADY(w_arready[1]), .m_axi_w1_ARADDR(w_araddr[1]),
        .m_axi_w1_ARID(w_arid[1]), .m_axi_w1_ARLEN(w_arlen[1]), .m_axi_w1_ARSIZE(w_arsize[1]),
        .m_axi_w1_ARBURST(w_arburst[1]), .m_axi_w1_ARLOCK(w_arlock[1]), .m_axi_w1_ARCACHE(w_arcache[1]),
        .m_axi_w1_ARPROT(w_arprot[1]), .m_axi_w1_ARQOS(w_arqos[1]), .m_axi_w1_ARREGION(w_arregion[1]),
        .m_axi_w1_RVALID(w_rvalid[1]), .m_axi_w1_RREADY(w_rready[1]), .m_axi_w1_RDATA(w_rdata[1]),
        .m_axi_w1_RLAST(w_rlast[1]), .m_axi_w1_RID(1'b0), .m_axi_w1_RRESP(2'b00),

        .m_axi_w2_ARVALID(w_arvalid[2]), .m_axi_w2_ARREADY(w_arready[2]), .m_axi_w2_ARADDR(w_araddr[2]),
        .m_axi_w2_ARID(w_arid[2]), .m_axi_w2_ARLEN(w_arlen[2]), .m_axi_w2_ARSIZE(w_arsize[2]),
        .m_axi_w2_ARBURST(w_arburst[2]), .m_axi_w2_ARLOCK(w_arlock[2]), .m_axi_w2_ARCACHE(w_arcache[2]),
        .m_axi_w2_ARPROT(w_arprot[2]), .m_axi_w2_ARQOS(w_arqos[2]), .m_axi_w2_ARREGION(w_arregion[2]),
        .m_axi_w2_RVALID(w_rvalid[2]), .m_axi_w2_RREADY(w_rready[2]), .m_axi_w2_RDATA(w_rdata[2]),
        .m_axi_w2_RLAST(w_rlast[2]), .m_axi_w2_RID(1'b0), .m_axi_w2_RRESP(2'b00),

        .m_axi_w3_ARVALID(w_arvalid[3]), .m_axi_w3_ARREADY(w_arready[3]), .m_axi_w3_ARADDR(w_araddr[3]),
        .m_axi_w3_ARID(w_arid[3]), .m_axi_w3_ARLEN(w_arlen[3]), .m_axi_w3_ARSIZE(w_arsize[3]),
        .m_axi_w3_ARBURST(w_arburst[3]), .m_axi_w3_ARLOCK(w_arlock[3]), .m_axi_w3_ARCACHE(w_arcache[3]),
        .m_axi_w3_ARPROT(w_arprot[3]), .m_axi_w3_ARQOS(w_arqos[3]), .m_axi_w3_ARREGION(w_arregion[3]),
        .m_axi_w3_RVALID(w_rvalid[3]), .m_axi_w3_RREADY(w_rready[3]), .m_axi_w3_RDATA(w_rdata[3]),
        .m_axi_w3_RLAST(w_rlast[3]), .m_axi_w3_RID(1'b0), .m_axi_w3_RRESP(2'b00)
    );

    // ------------------------------------------------------------------ HBM memory images
    logic [511:0] w_mem_0 [W_MEM_BEATS];
    logic [511:0] w_mem_1 [W_MEM_BEATS];
    logic [511:0] w_mem_2 [W_MEM_BEATS];
    logic [511:0] w_mem_3 [W_MEM_BEATS];
    logic [511:0] act_mem_tb [ACT_BEATS];
    logic [63:0]  exp_mem [EXP_ROWS];
    logic [31:0]  cases_mem [N_CASES * 7];
    logic [63:0]  y_mem [4096];

    int proto_errors = 0;

    // ------------------------------------------------------------------ 4 independent HBM2 read models
    // Each channel has a 16-entry AR queue with simulated 12-cycle HBM read latency.
    localparam int HBM_LAT = 12;
    for (genvar c = 0; c < C; c++) begin : g_hbm_ch
        logic [63:0] q_addr [16];
        logic [7:0]  q_len  [16];
        int          q_cnt;
        int          q_head, q_tail;
        logic        r_act;
        logic [63:0] r_cur;
        logic [7:0]  r_left;
        int          r_delay;

        assign w_arready[c] = (q_cnt < 15);
        assign w_rvalid[c]  = r_act && (r_delay == 0);
        assign w_rlast[c]   = r_act && (r_delay == 0) && (r_left == 8'd0);

        logic [31:0] word_idx;
        assign word_idx = r_cur[37:6];

        always_comb begin
            if (word_idx < W_MEM_BEATS) begin
                if (c == 0)      w_rdata[c] = w_mem_0[word_idx];
                else if (c == 1) w_rdata[c] = w_mem_1[word_idx];
                else if (c == 2) w_rdata[c] = w_mem_2[word_idx];
                else             w_rdata[c] = w_mem_3[word_idx];
            end else begin
                w_rdata[c] = 512'd0;
            end
        end

        always_ff @(posedge clk) begin
            if (!rst_n) begin
                q_cnt   <= 0;
                q_head  <= 0;
                q_tail  <= 0;
                r_act   <= 1'b0;
                r_cur   <= 64'd0;
                r_left  <= 8'd0;
                r_delay <= 0;
            end else begin
                logic enq, deq;
                enq = w_arvalid[c] && w_arready[c];
                deq = 1'b0;

                if (enq) begin
                    // Strict AXI4 protocol assertions (SUPPORTS_NARROW_BURST=0 + 4 KB rule)
                    logic [63:0] end_byte;
                    end_byte = w_araddr[c] + (({56'd0, w_arlen[c]} + 64'd1) << 6) - 64'd1;
                    if (w_arsize[c] != 3'd6 || w_araddr[c][5:0] != 6'd0 ||
                        w_araddr[c][63:12] != end_byte[63:12]) begin
                        $display("PROTO ERROR w%0d AR: addr=0x%0h len=%0d size=%0d",
                                 c, w_araddr[c], w_arlen[c], w_arsize[c]);
                        proto_errors <= proto_errors + 1;
                    end
                    q_addr[q_tail] <= w_araddr[c];
                    q_len[q_tail]  <= w_arlen[c];
                    q_tail         <= (q_tail + 1) & 15;
                end

                if (!r_act) begin
                    if (q_cnt > 0) begin
                        r_act   <= 1'b1;
                        r_cur   <= q_addr[q_head];
                        r_left  <= q_len[q_head];
                        r_delay <= HBM_LAT;
                        q_head  <= (q_head + 1) & 15;
                        deq     = 1'b1;
                    end
                end else if (r_delay > 0) begin
                    r_delay <= r_delay - 1;
                end else if (w_rready[c]) begin
                    if (r_left == 8'd0) begin
                        if (q_cnt > 0) begin
                            // Back-to-back pipelined burst: zero bubble between bursts!
                            r_cur   <= q_addr[q_head];
                            r_left  <= q_len[q_head];
                            r_delay <= 0;
                            q_head  <= (q_head + 1) & 15;
                            deq     = 1'b1;
                        end else begin
                            r_act <= 1'b0;
                        end
                    end else begin
                        r_cur  <= r_cur + 64'd64;
                        r_left <= r_left - 8'd1;
                    end
                end

                q_cnt <= q_cnt + (enq ? 1 : 0) - (deq ? 1 : 0);
            end
        end
    end

    // ------------------------------------------------------------------ Shared I/O AXI4 slave (act read + y write)
    logic        io_r_act = 0;
    logic [63:0] io_r_cur = 0;
    logic [7:0]  io_r_left = 0;

    logic        io_w_act = 0;
    logic [63:0] io_w_cur = 0;
    logic [7:0]  io_w_left = 0;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            io_r_act   <= 1'b0;
            io_rvalid  <= 1'b0;
            io_rlast   <= 1'b0;
            io_arready <= 1'b1;
            io_w_act   <= 1'b0;
            io_awready <= 1'b1;
            io_wready  <= 1'b0;
            io_bvalid  <= 1'b0;
        end else begin
            // Read channel (act)
            if (!io_r_act && io_arvalid && io_arready) begin
                logic [63:0] end_b;
                end_b = io_araddr + (({56'd0, io_arlen} + 64'd1) << 6) - 64'd1;
                if (io_arsize != 3'd6 || io_araddr[5:0] != 6'd0 || io_araddr[63:12] != end_b[63:12]) begin
                    $display("PROTO ERROR io AR: addr=0x%0h len=%0d size=%0d", io_araddr, io_arlen, io_arsize);
                    proto_errors <= proto_errors + 1;
                end
                io_r_act   <= 1'b1;
                io_arready <= 1'b0;
                io_r_cur   <= io_araddr;
                io_r_left  <= io_arlen;
                io_rvalid  <= 1'b1;
                io_rlast   <= (io_arlen == 8'd0);
                io_rdata   <= act_mem_tb[io_araddr[37:6]];
            end else if (io_r_act && io_rvalid && io_rready) begin
                if (io_r_left == 8'd0) begin
                    io_r_act   <= 1'b0;
                    io_rvalid  <= 1'b0;
                    io_rlast   <= 1'b0;
                    io_arready <= 1'b1;
                end else begin
                    logic [63:0] nxt;
                    nxt = io_r_cur + 64'd64;
                    io_r_cur  <= nxt;
                    io_r_left <= io_r_left - 8'd1;
                    io_rlast  <= (io_r_left == 8'd1);
                    io_rdata  <= act_mem_tb[nxt[37:6]];
                end
            end

            // Write channel (y)
            if (!io_w_act && !io_bvalid && io_awvalid && io_awready) begin
                logic [63:0] end_w;
                end_w = io_awaddr + (({56'd0, io_awlen} + 64'd1) << 6) - 64'd1;
                if (io_awsize != 3'd6 || io_awaddr[5:0] != 6'd0 || io_awaddr[63:12] != end_w[63:12]) begin
                    $display("PROTO ERROR io AW: addr=0x%0h len=%0d size=%0d", io_awaddr, io_awlen, io_awsize);
                    proto_errors <= proto_errors + 1;
                end
                io_w_act   <= 1'b1;
                io_awready <= 1'b0;
                io_wready  <= 1'b1;
                io_w_cur   <= io_awaddr;
                io_w_left  <= io_awlen;
            end else if (io_w_act && io_wvalid && io_wready) begin
                for (int r = 0; r < 8; r++) begin
                    y_mem[(io_w_cur >> 3) + r] <= io_wdata[64 * r +: 64];
                end
                if (io_w_left == 8'd0) begin
                    if (!io_wlast) begin
                        $display("PROTO ERROR io WLAST missing");
                        proto_errors <= proto_errors + 1;
                    end
                    io_w_act  <= 1'b0;
                    io_wready <= 1'b0;
                    io_bvalid <= 1'b1;
                end else begin
                    io_w_cur  <= io_w_cur + 64'd64;
                    io_w_left <= io_w_left - 8'd1;
                end
            end else if (io_bvalid && io_bready) begin
                io_bvalid  <= 1'b0;
                io_awready <= 1'b1;
            end
        end
    end

    // ------------------------------------------------------------------ AXI4-Lite tasks
    task automatic axil_write(input logic [7:0] addr, input logic [31:0] data);
        @(negedge clk);
        s_awaddr  = addr;
        s_awvalid = 1'b1;
        s_wdata   = data;
        s_wvalid  = 1'b1;
        s_bready  = 1'b1;
        begin
            logic aw_done, w_done;
            aw_done = 1'b0;
            w_done  = 1'b0;
            while (!aw_done || !w_done) begin
                @(posedge clk);
                if (s_awvalid && s_awready) aw_done = 1'b1;
                if (s_wvalid  && s_wready)  w_done  = 1'b1;
                @(negedge clk);
                if (aw_done) s_awvalid = 1'b0;
                if (w_done)  s_wvalid  = 1'b0;
            end
        end
        while (!s_bvalid) @(posedge clk);
        @(negedge clk);
        s_bready = 1'b0;
    endtask

    task automatic axil_read(input logic [7:0] addr, output logic [31:0] data);
        @(negedge clk);
        s_araddr  = addr;
        s_arvalid = 1'b1;
        s_rready  = 1'b1;
        @(posedge clk);
        while (!s_arready) @(posedge clk);
        @(negedge clk);
        s_arvalid = 1'b0;
        @(posedge clk);
        while (!s_rvalid) @(posedge clk);
        data = s_rdata;
        @(negedge clk);
        s_rready = 1'b0;
    endtask

    // ------------------------------------------------------------------ Main test sequence
    initial begin
        int errors;
        logic [31:0] ctrl, perf, info;
        int tc, rows_per_ch, kb, gb, w_beats, w_off, act_off, y_off, total_rows;
        longint signed got, want;
        real eff_gbps, eff_macs;

        $readmemh("build/vectors/w_ch0.hex",    w_mem_0);
        $readmemh("build/vectors/w_ch1.hex",    w_mem_1);
        $readmemh("build/vectors/w_ch2.hex",    w_mem_2);
        $readmemh("build/vectors/w_ch3.hex",    w_mem_3);
        $readmemh("build/vectors/act.hex",      act_mem_tb);
        $readmemh("build/vectors/expected.hex", exp_mem);
        $readmemh("build/vectors/cases.hex",    cases_mem);

        repeat (5) @(posedge clk);
        rst_n = 1'b1;
        repeat (2) @(posedge clk);

        axil_read(8'h80, info);
        $display("INFO=0x%08x (C=%0d R=%0d P=%0d MAX_K=%0d)",
                 info, info[31:24], info[23:16], info[15:8], int'(info[7:0]) * 16 * 16);
        $fflush();

        errors = 0;
        for (tc = 0; tc < N_CASES; tc++) begin
            rows_per_ch = cases_mem[7 * tc + 0];
            kb          = cases_mem[7 * tc + 1];
            gb          = cases_mem[7 * tc + 2];
            w_beats     = cases_mem[7 * tc + 3];
            w_off       = cases_mem[7 * tc + 4];
            act_off     = cases_mem[7 * tc + 5];
            y_off       = cases_mem[7 * tc + 6];
            total_rows  = rows_per_ch * C;

            // Program addresses (byte offsets into HBM images)
            axil_write(8'h10, act_off * 64);
            axil_write(8'h14, 32'd0);
            axil_write(8'h1C, 32'd0);        // y_addr = 0
            axil_write(8'h20, 32'd0);
            axil_write(8'h28, w_off * 64);   // w0
            axil_write(8'h2C, 32'd0);
            axil_write(8'h34, w_off * 64);   // w1
            axil_write(8'h38, 32'd0);
            axil_write(8'h40, w_off * 64);   // w2
            axil_write(8'h44, 32'd0);
            axil_write(8'h4C, w_off * 64);   // w3
            axil_write(8'h50, 32'd0);
            axil_write(8'h58, rows_per_ch);
            axil_write(8'h60, kb);
            axil_write(8'h68, gb);
            axil_write(8'h70, w_beats);

            // Launch
            axil_write(8'h00, 32'd1);
            ctrl = 32'd0;
            begin
                int polls;
                polls = 0;
                while (!ctrl[1] && polls < 100000) begin
                    axil_read(8'h00, ctrl);
                    polls++;
                end
                if (!ctrl[1]) begin
                    axil_read(8'h78, perf);
                    $display("TIMEOUT case %0d perf=%0d", tc, perf);
                    $fflush();
                    $fatal(1, "hung");
                end
            end
            axil_read(8'h78, perf);

            for (int r = 0; r < total_rows; r++) begin
                got  = $signed(y_mem[r]);
                want = $signed(exp_mem[y_off + r]);
                if (got !== want) begin
                    if (errors < 10)
                        $display("MISMATCH case %0d row %0d: got %0d want %0d", tc, r, got, want);
                    errors++;
                end
            end

            // Effective HBM read bandwidth @ 250 MHz (4 ns/cycle)
            eff_gbps = (real'(w_beats) * real'(C) * 64.0) / (real'(perf) * 4.0);
            eff_macs = (real'(total_rows) * real'(kb * P)) / real'(perf);
            $display("case %0d: N=%4d K=%4d G=%3d  cycles=%6d  eff_MACs/cyc=%5.1f/512  HBM_BW@250MHz=%5.1f GB/s",
                     tc, total_rows, kb * P, gb * P, perf, eff_macs, eff_gbps);
            $fflush();
        end

        if (errors == 0 && proto_errors == 0)
            $display("TEST PASSED");
        else
            $display("TEST FAILED: %0d data mismatches, %0d proto errors", errors, proto_errors);
        $finish;
    end
endmodule
