// Lab 10 Kernel Testbench: verifies systolic_gemm_u50_top (build-time N, W4A8, USE_DSP)
// against pipelined 512-bit AXI4 HBM models for both m_axi_w (HBM[0]) and m_axi_io (HBM[1]).
//
// Checks:
//   * INFO register matches build-time (N, W_BITS=4, USE_DSP, log2(SRAM_DEPTH))
//   * Strict AXI4 protocol assertions on both m_axi_w and m_axi_io:
//       - AxSIZE == 6 (full 64-byte beats; SUPPORTS_NARROW_BURST=0 safe)
//       - AxADDR[5:0] == 0 (64-byte aligned)
//       - Zero 4 KB (0x1000) burst boundary crossings
//   * Zero m_axi_io traffic during pure SRAM COMPUTE (op_flags = 0x2)
//   * Bit-exact match against common/quant.py gemv_w4a8_golden across single-call (0x7) and
//     split (0x1 LOAD_ACT -> 0x2 COMPUTE -> 0x4 STORE_OUT) multi-tile W4A8 GEMMs
`timescale 1ns/1ps

module tb;
    `include "params.svh"

    parameter int N          = 32;
    parameter int SRAM_DEPTH = 512;
    parameter bit USE_DSP    = 1'b0;

    localparam int HBM_LAT   = 12;
    localparam int Y_MEM_BEATS = (EXP_VALS + 7) / 8 + 64;

    logic clk = 1'b0;
    always #2 clk = ~clk; // 250 MHz
    logic rst_n = 1'b0;

    // AXI4-Lite control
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

    // 512-bit AXI4 I/O (HBM[1]: act read + y write)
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

    // 512-bit AXI4 weight+scale master (HBM[0])
    logic         w_arvalid, w_arready = 1;
    logic [63:0]  w_araddr;
    logic [0:0]   w_arid;
    logic [7:0]   w_arlen;
    logic [2:0]   w_arsize;
    logic [1:0]   w_arburst, w_arlock;
    logic [3:0]   w_arcache, w_arqos, w_arregion;
    logic [2:0]   w_arprot;
    logic         w_rvalid = 0, w_rready, w_rlast = 0;
    logic [511:0] w_rdata = '0;

    systolic_gemm_u50_top #(
        .N          (N),
        .SRAM_DEPTH (SRAM_DEPTH),
        .USE_DSP    (USE_DSP)
    ) dut (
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

        .m_axi_w_ARVALID(w_arvalid), .m_axi_w_ARREADY(w_arready), .m_axi_w_ARADDR(w_araddr),
        .m_axi_w_ARID(w_arid), .m_axi_w_ARLEN(w_arlen), .m_axi_w_ARSIZE(w_arsize),
        .m_axi_w_ARBURST(w_arburst), .m_axi_w_ARLOCK(w_arlock), .m_axi_w_ARCACHE(w_arcache),
        .m_axi_w_ARPROT(w_arprot), .m_axi_w_ARQOS(w_arqos), .m_axi_w_ARREGION(w_arregion),
        .m_axi_w_RVALID(w_rvalid), .m_axi_w_RREADY(w_rready), .m_axi_w_RDATA(w_rdata),
        .m_axi_w_RLAST(w_rlast), .m_axi_w_RID(1'b0), .m_axi_w_RRESP(2'b00)
    );

    // =========================================================================
    // Backing HBM memories
    // =========================================================================
    logic [511:0] w_mem   [W_MEM_BEATS];
    logic [511:0] act_mem [ACT_BEATS];
    logic [511:0] y_mem   [Y_MEM_BEATS];
    logic [63:0]  exp_mem [EXP_VALS];
    logic [31:0]  cases   [N_CASES * 10];

    localparam logic [63:0] ACT_BASE = 64'h0000_0001_0000_0000;
    localparam logic [63:0] Y_BASE   = 64'h0000_0002_0000_0000;
    localparam logic [63:0] W_BASE   = 64'h0000_0003_0000_0000;

    wire _unused_tb = &{1'b0, s_rresp, s_bresp, interrupt,
        io_awid, io_awlock, io_awcache, io_awqos, io_awregion, io_awprot, io_wstrb,
        io_arid, io_arlock, io_arcache, io_arqos, io_arregion, io_arprot,
        w_arid, w_arlock, w_arcache, w_arqos, w_arregion, w_arprot};

    // Monitor to verify zero m_axi_io activity during pure-SRAM COMPUTE phase
    bit forbid_io_traffic = 1'b0;

    always @(posedge clk) begin
        if (rst_n && forbid_io_traffic) begin
            if (io_arvalid || io_awvalid || io_wvalid) begin
                $fatal(1, "FAIL: m_axi_io traffic observed during pure-SRAM COMPUTE phase!");
            end
        end
    end

    // =========================================================================
    // Strict AXI4 protocol checker helper
    // =========================================================================
    function automatic void check_burst(
        input string       tag,
        input logic [63:0] addr,
        input logic [7:0]  len,
        input logic [2:0]  size,
        input logic [1:0]  burst
    );
        logic [63:0] end_addr;
        if (size !== 3'd6)
            $fatal(1, "AXI FAIL [%s]: size=%0d (expected 6)", tag, size);
        if (burst !== 2'b01)
            $fatal(1, "AXI FAIL [%s]: burst=%0d (expected INCR=1)", tag, burst);
        if (addr[5:0] !== 6'd0)
            $fatal(1, "AXI FAIL [%s]: unaligned addr=0x%016h", tag, addr);
        end_addr = addr + (64'(len) + 64'd1) * 64'd64 - 64'd1;
        if (addr[63:12] !== end_addr[63:12])
            $fatal(1, "AXI FAIL [%s]: 4KB crossing addr=0x%016h len=%0d end=0x%016h",
                   tag, addr, len, end_addr);
    endfunction

    // =========================================================================
    // Pipelined 512-bit AXI4 Read BFM for HBM[0] (m_axi_w) with HBM_LAT cycles
    // =========================================================================
    localparam int RQ_DEPTH = 16;
    logic [63:0] w_q_addr [RQ_DEPTH];
    logic [7:0]  w_q_len  [RQ_DEPTH];
    int          w_q_rdy  [RQ_DEPTH];
    int          w_q_head = 0, w_q_tail = 0, w_q_cnt = 0;
    int          w_r_beat = 0;
    int          sim_cyc  = 0;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            sim_cyc  <= 0;
            w_q_head <= 0;
            w_q_tail <= 0;
            w_q_cnt  <= 0;
            w_r_beat <= 0;
            w_rvalid <= 1'b0;
            w_rlast  <= 1'b0;
            w_rdata  <= '0;
            w_arready <= 1'b1;
        end else begin
            sim_cyc <= sim_cyc + 1;
            w_arready <= (w_q_cnt < RQ_DEPTH - 2);

            if (w_arvalid && w_arready) begin
                check_burst("m_axi_w AR", w_araddr, w_arlen, w_arsize, w_arburst);
                w_q_addr[w_q_tail] <= w_araddr;
                w_q_len[w_q_tail]  <= w_arlen;
                w_q_rdy[w_q_tail]  <= sim_cyc + HBM_LAT;
                w_q_tail           <= (w_q_tail + 1) % RQ_DEPTH;
                w_q_cnt            <= w_q_cnt + 1;
            end

            if (w_rvalid && w_rready) begin
                if (w_rlast) begin
                    w_q_head <= (w_q_head + 1) % RQ_DEPTH;
                    w_q_cnt  <= w_q_cnt - 1 + ((w_arvalid && w_arready) ? 1 : 0);
                    w_r_beat <= 0;
                    w_rvalid <= 1'b0;
                    w_rlast  <= 1'b0;
                end else begin
                    int idx;
                    idx = int'((w_q_addr[w_q_head] - W_BASE) >> 6) + w_r_beat + 1;
                    w_r_beat <= w_r_beat + 1;
                    w_rdata  <= (idx < W_MEM_BEATS) ? w_mem[idx] : 512'hDEAD_BEEF;
                    w_rlast  <= ((w_r_beat + 1) == int'(w_q_len[w_q_head]));
                end
            end else if (!w_rvalid && (w_q_cnt > 0) && (sim_cyc >= w_q_rdy[w_q_head])) begin
                int idx;
                idx = int'((w_q_addr[w_q_head] - W_BASE) >> 6);
                w_rvalid <= 1'b1;
                w_r_beat <= 0;
                w_rdata  <= (idx < W_MEM_BEATS) ? w_mem[idx] : 512'hDEAD_BEEF;
                w_rlast  <= (w_q_len[w_q_head] == 8'd0);
            end
        end
    end

    // =========================================================================
    // 512-bit AXI4 Read + Write BFM for HBM[1] (m_axi_io)
    // =========================================================================
    logic        io_r_active = 0;
    logic [63:0] io_r_addr   = 0;
    logic [7:0]  io_r_rem    = 0;
    int          io_r_delay  = 0;

    logic        io_w_active = 0;
    logic [63:0] io_w_addr   = 0;
    logic [7:0]  io_w_rem    = 0;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            io_arready  <= 1'b1;
            io_rvalid   <= 1'b0;
            io_rlast    <= 1'b0;
            io_rdata    <= '0;
            io_r_active <= 1'b0;
            io_awready  <= 1'b1;
            io_wready   <= 1'b0;
            io_bvalid   <= 1'b0;
            io_w_active <= 1'b0;
        end else begin
            // Read channel (activations)
            if (!io_r_active && io_arvalid && io_arready) begin
                check_burst("m_axi_io AR", io_araddr, io_arlen, io_arsize, io_arburst);
                io_r_active <= 1'b1;
                io_arready  <= 1'b0;
                io_r_addr   <= io_araddr;
                io_r_rem    <= io_arlen;
                io_r_delay  <= 4;
            end else if (io_r_active) begin
                if (io_r_delay > 0) begin
                    io_r_delay <= io_r_delay - 1;
                end else if (!io_rvalid) begin
                    int idx;
                    idx = int'((io_r_addr - ACT_BASE) >> 6);
                    io_rvalid <= 1'b1;
                    io_rdata  <= (idx < ACT_BEATS) ? act_mem[idx] : 512'd0;
                    io_rlast  <= (io_r_rem == 8'd0);
                end else if (io_rvalid && io_rready) begin
                    if (io_rlast) begin
                        io_rvalid   <= 1'b0;
                        io_rlast    <= 1'b0;
                        io_r_active <= 1'b0;
                        io_arready  <= 1'b1;
                    end else begin
                        int idx;
                        io_r_addr <= io_r_addr + 64'd64;
                        io_r_rem  <= io_r_rem - 8'd1;
                        idx = int'(((io_r_addr + 64'd64) - ACT_BASE) >> 6);
                        io_rdata  <= (idx < ACT_BEATS) ? act_mem[idx] : 512'd0;
                        io_rlast  <= (io_r_rem == 8'd1);
                    end
                end
            end

            // Write channel (outputs)
            if (!io_w_active && !io_bvalid && io_awvalid && io_awready) begin
                check_burst("m_axi_io AW", io_awaddr, io_awlen, io_awsize, io_awburst);
                io_w_active <= 1'b1;
                io_awready  <= 1'b0;
                io_wready   <= 1'b1;
                io_w_addr   <= io_awaddr;
                io_w_rem    <= io_awlen;
            end else if (io_w_active) begin
                if (io_wvalid && io_wready) begin
                    int idx;
                    idx = int'((io_w_addr - Y_BASE) >> 6);
                    if (idx < Y_MEM_BEATS) y_mem[idx] <= io_wdata;
                    io_w_addr <= io_w_addr + 64'd64;
                    if (io_w_rem == 8'd0) begin
                        if (!io_wlast) $fatal(1, "AXI FAIL [m_axi_io W]: expected WLAST");
                        io_w_active <= 1'b0;
                        io_wready   <= 1'b0;
                        io_bvalid   <= 1'b1;
                    end else begin
                        if (io_wlast) $fatal(1, "AXI FAIL [m_axi_io W]: premature WLAST");
                        io_w_rem <= io_w_rem - 8'd1;
                    end
                end
            end else if (io_bvalid && io_bready) begin
                io_bvalid  <= 1'b0;
                io_awready <= 1'b1;
            end
        end
    end

    // =========================================================================
    // AXI4-Lite control tasks
    // =========================================================================
    task automatic axil_write(input logic [7:0] addr, input logic [31:0] data);
        bit aw_done, w_done;
        aw_done = 0; w_done = 0;
        @(negedge clk);
        s_awaddr  = addr;
        s_awvalid = 1'b1;
        s_wdata   = data;
        s_wvalid  = 1'b1;
        s_bready  = 1'b1;
        while (!aw_done || !w_done) begin
            #1;
            if (s_awvalid && s_awready) aw_done = 1;
            if (s_wvalid  && s_wready)  w_done  = 1;
            @(posedge clk);
            @(negedge clk);
            if (aw_done) s_awvalid = 1'b0;
            if (w_done)  s_wvalid  = 1'b0;
        end
        while (1) begin
            #1;
            if (s_bvalid) begin
                @(posedge clk);
                break;
            end
            @(posedge clk);
            @(negedge clk);
        end
        @(negedge clk);
        s_bready = 1'b0;
    endtask

    task automatic axil_read(input logic [7:0] addr, output logic [31:0] data);
        @(negedge clk);
        s_araddr  = addr;
        s_arvalid = 1'b1;
        s_rready  = 1'b1;
        while (1) begin
            #1;
            if (s_arready) begin
                @(posedge clk);
                break;
            end
            @(posedge clk);
            @(negedge clk);
        end
        @(negedge clk);
        s_arvalid = 1'b0;
        while (1) begin
            #1;
            if (s_rvalid) begin
                data = s_rdata;
                @(posedge clk);
                break;
            end
            @(posedge clk);
            @(negedge clk);
        end
        @(negedge clk);
        s_rready = 1'b0;
    endtask

    task automatic start_and_wait(input logic [3:0] flags, input bit check_no_io);
        logic [31:0] ctrl;
        axil_write(8'h5C, {28'd0, flags});
        forbid_io_traffic = check_no_io;
        axil_write(8'h00, 32'd1);
        ctrl = 32'd0;
        while (!ctrl[1]) begin
            repeat (4) @(posedge clk);
            axil_read(8'h00, ctrl);
        end
        forbid_io_traffic = 1'b0;
        if (ctrl[31] && 1'b0) $display("unused"); // silence unused ctrl bits
    endtask

    // =========================================================================
    // Main test sequence
    // =========================================================================
    initial begin
        logic [31:0] info, cap, perf_tot, perf_comp;
        int          c, i, mismatches;
        int          T, k_tiles, m_tiles, g_tiles, w_beats, w_off, act_off, y_off, split_mode, mode_w8;
        int          n_vals, beat_idx, lane_idx;
        logic [63:0] got_v, exp_v;
        logic [63:0] y_addr_case;
        logic [3:0]  f_w8;
        real         total_macs, eff_macs_cyc;

        $readmemh("build/vectors/weights.hex",  w_mem);
        $readmemh("build/vectors/act.hex",      act_mem);
        $readmemh("build/vectors/expected.hex", exp_mem);
        $readmemh("build/vectors/cases.hex",    cases);
        for (i = 0; i < Y_MEM_BEATS; i++) y_mem[i] = 512'd0;

        repeat (6) @(posedge clk);
        rst_n = 1'b1;
        repeat (4) @(posedge clk);

        axil_read(8'h6C, info);
        axil_read(8'h70, cap);
        $display("INFO=0x%08h (N=%0d W_BITS=%0d USE_DSP=%0d SRAM_DEPTH=%0d) CAP=0x%08h (DBUF=%0d W8=%0d)",
                 info, info[31:24], info[23:16], info[8], (1 << info[7:0]), cap, cap[0], cap[1]);
        if (info[31:24] !== 8'(N) || info[23:16] !== 8'd4 ||
            info[8] !== USE_DSP || (1 << info[7:0]) !== SRAM_DEPTH ||
            cap[0] !== 1'b1 || cap[1] !== USE_DSP)
            $fatal(1, "FAIL: INFO/CAP register mismatch!");

        for (c = 0; c < N_CASES; c++) begin
            T          = int'(cases[c*10 + 0]);
            k_tiles    = int'(cases[c*10 + 1]);
            m_tiles    = int'(cases[c*10 + 2]);
            g_tiles    = int'(cases[c*10 + 3]);
            w_beats    = int'(cases[c*10 + 4]);
            w_off      = int'(cases[c*10 + 5]);
            act_off    = int'(cases[c*10 + 6]);
            y_off      = int'(cases[c*10 + 7]);
            split_mode = int'(cases[c*10 + 8]);
            mode_w8    = int'(cases[c*10 + 9]);
            f_w8       = (mode_w8 != 0) ? 4'b1000 : 4'b0000;

            // Place case output at 64B-aligned beat offset in y_mem
            y_addr_case = Y_BASE;
            for (i = 0; i < Y_MEM_BEATS; i++) y_mem[i] = 512'hCAFE_BABE_DEAD_BEEF;

            axil_write(8'h10, ACT_BASE[31:0]  + 32'(act_off * 64));
            axil_write(8'h14, ACT_BASE[63:32]);
            axil_write(8'h1C, y_addr_case[31:0]);
            axil_write(8'h20, y_addr_case[63:32]);
            axil_write(8'h28, W_BASE[31:0]    + 32'(w_off * 64));
            axil_write(8'h2C, W_BASE[63:32]);
            axil_write(8'h34, 32'(T));
            axil_write(8'h3C, 32'(k_tiles));
            axil_write(8'h44, 32'(m_tiles));
            axil_write(8'h4C, 32'(g_tiles));
            axil_write(8'h54, 32'(w_beats));

            if (split_mode == 1) begin
                // Split run: stage act -> pure SRAM compute (zero m_axi_io!) -> store out
                start_and_wait(f_w8 | 4'b0001, 1'b0);
                start_and_wait(f_w8 | 4'b0010, 1'b1);
                axil_read(8'h68, perf_comp);
                start_and_wait(f_w8 | 4'b0100, 1'b0);
                axil_read(8'h64, perf_tot);
            end else begin
                start_and_wait(f_w8 | 4'b0111, 1'b0);
                axil_read(8'h64, perf_tot);
                axil_read(8'h68, perf_comp);
            end

            n_vals     = T * m_tiles * N;
            mismatches = 0;
            for (i = 0; i < n_vals; i++) begin
                beat_idx = i >> 3;
                lane_idx = i & 7;
                got_v    = y_mem[beat_idx][64*lane_idx +: 64];
                exp_v    = exp_mem[y_off + i];
                if (got_v !== exp_v) begin
                    if (mismatches < 8)
                        $display("  MISMATCH case=%0d idx=%0d: got %0d (0x%016h), exp %0d (0x%016h)",
                                 c, i, $signed(got_v), got_v, $signed(exp_v), exp_v);
                    mismatches++;
                end
            end

            total_macs   = real'(T) * real'(k_tiles * N) * real'(m_tiles * N);
            eff_macs_cyc = total_macs / real'(perf_comp);
            $display("case %0d (%s): T=%3d K=%4d N_out=%4d G=%3d split=%0d  tot_cyc=%6d  comp_cyc=%6d  eff_MACs/cyc=%6.1f/%0d  mismatches=%0d",
                     c, (mode_w8 != 0) ? "W8A8" : "W4A8", T, k_tiles*N, m_tiles*N, g_tiles*N, split_mode,
                     perf_tot, perf_comp, eff_macs_cyc, N*N, mismatches);
            if (mismatches != 0)
                $fatal(1, "FAIL: %0d mismatches in case %0d", mismatches, c);
        end

        $display("TEST PASSED");
        $finish;
    end
endmodule
