// Lab 21 End-to-End Testbench: Full On-Chip Transformer SwiGLU MLP Block + W8A8 Self-Attention
// running on npu_vpu_u50_top (Lab 20 MXU + Lab 21 VPU + shared URAM scratchpads).
//
// Asserts ZERO m_axi_io transactions during all on-chip compute steps (MLP steps 2..10 and
// Attention steps 13..15) and checks bit-exact outputs against vpu_golden.py.
`timescale 1ns/1ps
module tb #(
    parameter int N           = 8,
    parameter int SRAM_DEPTH  = 1024,
    parameter int GAMMA_DEPTH = 256,
    parameter int MAX_TOKENS  = 64,
    parameter bit USE_DSP     = 1'b1
);
    localparam int W_MEM_BEATS  = 65536;
    localparam int IO_MEM_BEATS = 16384;
    localparam int RD_LAT       = 8;

    localparam logic [63:0] W_BASE  = 64'h0000_0001_0000_0000;
    localparam logic [63:0] IO_BASE = 64'h0000_0002_0000_0000;

    logic ap_clk = 1'b0;
    always #5 ap_clk = ~ap_clk;
    logic ap_rst_n = 1'b0;

    // AXI4-Lite control
    logic        s_awvalid, s_awready, s_wvalid, s_wready, s_bvalid, s_bready;
    logic [11:0] s_awaddr, s_araddr;
    logic [31:0] s_wdata, s_rdata;
    logic [3:0]  s_wstrb;
    logic [1:0]  s_bresp, s_rresp;
    logic        s_arvalid, s_arready, s_rvalid, s_rready;

    // m_axi_io
    logic         io_awvalid, io_awready, io_wvalid, io_wready, io_wlast, io_bvalid, io_bready;
    logic [63:0]  io_awaddr, io_araddr, io_wstrb;
    logic [7:0]   io_awlen, io_arlen;
    logic [2:0]   io_awsize, io_arsize, io_awprot, io_arprot;
    logic [1:0]   io_awburst, io_arburst, io_awlock, io_arlock;
    logic [3:0]   io_awcache, io_arcache, io_awqos, io_arqos, io_awregion, io_arregion;
    logic [0:0]   io_awid, io_arid;
    logic [511:0] io_wdata, io_rdata;
    logic         io_arvalid, io_arready, io_rvalid, io_rready, io_rlast;

    // m_axi_w
    logic         w_arvalid, w_arready, w_rvalid, w_rready, w_rlast;
    logic [63:0]  w_araddr;
    logic [7:0]   w_arlen;
    logic [2:0]   w_arsize, w_arprot;
    logic [1:0]   w_arburst, w_arlock;
    logic [3:0]   w_arcache, w_arqos, w_arregion;
    logic [0:0]   w_arid;
    logic [511:0] w_rdata;

    npu_vpu_u50_top #(
        .N           (N),
        .SRAM_DEPTH  (SRAM_DEPTH),
        .GAMMA_DEPTH (GAMMA_DEPTH),
        .MAX_TOKENS  (MAX_TOKENS),
        .USE_DSP     (USE_DSP)
    ) dut (
        .ap_clk                (ap_clk),
        .ap_rst_n              (ap_rst_n),
        .s_axi_control_AWVALID (s_awvalid),
        .s_axi_control_AWREADY (s_awready),
        .s_axi_control_AWADDR  (s_awaddr),
        .s_axi_control_WVALID  (s_wvalid),
        .s_axi_control_WREADY  (s_wready),
        .s_axi_control_WDATA   (s_wdata),
        .s_axi_control_WSTRB   (s_wstrb),
        .s_axi_control_ARVALID (s_arvalid),
        .s_axi_control_ARREADY (s_arready),
        .s_axi_control_ARADDR  (s_araddr),
        .s_axi_control_RVALID  (s_rvalid),
        .s_axi_control_RREADY  (s_rready),
        .s_axi_control_RDATA   (s_rdata),
        .s_axi_control_RRESP   (s_rresp),
        .s_axi_control_BVALID  (s_bvalid),
        .s_axi_control_BREADY  (s_bready),
        .s_axi_control_BRESP   (s_bresp),
        .m_axi_io_AWVALID      (io_awvalid),
        .m_axi_io_AWREADY      (io_awready),
        .m_axi_io_AWADDR       (io_awaddr),
        .m_axi_io_AWID         (io_awid),
        .m_axi_io_AWLEN        (io_awlen),
        .m_axi_io_AWSIZE       (io_awsize),
        .m_axi_io_AWBURST      (io_awburst),
        .m_axi_io_AWLOCK       (io_awlock),
        .m_axi_io_AWCACHE      (io_awcache),
        .m_axi_io_AWPROT       (io_awprot),
        .m_axi_io_AWQOS        (io_awqos),
        .m_axi_io_AWREGION     (io_awregion),
        .m_axi_io_WVALID       (io_wvalid),
        .m_axi_io_WREADY       (io_wready),
        .m_axi_io_WDATA        (io_wdata),
        .m_axi_io_WSTRB        (io_wstrb),
        .m_axi_io_WLAST        (io_wlast),
        .m_axi_io_BVALID       (io_bvalid),
        .m_axi_io_BREADY       (io_bready),
        .m_axi_io_BRESP        (2'b00),
        .m_axi_io_BID          (1'b0),
        .m_axi_io_ARVALID      (io_arvalid),
        .m_axi_io_ARREADY      (io_arready),
        .m_axi_io_ARADDR       (io_araddr),
        .m_axi_io_ARID         (io_arid),
        .m_axi_io_ARLEN        (io_arlen),
        .m_axi_io_ARSIZE       (io_arsize),
        .m_axi_io_ARBURST      (io_arburst),
        .m_axi_io_ARLOCK       (io_arlock),
        .m_axi_io_ARCACHE      (io_arcache),
        .m_axi_io_ARPROT       (io_arprot),
        .m_axi_io_ARQOS        (io_arqos),
        .m_axi_io_ARREGION     (io_arregion),
        .m_axi_io_RVALID       (io_rvalid),
        .m_axi_io_RREADY       (io_rready),
        .m_axi_io_RDATA        (io_rdata),
        .m_axi_io_RLAST        (io_rlast),
        .m_axi_io_RID          (1'b0),
        .m_axi_io_RRESP        (2'b00),
        .m_axi_w_ARVALID       (w_arvalid),
        .m_axi_w_ARREADY       (w_arready),
        .m_axi_w_ARADDR        (w_araddr),
        .m_axi_w_ARID          (w_arid),
        .m_axi_w_ARLEN         (w_arlen),
        .m_axi_w_ARSIZE        (w_arsize),
        .m_axi_w_ARBURST       (w_arburst),
        .m_axi_w_ARLOCK        (w_arlock),
        .m_axi_w_ARCACHE       (w_arcache),
        .m_axi_w_ARPROT        (w_arprot),
        .m_axi_w_ARQOS         (w_arqos),
        .m_axi_w_ARREGION      (w_arregion),
        .m_axi_w_RVALID        (w_rvalid),
        .m_axi_w_RREADY        (w_rready),
        .m_axi_w_RDATA         (w_rdata),
        .m_axi_w_RLAST         (w_rlast),
        .m_axi_w_RID           (1'b0),
        .m_axi_w_RRESP         (2'b00)
    );

    // =========================================================================
    // HBM[0] (weights) & HBM[1] (I/O) behavioral memories + AXI4 BFMs
    // =========================================================================
    logic [511:0] w_mem  [W_MEM_BEATS];
    logic [511:0] io_mem [IO_MEM_BEATS];
    logic [63:0]  exp_mlp  [65536];
    logic [63:0]  exp_attn [65536];
    logic [31:0]  cmds     [512];

    logic forbid_io_traffic = 1'b0;
    int   io_tx_count       = 0;

    // m_axi_w Read BFM
    logic [63:0] w_q_addr [16];
    logic [7:0]  w_q_len  [16];
    int          w_q_cnt  [16];
    int          w_q_head = 0, w_q_tail = 0, w_q_num = 0;
    logic [63:0] w_act_addr;
    int          w_act_rem = 0;
    assign w_arready = (w_q_num < 14);
    assign w_rvalid  = (w_act_rem > 0);
    assign w_rlast   = (w_act_rem == 1);
    assign w_rdata   = w_mem[(w_act_addr - W_BASE) >> 6];

    always_ff @(posedge ap_clk) begin
        if (!ap_rst_n) begin
            w_q_head <= 0; w_q_tail <= 0; w_q_num <= 0; w_act_rem <= 0;
        end else begin
            int idx;
            for (int k = 0; k < w_q_num; k++) begin
                idx = (w_q_head + k) & 15;
                if (w_q_cnt[idx] > 0) w_q_cnt[idx] <= w_q_cnt[idx] - 1;
            end
            if (w_arvalid && w_arready) begin
                w_q_addr[w_q_tail] <= w_araddr;
                w_q_len[w_q_tail]  <= w_arlen;
                w_q_cnt[w_q_tail]  <= RD_LAT;
                w_q_tail           <= (w_q_tail + 1) & 15;
                w_q_num            <= w_q_num + 1;
            end
            if (w_act_rem > 0) begin
                if (w_rready) begin
                    w_act_addr <= w_act_addr + 64'd64;
                    w_act_rem  <= w_act_rem - 1;
                end
            end else if ((w_q_num > 0) && (w_q_cnt[w_q_head] == 0)) begin
                w_act_addr <= w_q_addr[w_q_head];
                w_act_rem  <= int'(w_q_len[w_q_head]) + 1;
                w_q_head   <= (w_q_head + 1) & 15;
                w_q_num    <= w_q_num - 1 + ((w_arvalid && w_arready) ? 1 : 0);
            end
        end
    end

    // m_axi_io Read & Write BFM
    logic [63:0] ior_addr;
    int          ior_rem = 0, ior_wait = 0;
    assign io_arready = (ior_rem == 0) && (ior_wait == 0);
    assign io_rvalid  = (ior_rem > 0) && (ior_wait == 0);
    assign io_rlast   = (ior_rem == 1);
    assign io_rdata   = io_mem[(ior_addr - IO_BASE) >> 6];

    logic [63:0] iow_addr;
    int          iow_rem = 0;
    logic        iow_b = 1'b0;
    assign io_awready = (iow_rem == 0) && !iow_b;
    assign io_wready  = (iow_rem > 0);
    assign io_bvalid  = iow_b;

    always_ff @(posedge ap_clk) begin
        if (!ap_rst_n) begin
            ior_rem <= 0; ior_wait <= 0; iow_rem <= 0; iow_b <= 1'b0;
        end else begin
            if (forbid_io_traffic && (io_arvalid || io_awvalid || io_wvalid))
                $fatal(1, "FAIL: unexpected m_axi_io traffic during on-chip compute!");
            if (io_arvalid && io_arready) begin
                ior_addr <= io_araddr; ior_rem <= int'(io_arlen) + 1; ior_wait <= RD_LAT;
                io_tx_count <= io_tx_count + 1;
            end else if (ior_wait > 0) begin
                ior_wait <= ior_wait - 1;
            end else if (ior_rem > 0 && io_rready) begin
                ior_addr <= ior_addr + 64'd64; ior_rem <= ior_rem - 1;
            end

            if (io_awvalid && io_awready) begin
                iow_addr <= io_awaddr; iow_rem <= int'(io_awlen) + 1;
                io_tx_count <= io_tx_count + 1;
            end else if (iow_rem > 0 && io_wvalid && io_wready) begin
                io_mem[(iow_addr - IO_BASE) >> 6] <= io_wdata;
                iow_addr <= iow_addr + 64'd64;
                iow_rem  <= iow_rem - 1;
                if (iow_rem == 1) iow_b <= 1'b1;
            end else if (iow_b && io_bready) begin
                iow_b <= 1'b0;
            end
        end
    end

    // AXI4-Lite helper tasks
    task automatic axil_write(input logic [11:0] addr, input logic [31:0] data);
        @(negedge ap_clk);
        s_awvalid = 1'b1; s_awaddr = addr;
        s_wvalid  = 1'b1; s_wdata  = data; s_wstrb = 4'hF;
        s_bready  = 1'b1;
        do begin
            #1;
            if (s_awready && s_wready) begin
                @(posedge ap_clk); break;
            end
            @(posedge ap_clk);
        end while (1);
        @(negedge ap_clk);
        s_awvalid = 1'b0; s_wvalid = 1'b0;
        do begin
            #1;
            if (s_bvalid) begin
                @(posedge ap_clk); break;
            end
            @(posedge ap_clk);
        end while (1);
        @(negedge ap_clk);
        s_bready = 1'b0;
    endtask

    task automatic axil_read(input logic [11:0] addr, output logic [31:0] data);
        @(negedge ap_clk);
        s_arvalid = 1'b1; s_araddr = addr; s_rready = 1'b1;
        do begin
            #1;
            if (s_arready) begin
                @(posedge ap_clk); break;
            end
            @(posedge ap_clk);
        end while (1);
        @(negedge ap_clk);
        s_arvalid = 1'b0;
        do begin
            #1;
            if (s_rvalid) begin
                data = s_rdata;
                @(posedge ap_clk); break;
            end
            @(posedge ap_clk);
        end while (1);
        @(negedge ap_clk);
        s_rready = 1'b0;
    endtask

    initial begin
        int n_cmds, c, i, mlp_off, mlp_n, attn_off, attn_n, cmd_off, cmd_nb, mlp_err, attn_err, wd;
        int io_off, w_off, no_io;
        logic [31:0] info, cap, ctrl, cyc, cw0, cw1, cw2, cw3, cw4, cw5;
        logic [31:0] seq_mlp_cyc, seq_mlp_onchip_cyc, seq_attn_cyc;
        logic [63:0] io_a, w_a, got_v, exp_v;
        int beat_idx, lane_idx;
        longint mlp_tot_cyc, attn_tot_cyc;

        $readmemh("build/mlp_vectors/w_mem.hex",    w_mem);
        $readmemh("build/mlp_vectors/io_mem.hex",   io_mem);
        $readmemh("build/mlp_vectors/exp_mlp.hex",  exp_mlp);
        $readmemh("build/mlp_vectors/exp_attn.hex", exp_attn);
        $readmemh("build/mlp_vectors/cmds.hex",     cmds);

        s_awvalid = 0; s_wvalid = 0; s_bready = 0; s_arvalid = 0; s_rready = 0;
        s_awaddr = 0; s_wdata = 0; s_wstrb = 0; s_araddr = 0;

        repeat (8) @(posedge ap_clk);
        ap_rst_n = 1'b1;
        repeat (4) @(posedge ap_clk);

        axil_read(12'h060, info);
        axil_read(12'h064, cap);
        $display("NPU INFO=0x%08x (N=%0d USE_DSP=%0d SRAM_AW=%0d GAM_AW=%0d) CAP=0x%08x",
                 info, info[31:24], info[23:16], info[15:8], info[7:0], cap);
        if (!cap[3]) $fatal(1, "Expected CAP[3]=CMD_SEQ set");

        n_cmds   = int'(cmds[0]);
        mlp_off  = int'(cmds[1]);
        mlp_n    = int'(cmds[2]);
        attn_off = int'(cmds[3]);
        attn_n   = int'(cmds[4]);
        cmd_off  = int'(cmds[5]);
        cmd_nb   = int'(cmds[6]);

        mlp_tot_cyc  = 0;
        attn_tot_cyc = 0;

        for (c = 0; c < n_cmds; c++) begin
            cw0    = cmds[10 + c*10 + 0];
            cw1    = cmds[10 + c*10 + 1];
            cw2    = cmds[10 + c*10 + 2];
            cw3    = cmds[10 + c*10 + 3];
            cw4    = cmds[10 + c*10 + 4];
            cw5    = cmds[10 + c*10 + 5];
            io_off = int'(cmds[10 + c*10 + 6]);
            w_off  = int'(cmds[10 + c*10 + 7]);
            no_io  = int'(cmds[10 + c*10 + 8]);

            io_a = IO_BASE + 64'(io_off) * 64'd64;
            w_a  = W_BASE  + 64'(w_off)  * 64'd64;

            axil_write(12'h010, io_a[31:0]);
            axil_write(12'h014, io_a[63:32]);
            axil_write(12'h01C, w_a[31:0]);
            axil_write(12'h020, w_a[63:32]);
            axil_write(12'h028, cw0);
            axil_write(12'h030, cw1);
            axil_write(12'h038, cw2);
            axil_write(12'h040, cw3);
            axil_write(12'h048, cw4);
            axil_write(12'h050, cw5);

            forbid_io_traffic = (no_io != 0);
            axil_write(12'h000, 32'h1);
            wd = 0;
            do begin
                axil_read(12'h000, ctrl);
                wd++;
                if (wd > 20000) begin
                    $display("DBG state=%0d stw_state=%0d beats_left=%0d bl=%0d bib=%0d iow_rem=%0d iow_b=%0d awv=%0d wv=%0d wl=%0d",
                             dut.u_core.state, dut.u_core.stw_state, dut.u_core.stw_beats_left,
                             dut.u_core.stw_burst_len, dut.u_core.stw_beat_in_burst,
                             iow_rem, iow_b, io_awvalid, io_wvalid, io_wlast);
                    $fatal(1, "TIMEOUT on cmd %0d (type=%0d)", c, cw0[3:0]);
                end
            end while (!ctrl[1]);
            forbid_io_traffic = 1'b0;

            axil_read(12'h058, cyc);
            if (c < 12) mlp_tot_cyc  += cyc;
            else        attn_tot_cyc += cyc;
            $display("  cmd %2d (type=%0d sub=%0d no_io=%0d): %6d cycles",
                     c, cw0[3:0], cw0[7:4], no_io, cyc);
        end

        // Verify MLP output
        mlp_err = 0;
        for (i = 0; i < mlp_n; i++) begin
            beat_idx = mlp_off + (i >> 3);
            lane_idx = i & 7;
            got_v    = io_mem[beat_idx][64*lane_idx +: 64];
            exp_v    = exp_mlp[i];
            if (got_v !== exp_v) begin
                if (mlp_err < 8)
                    $display("  MLP MISMATCH idx=%0d: got %0d, exp %0d", i, $signed(got_v), $signed(exp_v));
                mlp_err++;
            end
        end

        // Verify Attention output
        attn_err = 0;
        for (i = 0; i < attn_n; i++) begin
            beat_idx = attn_off + (i >> 3);
            lane_idx = i & 7;
            got_v    = io_mem[beat_idx][64*lane_idx +: 64];
            exp_v    = exp_attn[i];
            if (got_v !== exp_v) begin
                if (attn_err < 8)
                    $display("  ATTN MISMATCH idx=%0d: got %0d, exp %0d", i, $signed(got_v), $signed(exp_v));
                attn_err++;
            end
        end

        $display("Direct   MLP Block (12 ap_start):    %0d vals, %0d cyc, mismatches=%0d",
                 mlp_n, mlp_tot_cyc, mlp_err);
        $display("Direct   Attn Block (5 ap_start):    %0d vals, %0d cyc, mismatches=%0d",
                 attn_n, attn_tot_cyc, attn_err);
        if ((mlp_err != 0) || (attn_err != 0))
            $fatal(1, "FAIL (direct): mlp_err=%0d attn_err=%0d", mlp_err, attn_err);

        // =====================================================================
        // Sequenced single-ap_start execution via cmd_sram (CMD_LOAD_CMDS + CMD_RUN_SEQ)
        // =====================================================================
        for (i = 0; i < (mlp_n + 7) / 8; i++)  io_mem[mlp_off  + i] = 512'd0;
        for (i = 0; i < (attn_n + 7) / 8; i++) io_mem[attn_off + i] = 512'd0;

        // 1) Load all descriptors into cmd_sram[0..n_cmds-1]
        io_a = IO_BASE + 64'(cmd_off) * 64'd64;
        axil_write(12'h010, io_a[31:0]);
        axil_write(12'h014, io_a[63:32]);
        axil_write(12'h01C, W_BASE[31:0]);
        axil_write(12'h020, W_BASE[63:32]);
        axil_write(12'h028, 32'd7); // CMD_LOAD_CMDS
        axil_write(12'h030, {16'(cmd_nb), 16'(n_cmds)});
        axil_write(12'h038, 32'd0);
        axil_write(12'h040, 32'd0);
        axil_write(12'h048, 32'd0); // dst_slot = PC 0
        axil_write(12'h050, 32'd0);
        axil_write(12'h000, 32'h1);
        wd = 0;
        do begin
            axil_read(12'h000, ctrl);
            wd++;
            if (wd > 20000) $fatal(1, "TIMEOUT on CMD_LOAD_CMDS");
        end while (!ctrl[1]);

        // 2) Run full 12-op MLP block in ONE ap_start (base pointers IO_BASE / W_BASE)
        axil_write(12'h010, IO_BASE[31:0]);
        axil_write(12'h014, IO_BASE[63:32]);
        axil_write(12'h01C, W_BASE[31:0]);
        axil_write(12'h020, W_BASE[63:32]);
        axil_write(12'h028, 32'd8);  // CMD_RUN_SEQ
        axil_write(12'h030, 32'd12); // num_cmds = 12
        axil_write(12'h040, 32'd0);  // start_pc = 0
        axil_write(12'h000, 32'h1);
        wd = 0;
        do begin
            axil_read(12'h000, ctrl);
            wd++;
            if (wd > 100000) $fatal(1, "TIMEOUT on CMD_RUN_SEQ (MLP 12 ops)");
        end while (!ctrl[1]);
        axil_read(12'h058, seq_mlp_cyc);

        // 3) Run the 9 on-chip MLP ops (pc=2..10) in ONE ap_start with forbid_io_traffic=1
        axil_write(12'h028, 32'd8); // CMD_RUN_SEQ
        axil_write(12'h030, 32'd9); // num_cmds = 9
        axil_write(12'h040, 32'd2); // start_pc = 2
        forbid_io_traffic = 1'b1;
        axil_write(12'h000, 32'h1);
        wd = 0;
        do begin
            axil_read(12'h000, ctrl);
            wd++;
            if (wd > 100000) $fatal(1, "TIMEOUT on CMD_RUN_SEQ (MLP 9 on-chip ops)");
        end while (!ctrl[1]);
        forbid_io_traffic = 1'b0;
        axil_read(12'h058, seq_mlp_onchip_cyc);

        // 4) Run full 5-op Attention block (pc=12..16) in ONE ap_start
        axil_write(12'h028, 32'd8);  // CMD_RUN_SEQ
        axil_write(12'h030, 32'd5);  // num_cmds = 5
        axil_write(12'h040, 32'd12); // start_pc = 12
        axil_write(12'h000, 32'h1);
        wd = 0;
        do begin
            axil_read(12'h000, ctrl);
            wd++;
            if (wd > 100000) $fatal(1, "TIMEOUT on CMD_RUN_SEQ (Attn 5 ops)");
        end while (!ctrl[1]);
        axil_read(12'h058, seq_attn_cyc);

        // Re-verify MLP & Attention outputs produced by CMD_RUN_SEQ
        mlp_err = 0;
        for (i = 0; i < mlp_n; i++) begin
            beat_idx = mlp_off + (i >> 3);
            lane_idx = i & 7;
            if (io_mem[beat_idx][64*lane_idx +: 64] !== exp_mlp[i]) mlp_err++;
        end
        attn_err = 0;
        for (i = 0; i < attn_n; i++) begin
            beat_idx = attn_off + (i >> 3);
            lane_idx = i & 7;
            if (io_mem[beat_idx][64*lane_idx +: 64] !== exp_attn[i]) attn_err++;
        end

        $display("Seq 1x   MLP Block (1 ap_start):     e2e=%0d cyc, onchip(0-IO)=%0d cyc, mismatches=%0d",
                 seq_mlp_cyc, seq_mlp_onchip_cyc, mlp_err);
        $display("Seq 1x   Attn Block (1 ap_start):    e2e=%0d cyc, mismatches=%0d",
                 seq_attn_cyc, attn_err);
        if ((mlp_err != 0) || (attn_err != 0))
            $fatal(1, "FAIL (seq): mlp_err=%0d attn_err=%0d", mlp_err, attn_err);
        $display("TEST PASSED");
        $finish;
    end
endmodule
