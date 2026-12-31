// Lab 21: Reusable Double-Buffered W4A8/W8A8 MXU Engine with Slot-Addressed External SRAMs.
//
// Preserves Lab 20's exact 358 MHz double-buffered weight prefetcher, wave-pipelined streamer,
// 4-entry tile_q, N scale DSP48E2s, and 4-stage RMW accumulator — while exposing external
// act_sram (3-cycle read) and out_sram (2-cycle OREG read) ports with arbitrary base slots
// (cfg_act_base, cfg_out_base) so MXU, VPU, and DMA share one URAM scratchpad cleanly.
module mxu_engine #(
    parameter int N          = 32,
    parameter int SRAM_DEPTH = 4096,
    parameter bit USE_DSP    = 1'b1
) (
    input  logic                            clk,
    input  logic                            rst_n,

    // Command interface
    input  logic                            cmd_start,
    input  logic                            cfg_mode_w8,
    input  logic [63:0]                     cfg_w_addr,
    input  logic [15:0]                     cfg_T,
    input  logic [15:0]                     cfg_k_tiles,
    input  logic [15:0]                     cfg_m_tiles,
    input  logic [15:0]                     cfg_g_tiles,
    input  logic [31:0]                     cfg_w_beats,
    input  logic [$clog2(SRAM_DEPTH)-1:0]   cfg_act_base,
    input  logic [$clog2(SRAM_DEPTH)-1:0]   cfg_out_base,
    output logic                            busy,
    output logic                            done,
    output logic [31:0]                     perf_cycles,

    // External act_sram read port (3-cycle latency: RAM -> OREG -> act_rdata_q)
    output logic [$clog2(SRAM_DEPTH)-1:0]   act_raddr,
    input  logic [8*N-1:0]                  act_rdata_q,

    // External out_sram RMW ports (2-cycle read latency: RAM -> OREG)
    output logic [$clog2(SRAM_DEPTH)-1:0]   out_raddr,
    input  logic [48*N-1:0]                 out_rdata_oreg,
    output logic                            out_we,
    output logic [$clog2(SRAM_DEPTH)-1:0]   out_waddr,
    output logic [48*N-1:0]                 out_wdata,

    // AXI4 Read-Only Weight Master (m_axi_w -> HBM[0])
    output logic                            m_axi_w_arvalid,
    input  logic                            m_axi_w_arready,
    output logic [63:0]                     m_axi_w_araddr,
    output logic [7:0]                      m_axi_w_arlen,
    output logic [2:0]                      m_axi_w_arsize,
    output logic [1:0]                      m_axi_w_arburst,
    input  logic                            m_axi_w_rvalid,
    output logic                            m_axi_w_rready,
    input  logic [511:0]                    m_axi_w_rdata
);
    localparam int SRAM_AW     = $clog2(SRAM_DEPTH);
    localparam int PSUM_W      = 24;
    localparam int ACC_W       = 48;
    localparam int OUT_W       = ACC_W * N;
    localparam bit SUPPORT_W8  = USE_DSP;
    localparam int SYS_W_BITS  = SUPPORT_W8 ? 8 : 4;
    localparam int W4_SLICE_W  = 4 * N;
    localparam int W4_PER_BEAT = 512 / W4_SLICE_W;
    localparam int W8_SLICE_W  = 8 * N;
    localparam int W8_PER_BEAT = 512 / W8_SLICE_W;
    localparam int W_SUB_W     = (W4_PER_BEAT > 1) ? $clog2(W4_PER_BEAT) : 1;
    localparam int W8_SUB_W    = (W8_PER_BEAT > 1) ? $clog2(W8_PER_BEAT) : 1;
    localparam int SCALE_BEATS = (N > 32) ? 2 : 1;

    logic               running;
    logic               mode_w8_q;
    logic [15:0]        T_q, k_tiles_q, m_tiles_q, g_tiles_q;
    logic [31:0]        total_tiles_q;
    logic [SRAM_AW-1:0] act_base_q, out_base_q;
    logic               done_q;

    assign busy = running;
    assign done = done_q;

    wire mode_w8 = SUPPORT_W8 ? mode_w8_q : 1'b0;

    // -------------------------------------------------------------------------
    // Weight + Scale HBM DMA (axi_rd_dma_512)
    // -------------------------------------------------------------------------
    logic         w_s_valid, w_s_ready, w_dma_busy;
    logic [511:0] w_s_data;

    axi_rd_dma_512 #(
        .FIFO_DEPTH (128),
        .MAX_BURST  (64)
    ) u_w_dma (
        .clk           (clk),
        .rst_n         (rst_n),
        .start         (cmd_start),
        .base_addr     (cfg_w_addr),
        .num_beats     (cfg_w_beats),
        .busy          (w_dma_busy),
        .out_valid     (w_s_valid),
        .out_ready     (w_s_ready),
        .out_data      (w_s_data),
        .m_axi_arvalid (m_axi_w_arvalid),
        .m_axi_arready (m_axi_w_arready),
        .m_axi_araddr  (m_axi_w_araddr),
        .m_axi_arlen   (m_axi_w_arlen),
        .m_axi_arsize  (m_axi_w_arsize),
        .m_axi_arburst (m_axi_w_arburst),
        .m_axi_rvalid  (m_axi_w_rvalid),
        .m_axi_rready  (m_axi_w_rready),
        .m_axi_rdata   (m_axi_w_rdata)
    );
    wire _unused_wdma = &{1'b0, w_dma_busy};

    // -------------------------------------------------------------------------
    // Weight Prefetcher + Activation Streamer + 4-entry tile_q
    // -------------------------------------------------------------------------
    typedef enum logic [1:0] {
        WL_SCALE = 2'd0,
        WL_LOAD  = 2'd1,
        WL_READY = 2'd2,
        WL_DONE  = 2'd3
    } wl_state_t;
    wl_state_t wl_state;

    typedef enum logic [1:0] {
        ST_WAIT_SWAP = 2'd0,
        ST_RUN       = 2'd1,
        ST_DRAIN     = 2'd2
    } st_state_t;
    st_state_t st_state;

    logic [15:0] wl_mt, wl_kt, wl_gt, wl_scale_idx, wl_load_cnt;
    logic [7:0]  swap_cooldown;
    logic [15:0] st_mt, st_kt, st_mt_base, st_kt_base, act_rd_idx;
    logic        act_rd_v1, act_rd_v2, act_rd_v3;
    logic        swap_v1,   swap_v2,   swap_v3;
    logic [15:0] out_recv_cnt, out_wr_cnt;
    logic [31:0] out_tiles_done;

    logic [15:0] shadow_scale [N];
    logic [15:0] tq_scale   [4][N];
    logic [15:0] tq_mt_base [4];
    logic        tq_acc     [4];
    logic [1:0]  tq_head, tq_tail;
    logic [2:0]  tq_count;
    wire         tq_full = (tq_count == 3'd4);

    logic               w_buf_valid;
    logic [511:0]       w_buf_q;
    logic [W_SUB_W-1:0] w_sub_idx;

    wire shadow_free  = (swap_cooldown == 8'd0);
    wire w_load_fire  = running && (wl_state == WL_LOAD) && shadow_free && w_buf_valid;
    wire w_sub_last   = mode_w8 ? (int'(w_sub_idx) == W8_PER_BEAT - 1)
                                : (int'(w_sub_idx) == W4_PER_BEAT - 1);
    wire w_tile_last  = (wl_load_cnt == 16'(N - 1));
    wire w_pop_scale  = running && (wl_state == WL_SCALE) && w_s_valid;
    wire w_pop_fill   = running && (wl_state == WL_LOAD) && shadow_free && !w_buf_valid && w_s_valid;
    wire w_pop_refill = w_load_fire && w_sub_last && !w_tile_last && w_s_valid;
    assign w_s_ready  = w_pop_scale || w_pop_fill || w_pop_refill;

    if (SCALE_BEATS == 1) begin : g_scale_1
        always_ff @(posedge clk) begin
            if (!rst_n) begin
                for (int c = 0; c < N; c++) shadow_scale[c] <= 16'd0;
            end else if (w_pop_scale) begin
                for (int c = 0; c < N; c++) shadow_scale[c] <= w_s_data[16*c +: 16];
            end
        end
    end else begin : g_scale_2
        always_ff @(posedge clk) begin
            if (!rst_n) begin
                for (int c = 0; c < N; c++) shadow_scale[c] <= 16'd0;
            end else if (w_pop_scale) begin
                if (wl_scale_idx == 16'd0) begin
                    for (int c = 0; c < 32; c++) shadow_scale[c] <= w_s_data[16*c +: 16];
                end else begin
                    for (int c = 0; c < N - 32; c++) shadow_scale[32 + c] <= w_s_data[16*c +: 16];
                end
            end
        end
    end

    // W4 (sign-extended) or W8 gearbox
    logic [SYS_W_BITS*N-1:0] sys_w_in_next;
    if (SUPPORT_W8) begin : g_w_unpack_w8
        wire [W4_SLICE_W-1:0] w4_slice = w_buf_q[int'(w_sub_idx) * W4_SLICE_W +: W4_SLICE_W];
        logic [W8_SLICE_W-1:0] w8_slice;
        if (W8_PER_BEAT == 1) begin : g_w8_1
            assign w8_slice = w_buf_q;
        end else begin : g_w8_n
            assign w8_slice = w_buf_q[int'(w_sub_idx[W8_SUB_W-1:0]) * W8_SLICE_W +: W8_SLICE_W];
        end
        always_comb begin
            for (int c = 0; c < N; c++) begin
                sys_w_in_next[8*c +: 8] = mode_w8
                                        ? w8_slice[8*c +: 8]
                                        : {{4{w4_slice[4*c + 3]}}, w4_slice[4*c +: 4]};
            end
        end
    end else begin : g_w_unpack_w4
        assign sys_w_in_next = w_buf_q[int'(w_sub_idx) * W4_SLICE_W +: W4_SLICE_W];
    end

    logic                    sys_rst_q, sys_load_w_q;
    logic [SYS_W_BITS*N-1:0] sys_w_in_q;
    always_ff @(posedge clk) begin
        sys_rst_q <= !rst_n || cmd_start;
        if (!rst_n || cmd_start) begin
            sys_load_w_q <= 1'b0;
            sys_w_in_q   <= '0;
        end else begin
            sys_load_w_q <= w_load_fire;
            sys_w_in_q   <= sys_w_in_next;
        end
    end

    // Lab 20 double-buffered systolic array
    logic                sys_in_ready, sys_out_valid;
    logic [PSUM_W*N-1:0] sys_out_y;

    systolic_gemm #(
        .N            (N),
        .W_BITS       (SYS_W_BITS),
        .ACC_W        (PSUM_W),
        .USE_DSP      (USE_DSP),
        .PIPE_CTRL    (1'b1),
        .DOUBLE_BUF_W (1'b1)
    ) u_systolic (
        .clk       (clk),
        .rst       (sys_rst_q),
        .load_w    (sys_load_w_q),
        .w_in      (sys_w_in_q),
        .in_valid  (running && act_rd_v3),
        .in_ready  (sys_in_ready),
        .in_a      (act_rdata_q),
        .out_valid (sys_out_valid),
        .out_ready (1'b1),
        .out_y     (sys_out_y),
        .in_swap   (running && swap_v3)
    );
    wire _unused_sys = &{1'b0, sys_in_ready};

    // Slot-offset SRAM read addresses
    wire [15:0] act_raddr_full = {{(16-SRAM_AW){1'b0}}, act_base_q} + st_kt_base + act_rd_idx;
    assign act_raddr = act_raddr_full[SRAM_AW-1:0];
    wire _unused_act_hi = &{1'b0, act_raddr_full[15:SRAM_AW]};

    wire st_can_swap  = (wl_state == WL_READY) && !tq_full;
    wire st_last_tok  = (act_rd_idx == T_q - 16'd1);
    wire st_last_tile = (st_kt == k_tiles_q - 16'd1) && (st_mt == m_tiles_q - 16'd1);
    wire st_more_k    = (st_kt + 16'd1 < k_tiles_q);
    wire [15:0] next_kt      = st_more_k ? (st_kt + 16'd1)      : 16'd0;
    wire [15:0] next_kt_base = st_more_k ? (st_kt_base + T_q)   : 16'd0;
    wire [15:0] next_mt      = st_more_k ? st_mt                : (st_mt + 16'd1);
    wire [15:0] next_mt_base = st_more_k ? st_mt_base           : (st_mt_base + T_q);

    wire swap_wait_fire = running && (st_state == ST_WAIT_SWAP) && st_can_swap;
    wire swap_fast_fire = running && (st_state == ST_RUN) &&
                          st_last_tok && !st_last_tile && st_can_swap;
    wire swap_req       = swap_wait_fire || swap_fast_fire;

    // 4-stage RMW output accumulator into out_sram[out_base_q + ...]
    logic               rmw_s1_valid, rmw_s2_valid, rmw_s3_valid;
    logic [SRAM_AW-1:0] rmw_s1_addr,  rmw_s2_addr,  rmw_s3_addr;
    logic               rmw_s1_acc,   rmw_s2_acc;
    logic [OUT_W-1:0]   out_wdata_s3;

    logic signed [PSUM_W-1:0] p_s1    [N];
    logic        [15:0]       m_s1    [N];
    (* use_dsp = "yes" *) logic signed [40:0] prod_s2 [N];

    wire rmw_fire_s0 = running && sys_out_valid;
    wire tq_pop      = rmw_fire_s0 && (out_recv_cnt == T_q - 16'd1);
    wire [15:0] comp_out_raddr_full = {{(16-SRAM_AW){1'b0}}, out_base_q} + tq_mt_base[tq_head] + out_recv_cnt;
    assign out_raddr = comp_out_raddr_full[SRAM_AW-1:0];
    wire _unused_out_hi = &{1'b0, comp_out_raddr_full[15:SRAM_AW]};

    always_ff @(posedge clk) begin
        if (!rst_n || cmd_start) begin
            rmw_s1_valid <= 1'b0;
            rmw_s2_valid <= 1'b0;
            rmw_s3_valid <= 1'b0;
            rmw_s1_addr  <= '0;
            rmw_s2_addr  <= '0;
            rmw_s3_addr  <= '0;
            rmw_s1_acc   <= 1'b0;
            rmw_s2_acc   <= 1'b0;
            out_wdata_s3 <= '0;
            for (int c = 0; c < N; c++) begin
                p_s1[c]    <= '0;
                m_s1[c]    <= 16'd0;
                prod_s2[c] <= '0;
            end
        end else begin
            rmw_s1_valid <= rmw_fire_s0;
            rmw_s1_addr  <= comp_out_raddr_full[SRAM_AW-1:0];
            rmw_s1_acc   <= tq_acc[tq_head];
            for (int c = 0; c < N; c++) begin
                p_s1[c] <= $signed(sys_out_y[PSUM_W*c +: PSUM_W]);
                m_s1[c] <= tq_scale[tq_head][c];
            end

            rmw_s2_valid <= rmw_s1_valid;
            rmw_s2_addr  <= rmw_s1_addr;
            rmw_s2_acc   <= rmw_s1_acc;
            for (int c = 0; c < N; c++) begin
                prod_s2[c] <= $signed(p_s1[c]) * $signed({1'b0, m_s1[c]});
            end

            rmw_s3_valid <= rmw_s2_valid;
            rmw_s3_addr  <= rmw_s2_addr;
            for (int c = 0; c < N; c++) begin
                logic signed [ACC_W-1:0] term_ext, old_val, new_val;
                term_ext = {{(ACC_W-41){prod_s2[c][40]}}, prod_s2[c]};
                old_val  = $signed(out_rdata_oreg[ACC_W*c +: ACC_W]);
                new_val  = rmw_s2_acc ? (old_val + term_ext) : term_ext;
                out_wdata_s3[ACC_W*c +: ACC_W] <= new_val;
            end
        end
    end

    assign out_we    = running && rmw_s3_valid;
    assign out_waddr = rmw_s3_addr;
    assign out_wdata = out_wdata_s3;

    wire wr_tile_done = running && rmw_s3_valid && (out_wr_cnt == T_q - 16'd1);
    wire compute_done = wr_tile_done && (out_tiles_done == total_tiles_q - 32'd1);

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            running        <= 1'b0;
            done_q         <= 1'b0;
            mode_w8_q      <= 1'b0;
            T_q            <= 16'd0;
            k_tiles_q      <= 16'd0;
            m_tiles_q      <= 16'd0;
            g_tiles_q      <= 16'd0;
            total_tiles_q  <= 32'd0;
            act_base_q     <= '0;
            out_base_q     <= '0;
            perf_cycles    <= 32'd0;
            wl_state       <= WL_SCALE;
            st_state       <= ST_WAIT_SWAP;
            wl_mt          <= 16'd0;
            wl_kt          <= 16'd0;
            wl_gt          <= 16'd0;
            wl_scale_idx   <= 16'd0;
            wl_load_cnt    <= 16'd0;
            swap_cooldown  <= 8'd0;
            st_mt          <= 16'd0;
            st_kt          <= 16'd0;
            st_mt_base     <= 16'd0;
            st_kt_base     <= 16'd0;
            act_rd_idx     <= 16'd0;
            act_rd_v1      <= 1'b0;
            act_rd_v2      <= 1'b0;
            act_rd_v3      <= 1'b0;
            swap_v1        <= 1'b0;
            swap_v2        <= 1'b0;
            swap_v3        <= 1'b0;
            out_recv_cnt   <= 16'd0;
            out_wr_cnt     <= 16'd0;
            out_tiles_done <= 32'd0;
            tq_head        <= 2'd0;
            tq_tail        <= 2'd0;
            tq_count       <= 3'd0;
            w_buf_valid    <= 1'b0;
            w_buf_q        <= 512'd0;
            w_sub_idx      <= '0;
            for (int q = 0; q < 4; q++) begin
                tq_mt_base[q] <= 16'd0;
                tq_acc[q]     <= 1'b0;
                for (int c = 0; c < N; c++) tq_scale[q][c] <= 16'd0;
            end
        end else begin
            done_q <= 1'b0;
            if (cmd_start) begin
                mode_w8_q      <= cfg_mode_w8;
                T_q            <= cfg_T;
                k_tiles_q      <= cfg_k_tiles;
                m_tiles_q      <= cfg_m_tiles;
                g_tiles_q      <= cfg_g_tiles;
                total_tiles_q  <= {16'd0, cfg_k_tiles} * {16'd0, cfg_m_tiles};
                act_base_q     <= cfg_act_base;
                out_base_q     <= cfg_out_base;
                perf_cycles    <= 32'd0;
                wl_state       <= (SUPPORT_W8 && cfg_mode_w8) ? WL_LOAD : WL_SCALE;
                st_state       <= ST_WAIT_SWAP;
                wl_mt          <= 16'd0;
                wl_kt          <= 16'd0;
                wl_gt          <= 16'd0;
                wl_scale_idx   <= 16'd0;
                wl_load_cnt    <= 16'd0;
                swap_cooldown  <= 8'd0;
                st_mt          <= 16'd0;
                st_kt          <= 16'd0;
                st_mt_base     <= 16'd0;
                st_kt_base     <= 16'd0;
                act_rd_idx     <= 16'd0;
                act_rd_v1      <= 1'b0;
                act_rd_v2      <= 1'b0;
                act_rd_v3      <= 1'b0;
                swap_v1        <= 1'b0;
                swap_v2        <= 1'b0;
                swap_v3        <= 1'b0;
                out_recv_cnt   <= 16'd0;
                out_wr_cnt     <= 16'd0;
                out_tiles_done <= 32'd0;
                tq_head        <= 2'd0;
                tq_tail        <= 2'd0;
                tq_count       <= 3'd0;
                w_buf_valid    <= 1'b0;
                w_sub_idx      <= '0;
                if ((cfg_T == 16'd0) || (cfg_k_tiles == 16'd0) || (cfg_m_tiles == 16'd0)) begin
                    running <= 1'b0;
                    done_q  <= 1'b1;
                end else begin
                    running <= 1'b1;
                end
            end else if (running) begin
                perf_cycles <= perf_cycles + 32'd1;

                if (swap_req)                   swap_cooldown <= 8'(N + 1);
                else if (swap_cooldown != 8'd0) swap_cooldown <= swap_cooldown - 8'd1;

                case (wl_state)
                    WL_SCALE: begin
                        if (w_pop_scale) begin
                            if (wl_scale_idx == 16'(SCALE_BEATS - 1)) begin
                                wl_scale_idx <= 16'd0;
                                wl_load_cnt  <= 16'd0;
                                wl_state     <= WL_LOAD;
                            end else begin
                                wl_scale_idx <= wl_scale_idx + 16'd1;
                            end
                        end
                    end
                    WL_LOAD: begin
                        if (w_pop_fill) begin
                            w_buf_valid <= 1'b1;
                            w_buf_q     <= w_s_data;
                            w_sub_idx   <= '0;
                        end else if (w_load_fire) begin
                            if (w_sub_last) begin
                                if (w_pop_refill) begin
                                    w_buf_valid <= 1'b1;
                                    w_buf_q     <= w_s_data;
                                    w_sub_idx   <= '0;
                                end else begin
                                    w_buf_valid <= 1'b0;
                                    w_sub_idx   <= '0;
                                end
                            end else begin
                                w_sub_idx <= w_sub_idx + 1'b1;
                            end
                            if (w_tile_last) begin
                                wl_load_cnt <= 16'd0;
                                wl_state    <= WL_READY;
                            end else begin
                                wl_load_cnt <= wl_load_cnt + 16'd1;
                            end
                        end
                    end
                    WL_READY: begin
                        if (swap_req) begin
                            if (wl_kt + 16'd1 < k_tiles_q) begin
                                wl_kt <= wl_kt + 16'd1;
                                if (!mode_w8 && (wl_gt + 16'd1 == g_tiles_q)) begin
                                    wl_gt    <= 16'd0;
                                    wl_state <= WL_SCALE;
                                end else begin
                                    wl_gt    <= wl_gt + 16'd1;
                                    wl_state <= WL_LOAD;
                                end
                            end else if (wl_mt + 16'd1 < m_tiles_q) begin
                                wl_kt    <= 16'd0;
                                wl_gt    <= 16'd0;
                                wl_mt    <= wl_mt + 16'd1;
                                wl_state <= mode_w8 ? WL_LOAD : WL_SCALE;
                            end else begin
                                wl_state <= WL_DONE;
                            end
                        end
                    end
                    default: ;
                endcase

                act_rd_v2 <= act_rd_v1;
                act_rd_v3 <= act_rd_v2;
                swap_v1   <= swap_req;
                swap_v2   <= swap_v1;
                swap_v3   <= swap_v2;

                case (st_state)
                    ST_WAIT_SWAP: begin
                        act_rd_v1 <= 1'b0;
                        if (swap_wait_fire) begin
                            act_rd_idx <= 16'd0;
                            st_state   <= ST_RUN;
                        end
                    end
                    ST_RUN: begin
                        act_rd_v1 <= 1'b1;
                        if (st_last_tok) begin
                            act_rd_idx <= 16'd0;
                            if (st_last_tile) begin
                                st_state <= ST_DRAIN;
                            end else begin
                                st_kt      <= next_kt;
                                st_kt_base <= next_kt_base;
                                st_mt      <= next_mt;
                                st_mt_base <= next_mt_base;
                                if (!swap_fast_fire) st_state <= ST_WAIT_SWAP;
                            end
                        end else begin
                            act_rd_idx <= act_rd_idx + 16'd1;
                        end
                    end
                    default: act_rd_v1 <= 1'b0;
                endcase

                if (swap_req) begin
                    tq_mt_base[tq_tail] <= swap_fast_fire ? next_mt_base : st_mt_base;
                    tq_acc[tq_tail]     <= swap_fast_fire ? (next_kt != 16'd0) : (st_kt != 16'd0);
                    for (int c = 0; c < N; c++)
                        tq_scale[tq_tail][c] <= mode_w8 ? 16'd1 : shadow_scale[c];
                    tq_tail <= tq_tail + 2'd1;
                end

                if (rmw_fire_s0) begin
                    if (tq_pop) begin
                        out_recv_cnt <= 16'd0;
                        tq_head      <= tq_head + 2'd1;
                    end else begin
                        out_recv_cnt <= out_recv_cnt + 16'd1;
                    end
                end

                tq_count <= tq_count + (swap_req ? 3'd1 : 3'd0) - (tq_pop ? 3'd1 : 3'd0);

                if (rmw_s3_valid) begin
                    if (out_wr_cnt == T_q - 16'd1) begin
                        out_wr_cnt     <= 16'd0;
                        out_tiles_done <= out_tiles_done + 32'd1;
                    end else begin
                        out_wr_cnt <= out_wr_cnt + 16'd1;
                    end
                end

                if (compute_done) begin
                    running <= 1'b0;
                    done_q  <= 1'b1;
                end
            end
        end
    end
endmodule
