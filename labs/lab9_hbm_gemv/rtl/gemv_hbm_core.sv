// Lab 9: Multi-PC Row-Sharded 512-bit HBM W4A8 GEMV Kernel Core.
//
// Scales Lab 3/7 to real LLM dimensions (K <= 8,192+, N arbitrary) and multi-channel HBM2/2e:
//   * C independent 512-bit AXI4 weight channels (m_axi_w[0..C-1]), each driving a dedicated
//     axi_rd_dma_512 -> gemv_row_bank (R=8 rows x P=16 lanes = 128 MACs/cycle per PC).
//     At C=4 (default U50 config): 512 lanes, 4 x 14.4 GB/s = 57.6 GB/s HBM2 peak.
//     At C=32 (full U55C/F2):    4,096 lanes, 32 x 14.4 GB/s = 460.8 GB/s HBM2 peak.
//   * Shared 512-bit AXI4 I/O channel (m_axi_io):
//       1) Reads packed activation vector (4 x 128b words per 512b beat) and broadcasts act_we
//          into all C banks' local BRAMs simultaneously.
//       2) Round-robin drains each channel's 512-bit output FIFO (8 x int64 rows/beat) in 4 KB-
//          safe INCR bursts to contiguous HBM output slots y_addr + c * rows_per_ch * 8.
//   * AXI4-Lite control slave (s_axi_control, XRT ap_ctrl_hs compatible):
//       0x00 CTRL (ap_start/ap_done/ap_idle/ap_ready)
//       0x04 GIE, 0x08 IER, 0x0C ISR
//       0x10 act_addr (64b)       0x1C y_addr (64b)
//       0x28 + 12*c : w_addr[c] (64b, c = 0..C-1)
//       0x58 rows_per_ch (32b, multiple of R)
//       0x60 kb (32b, K/P)        0x68 gb (32b, G/P)
//       0x70 w_beats_per_ch (32b) 0x78 PERF (RO, cycles from ap_start to ap_done)
//       0x80 INFO (RO, {C[7:0], R[7:0], P[7:0], (MAX_K_BEATS>>4)[7:0]})
module gemv_hbm_core #(
    parameter int C           = 4,    // parallel HBM weight channels (1..4 in default register map)
    parameter int R           = 8,    // parallel rows per channel
    parameter int P           = 16,   // int4 lanes per row (R*P*4 == 512)
    parameter int MAX_K_BEATS = 512   // BRAM activation depth (512 -> K <= 8,192)
) (
    input  logic         ap_clk,
    input  logic         ap_rst_n,

    // AXI4-Lite control slave
    input  logic         s_axi_control_awvalid,
    output logic         s_axi_control_awready,
    input  logic [7:0]   s_axi_control_awaddr,
    input  logic         s_axi_control_wvalid,
    output logic         s_axi_control_wready,
    input  logic [31:0]  s_axi_control_wdata,
    input  logic [3:0]   s_axi_control_wstrb,
    input  logic         s_axi_control_arvalid,
    output logic         s_axi_control_arready,
    input  logic [7:0]   s_axi_control_araddr,
    output logic         s_axi_control_rvalid,
    input  logic         s_axi_control_rready,
    output logic [31:0]  s_axi_control_rdata,
    output logic [1:0]   s_axi_control_rresp,
    output logic         s_axi_control_bvalid,
    input  logic         s_axi_control_bready,
    output logic [1:0]   s_axi_control_bresp,
    output logic         interrupt,

    // Shared 512-bit AXI4 I/O master (act read + y write)
    output logic         m_axi_io_awvalid,
    input  logic         m_axi_io_awready,
    output logic [63:0]  m_axi_io_awaddr,
    output logic [7:0]   m_axi_io_awlen,
    output logic [2:0]   m_axi_io_awsize,
    output logic [1:0]   m_axi_io_awburst,
    output logic         m_axi_io_wvalid,
    input  logic         m_axi_io_wready,
    output logic [511:0] m_axi_io_wdata,
    output logic [63:0]  m_axi_io_wstrb,
    output logic         m_axi_io_wlast,
    input  logic         m_axi_io_bvalid,
    output logic         m_axi_io_bready,
    output logic         m_axi_io_arvalid,
    input  logic         m_axi_io_arready,
    output logic [63:0]  m_axi_io_araddr,
    output logic [7:0]   m_axi_io_arlen,
    output logic [2:0]   m_axi_io_arsize,
    output logic [1:0]   m_axi_io_arburst,
    input  logic         m_axi_io_rvalid,
    output logic         m_axi_io_rready,
    input  logic [511:0] m_axi_io_rdata,

    // C parallel 512-bit AXI4 read-only weight masters (1 per HBM pseudo-channel)
    output logic [C-1:0]        m_axi_w_arvalid,
    input  logic [C-1:0]        m_axi_w_arready,
    output logic [C-1:0][63:0]  m_axi_w_araddr,
    output logic [C-1:0][7:0]   m_axi_w_arlen,
    output logic [C-1:0][2:0]   m_axi_w_arsize,
    output logic [C-1:0][1:0]   m_axi_w_arburst,
    input  logic [C-1:0]        m_axi_w_rvalid,
    output logic [C-1:0]        m_axi_w_rready,
    input  logic [C-1:0][511:0] m_axi_w_rdata
);
    localparam int ACT_AW       = $clog2(MAX_K_BEATS);
    localparam int Y_FIFO_DEPTH = 64;     // 64 x 512b = 512 rows buffered per channel
    localparam int Y_FIFO_AW    = $clog2(Y_FIFO_DEPTH);
    localparam int Y_MAX_BURST  = 16;     // 16 x 64 B = 1,024 B per round-robin write burst
    localparam int CH_W         = (C > 1) ? $clog2(C) : 1;

    wire _unused_ok = &{1'b0, s_axi_control_wstrb};

    // =========================================================================
    // 1. AXI4-Lite control registers (ap_ctrl_hs)
    // =========================================================================
    logic        ap_start_q, ap_done_q, ap_idle_q, ap_ready_q;
    logic        gie_q;
    logic [1:0]  ier_q, isr_q;
    logic [63:0] act_addr_q, y_addr_q;
    logic [63:0] w_addr_q [4];            // up to 4 channels in fixed register map
    logic [31:0] rows_per_ch_q, w_beats_per_ch_q;
    logic [15:0] kb_q, gb_q;
    logic [31:0] perf_cycles_q;

    typedef enum logic [1:0] {
        S_IDLE     = 2'd0,
        S_LOAD_ACT = 2'd1,
        S_RUN      = 2'd2
    } state_t;
    state_t state;

    logic        aw_hold, w_hold, b_valid_q;
    logic [7:0]  aw_addr_q;
    logic [31:0] w_data_q;
    logic        r_valid_q;
    logic [31:0] r_data_q;

    assign s_axi_control_awready = !aw_hold && !b_valid_q;
    assign s_axi_control_wready  = !w_hold  && !b_valid_q;
    assign s_axi_control_bvalid  = b_valid_q;
    assign s_axi_control_bresp   = 2'b00;
    assign s_axi_control_arready = !r_valid_q;
    assign s_axi_control_rvalid  = r_valid_q;
    assign s_axi_control_rdata   = r_data_q;
    assign s_axi_control_rresp   = 2'b00;
    assign interrupt             = gie_q && (|isr_q);

    wire cs_wr_fire = (aw_hold || (s_axi_control_awvalid && s_axi_control_awready)) &&
                      (w_hold  || (s_axi_control_wvalid  && s_axi_control_wready));
    wire [7:0]  cs_wr_addr = aw_hold ? aw_addr_q : s_axi_control_awaddr;
    wire [31:0] cs_wr_data = w_hold  ? w_data_q  : s_axi_control_wdata;
    wire        cs_rd_fire = s_axi_control_arvalid && s_axi_control_arready;

    wire run_start = (state == S_IDLE) && ap_start_q;
    logic all_done;

    always_ff @(posedge ap_clk) begin
        if (!ap_rst_n) begin
            aw_hold          <= 1'b0;
            w_hold           <= 1'b0;
            b_valid_q        <= 1'b0;
            r_valid_q        <= 1'b0;
            r_data_q         <= 32'd0;
            ap_start_q       <= 1'b0;
            ap_done_q        <= 1'b0;
            ap_idle_q        <= 1'b1;
            ap_ready_q       <= 1'b0;
            gie_q            <= 1'b0;
            ier_q            <= 2'b00;
            isr_q            <= 2'b00;
            act_addr_q       <= 64'd0;
            y_addr_q         <= 64'd0;
            for (int c = 0; c < 4; c++) w_addr_q[c] <= 64'd0;
            rows_per_ch_q    <= 32'd0;
            w_beats_per_ch_q <= 32'd0;
            kb_q             <= 16'd0;
            gb_q             <= 16'd0;
            perf_cycles_q    <= 32'd0;
        end else begin
            // Write channel capture
            if (s_axi_control_awvalid && s_axi_control_awready && !cs_wr_fire) begin
                aw_hold   <= 1'b1;
                aw_addr_q <= s_axi_control_awaddr;
            end else if (cs_wr_fire) begin
                aw_hold <= 1'b0;
            end
            if (s_axi_control_wvalid && s_axi_control_wready && !cs_wr_fire) begin
                w_hold   <= 1'b1;
                w_data_q <= s_axi_control_wdata;
            end else if (cs_wr_fire) begin
                w_hold <= 1'b0;
            end
            if (cs_wr_fire) begin
                b_valid_q <= 1'b1;
            end else if (b_valid_q && s_axi_control_bready) begin
                b_valid_q <= 1'b0;
            end

            // Kernel status transitions (Vitis ap_ctrl_hs: ap_start stays high until all_done)
            if (run_start) begin
                ap_idle_q     <= 1'b0;
                perf_cycles_q <= 32'd0;
            end else if (state != S_IDLE) begin
                perf_cycles_q <= perf_cycles_q + 32'd1;
            end
            if (all_done) begin
                ap_start_q <= 1'b0;
                ap_done_q  <= 1'b1;
                ap_ready_q <= 1'b1;
                ap_idle_q  <= 1'b1;
                if (ier_q[0]) isr_q[0] <= 1'b1;
                if (ier_q[1]) isr_q[1] <= 1'b1;
            end

            // Register writes
            if (cs_wr_fire) begin
                case (cs_wr_addr)
                    8'h00: if (cs_wr_data[0] && state == S_IDLE) ap_start_q <= 1'b1;
                    8'h04: gie_q               <= cs_wr_data[0];
                    8'h08: ier_q               <= cs_wr_data[1:0];
                    8'h0C: isr_q               <= isr_q ^ cs_wr_data[1:0];
                    8'h10: act_addr_q[31:0]    <= cs_wr_data;
                    8'h14: act_addr_q[63:32]   <= cs_wr_data;
                    8'h1C: y_addr_q[31:0]      <= cs_wr_data;
                    8'h20: y_addr_q[63:32]     <= cs_wr_data;
                    8'h28: w_addr_q[0][31:0]   <= cs_wr_data;
                    8'h2C: w_addr_q[0][63:32]  <= cs_wr_data;
                    8'h34: w_addr_q[1][31:0]   <= cs_wr_data;
                    8'h38: w_addr_q[1][63:32]  <= cs_wr_data;
                    8'h40: w_addr_q[2][31:0]   <= cs_wr_data;
                    8'h44: w_addr_q[2][63:32]  <= cs_wr_data;
                    8'h4C: w_addr_q[3][31:0]   <= cs_wr_data;
                    8'h50: w_addr_q[3][63:32]  <= cs_wr_data;
                    8'h58: rows_per_ch_q       <= cs_wr_data;
                    8'h60: kb_q                <= cs_wr_data[15:0];
                    8'h68: gb_q                <= cs_wr_data[15:0];
                    8'h70: w_beats_per_ch_q    <= cs_wr_data;
                    default: ;
                endcase
            end

            // Register reads (CTRL[1]/CTRL[3] are clear-on-read)
            if (cs_rd_fire) begin
                r_valid_q <= 1'b1;
                case (s_axi_control_araddr)
                    8'h00: begin
                        r_data_q   <= {28'd0, ap_ready_q, ap_idle_q, ap_done_q, ap_start_q};
                        ap_done_q  <= all_done;
                        ap_ready_q <= all_done;
                    end
                    8'h04: r_data_q <= {31'd0, gie_q};
                    8'h08: r_data_q <= {30'd0, ier_q};
                    8'h0C: r_data_q <= {30'd0, isr_q};
                    8'h10: r_data_q <= act_addr_q[31:0];
                    8'h14: r_data_q <= act_addr_q[63:32];
                    8'h1C: r_data_q <= y_addr_q[31:0];
                    8'h20: r_data_q <= y_addr_q[63:32];
                    8'h28: r_data_q <= w_addr_q[0][31:0];
                    8'h2C: r_data_q <= w_addr_q[0][63:32];
                    8'h34: r_data_q <= w_addr_q[1][31:0];
                    8'h38: r_data_q <= w_addr_q[1][63:32];
                    8'h40: r_data_q <= w_addr_q[2][31:0];
                    8'h44: r_data_q <= w_addr_q[2][63:32];
                    8'h4C: r_data_q <= w_addr_q[3][31:0];
                    8'h50: r_data_q <= w_addr_q[3][63:32];
                    8'h58: r_data_q <= rows_per_ch_q;
                    8'h60: r_data_q <= {16'd0, kb_q};
                    8'h68: r_data_q <= {16'd0, gb_q};
                    8'h70: r_data_q <= w_beats_per_ch_q;
                    8'h78: r_data_q <= perf_cycles_q;
                    8'h80: r_data_q <= {8'(C), 8'(R), 8'(P), 8'(MAX_K_BEATS >> 4)};
                    default: r_data_q <= 32'd0;
                endcase
            end else if (r_valid_q && s_axi_control_rready) begin
                r_valid_q <= 1'b0;
            end
        end
    end

    // =========================================================================
    // 2. Broadcast Activation Loader (512b AXI4 read on m_axi_io -> 4x 128b writes)
    // =========================================================================
    wire [31:0] act_512_beats = ({16'd0, kb_q} + 32'd3) >> 2;

    logic         act_dma_valid, act_dma_ready, act_dma_busy;
    logic [511:0] act_dma_data;

    axi_rd_dma_512 #(
        .FIFO_DEPTH (32),
        .MAX_BURST  (32)
    ) u_act_dma (
        .clk           (ap_clk),
        .rst_n         (ap_rst_n),
        .start         (run_start),
        .base_addr     (act_addr_q),
        .num_beats     (act_512_beats),
        .busy          (act_dma_busy),
        .out_valid     (act_dma_valid),
        .out_ready     (act_dma_ready),
        .out_data      (act_dma_data),
        .m_axi_arvalid (m_axi_io_arvalid),
        .m_axi_arready (m_axi_io_arready),
        .m_axi_araddr  (m_axi_io_araddr),
        .m_axi_arlen   (m_axi_io_arlen),
        .m_axi_arsize  (m_axi_io_arsize),
        .m_axi_arburst (m_axi_io_arburst),
        .m_axi_rvalid  (m_axi_io_rvalid),
        .m_axi_rready  (m_axi_io_rready),
        .m_axi_rdata   (m_axi_io_rdata)
    );

    // Unpack each 512-bit beat into up to 4 x 128-bit BRAM writes (broadcast to all C banks)
    logic         act_buf_valid;
    logic [511:0] act_buf_q;
    logic [1:0]   act_sub_idx;
    logic [15:0]  act_wr_cnt;

    assign act_dma_ready = (state == S_LOAD_ACT) && !act_buf_valid;

    wire act_we_bcast = (state == S_LOAD_ACT) && act_buf_valid && (act_wr_cnt < kb_q);
    wire [ACT_AW-1:0] act_addr_bcast = act_wr_cnt[ACT_AW-1:0];
    logic [127:0] act_wdata_bcast;
    always_comb begin
        case (act_sub_idx)
            2'd0: act_wdata_bcast = act_buf_q[127:0];
            2'd1: act_wdata_bcast = act_buf_q[255:128];
            2'd2: act_wdata_bcast = act_buf_q[383:256];
            2'd3: act_wdata_bcast = act_buf_q[511:384];
        endcase
    end

    wire act_load_done = (state == S_LOAD_ACT) && act_we_bcast && (act_wr_cnt == kb_q - 16'd1);

    always_ff @(posedge ap_clk) begin
        if (!ap_rst_n) begin
            act_buf_valid <= 1'b0;
            act_buf_q     <= 512'd0;
            act_sub_idx   <= 2'd0;
            act_wr_cnt    <= 16'd0;
        end else if (run_start) begin
            act_buf_valid <= 1'b0;
            act_sub_idx   <= 2'd0;
            act_wr_cnt    <= 16'd0;
        end else if (state == S_LOAD_ACT) begin
            if (!act_buf_valid && act_dma_valid) begin
                act_buf_valid <= 1'b1;
                act_buf_q     <= act_dma_data;
                act_sub_idx   <= 2'd0;
            end else if (act_buf_valid) begin
                if (act_wr_cnt < kb_q) begin
                    act_wr_cnt <= act_wr_cnt + 16'd1;
                    if (act_sub_idx == 2'd3 || act_wr_cnt == kb_q - 16'd1) begin
                        act_buf_valid <= 1'b0;
                    end else begin
                        act_sub_idx <= act_sub_idx + 2'd1;
                    end
                end else begin
                    act_buf_valid <= 1'b0;
                end
            end
        end
    end

    // =========================================================================
    // 3. C Parallel HBM Channels: axi_rd_dma_512 -> gemv_row_bank -> y_fifo
    // =========================================================================
    logic [C-1:0]               w_dma_busy;
    logic [C-1:0]               yf_valid;
    logic [C-1:0][511:0]        yf_data;
    logic [C-1:0][Y_FIFO_AW:0]  yf_count;
    logic [C-1:0]               yf_pop;

    wire start_compute = act_load_done;

    for (genvar c = 0; c < C; c++) begin : g_ch
        logic         w_s_valid, w_s_ready;
        logic [511:0] w_s_data;

        axi_rd_dma_512 #(
            .FIFO_DEPTH (128),
            .MAX_BURST  (64)
        ) u_w_dma (
            .clk           (ap_clk),
            .rst_n         (ap_rst_n),
            .start         (start_compute),
            .base_addr     (w_addr_q[c]),
            .num_beats     (w_beats_per_ch_q),
            .busy          (w_dma_busy[c]),
            .out_valid     (w_s_valid),
            .out_ready     (w_s_ready),
            .out_data      (w_s_data),
            .m_axi_arvalid (m_axi_w_arvalid[c]),
            .m_axi_arready (m_axi_w_arready[c]),
            .m_axi_araddr  (m_axi_w_araddr[c]),
            .m_axi_arlen   (m_axi_w_arlen[c]),
            .m_axi_arsize  (m_axi_w_arsize[c]),
            .m_axi_arburst (m_axi_w_arburst[c]),
            .m_axi_rvalid  (m_axi_w_rvalid[c]),
            .m_axi_rready  (m_axi_w_rready[c]),
            .m_axi_rdata   (m_axi_w_rdata[c])
        );

        logic         bank_y_valid, bank_y_ready;
        logic [511:0] bank_y_data;

        gemv_row_bank #(
            .R           (R),
            .P           (P),
            .MAX_K_BEATS (MAX_K_BEATS),
            .ACC_W       (48)
        ) u_bank (
            .clk         (ap_clk),
            .rst         (!ap_rst_n),
            .clear       (run_start),
            .cfg_k_beats (kb_q),
            .cfg_g_beats (gb_q),
            .act_we      (act_we_bcast),
            .act_addr    (act_addr_bcast),
            .act_wdata   (act_wdata_bcast),
            .w_valid     (w_s_valid && (state == S_RUN)),
            .w_ready     (w_s_ready),
            .w_data      (w_s_data),
            .y_valid     (bank_y_valid),
            .y_ready     (bank_y_ready),
            .y_data      (bank_y_data)
        );

        // Per-channel 512-bit output FIFO (buffers up to 512 rows so channels never stall)
        logic [511:0]         y_mem [Y_FIFO_DEPTH];
        logic [Y_FIFO_AW-1:0] y_wr_ptr, y_rd_ptr;
        logic [Y_FIFO_AW:0]   y_cnt;

        assign bank_y_ready = (y_cnt < Y_FIFO_DEPTH[Y_FIFO_AW:0]);
        wire y_push = bank_y_valid && bank_y_ready;

        assign yf_valid[c] = (y_cnt != '0);
        assign yf_data[c]  = y_mem[y_rd_ptr];
        assign yf_count[c] = y_cnt;

        always_ff @(posedge ap_clk) begin
            if (!ap_rst_n || run_start) begin
                y_wr_ptr <= '0;
                y_rd_ptr <= '0;
                y_cnt    <= '0;
            end else begin
                if (y_push) begin
                    y_mem[y_wr_ptr] <= bank_y_data;
                    y_wr_ptr        <= y_wr_ptr + 1'b1;
                end
                if (yf_pop[c]) begin
                    y_rd_ptr <= y_rd_ptr + 1'b1;
                end
                y_cnt <= y_cnt
                       + (y_push    ? {{Y_FIFO_AW{1'b0}}, 1'b1} : '0)
                       - (yf_pop[c] ? {{Y_FIFO_AW{1'b0}}, 1'b1} : '0);
            end
        end
    end

    wire _unused_dma = &{1'b0, act_dma_busy, w_dma_busy};

    // =========================================================================
    // 4. Round-Robin 512-bit Output Writer (m_axi_io AW/W/B)
    // =========================================================================
    // Drains up to Y_MAX_BURST 512-bit beats per burst from each channel in round-robin order
    // so no channel's output FIFO ever fills and backpressures HBM weight streaming.
    typedef enum logic [1:0] {
        YW_IDLE = 2'd0,
        YW_AW   = 2'd1,
        YW_W    = 2'd2,
        YW_B    = 2'd3
    } yw_state_t;
    yw_state_t yw_state;

    logic [63:0]     y_ch_addr [C];
    logic [31:0]     y_ch_left [C];     // 512-bit beats remaining to write for channel c
    logic [CH_W-1:0] yw_ch, yw_rr;
    logic [7:0]      yw_bl_q;           // beats in active burst (1..16)
    logic [7:0]      yw_rem_q;          // beats left in active burst

    // Select next channel that has beats ready (either >= Y_MAX_BURST or all remaining beats)
    logic            pick_valid;
    logic [CH_W-1:0] pick_ch;
    logic [7:0]      pick_bl;

    always_comb begin
        pick_valid = 1'b0;
        pick_ch    = '0;
        pick_bl    = 8'd0;
        for (int k = 0; k < C; k++) begin
            int idx;
            logic [6:0] lim_4kb;
            logic [7:0] avail_cap, left_cap, max_bl;
            idx = (int'(yw_rr) + k) % C;
            if (!pick_valid && (y_ch_left[idx] != 32'd0) && yf_valid[idx]) begin
                // Flush when a full burst is buffered OR all remaining beats for this channel are buffered
                if ((32'(yf_count[idx]) >= 32'(Y_MAX_BURST)) ||
                    (32'(yf_count[idx]) >= y_ch_left[idx])) begin
                    lim_4kb   = 7'd64 - {1'b0, y_ch_addr[idx][11:6]};
                    left_cap  = (y_ch_left[idx] < 32'(Y_MAX_BURST)) ? y_ch_left[idx][7:0] : 8'(Y_MAX_BURST);
                    avail_cap = (32'(yf_count[idx]) < 32'(Y_MAX_BURST)) ? 8'(yf_count[idx]) : 8'(Y_MAX_BURST);
                    max_bl    = (left_cap < avail_cap) ? left_cap : avail_cap;
                    pick_bl   = (max_bl < {1'b0, lim_4kb}) ? max_bl : {1'b0, lim_4kb};
                    pick_ch   = idx[CH_W-1:0];
                    pick_valid = 1'b1;
                end
            end
        end
    end

    logic all_y_written;
    always_comb begin
        all_y_written = 1'b1;
        for (int c = 0; c < C; c++) begin
            if (y_ch_left[c] != 32'd0) all_y_written = 1'b0;
        end
    end

    assign m_axi_io_awvalid = (yw_state == YW_AW);
    assign m_axi_io_awaddr  = {y_ch_addr[yw_ch][63:6], 6'd0};
    assign m_axi_io_awlen   = yw_bl_q - 8'd1;
    assign m_axi_io_awsize  = 3'd6;
    assign m_axi_io_awburst = 2'b01;

    assign m_axi_io_wvalid  = (yw_state == YW_W) && yf_valid[yw_ch];
    assign m_axi_io_wdata   = yf_data[yw_ch];
    assign m_axi_io_wstrb   = 64'hFFFF_FFFF_FFFF_FFFF;
    assign m_axi_io_wlast   = (yw_rem_q == 8'd1);
    assign m_axi_io_bready  = (yw_state == YW_B);

    wire yw_w_fire = m_axi_io_wvalid && m_axi_io_wready;

    always_comb begin
        yf_pop = '0;
        if (yw_w_fire) yf_pop[yw_ch] = 1'b1;
    end

    assign all_done = (state == S_RUN) && (yw_state == YW_IDLE) && all_y_written;

    wire [31:0] y_beats_per_ch = rows_per_ch_q >> $clog2(R);

    always_ff @(posedge ap_clk) begin
        if (!ap_rst_n) begin
            state    <= S_IDLE;
            yw_state <= YW_IDLE;
            yw_ch    <= '0;
            yw_rr    <= '0;
            yw_bl_q  <= 8'd0;
            yw_rem_q <= 8'd0;
            for (int c = 0; c < C; c++) begin
                y_ch_addr[c] <= 64'd0;
                y_ch_left[c] <= 32'd0;
            end
        end else begin
            case (state)
                S_IDLE: begin
                    if (ap_start_q) begin
                        state    <= S_LOAD_ACT;
                        yw_state <= YW_IDLE;
                        yw_rr    <= '0;
                        for (int c = 0; c < C; c++) begin
                            y_ch_addr[c] <= y_addr_q + (64'(c) * {26'd0, y_beats_per_ch, 6'd0});
                            y_ch_left[c] <= y_beats_per_ch;
                        end
                    end
                end
                S_LOAD_ACT: begin
                    if (act_load_done) state <= S_RUN;
                end
                S_RUN: begin
                    case (yw_state)
                        YW_IDLE: begin
                            if (all_y_written) begin
                                state <= S_IDLE;
                            end else if (pick_valid) begin
                                yw_ch    <= pick_ch;
                                yw_bl_q  <= pick_bl;
                                yw_rem_q <= pick_bl;
                                yw_rr    <= (int'(pick_ch) + 1 == C) ? '0 : pick_ch + 1'b1;
                                yw_state <= YW_AW;
                            end
                        end
                        YW_AW: begin
                            if (m_axi_io_awready) yw_state <= YW_W;
                        end
                        YW_W: begin
                            if (yw_w_fire) begin
                                yw_rem_q <= yw_rem_q - 8'd1;
                                if (yw_rem_q == 8'd1) yw_state <= YW_B;
                            end
                        end
                        YW_B: begin
                            if (m_axi_io_bvalid) begin
                                y_ch_addr[yw_ch] <= y_ch_addr[yw_ch] + {50'd0, yw_bl_q, 6'd0};
                                y_ch_left[yw_ch] <= y_ch_left[yw_ch] - {24'd0, yw_bl_q};
                                yw_state         <= YW_IDLE;
                            end
                        end
                        default: yw_state <= YW_IDLE;
                    endcase
                end
                default: state <= S_IDLE;
            endcase
        end
    end
endmodule
