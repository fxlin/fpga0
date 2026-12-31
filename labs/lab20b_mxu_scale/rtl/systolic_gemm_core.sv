// Lab 20b: High-Fmax 2x-Packed W4A8/W8A8 Systolic MXU Kernel Core.
//
// Upgrades Lab 20's double-buffered MXU core for single-chip multi-TOPS scaling:
//   * PACK_W2 = 1 (default when USE_DSP=1): each N x N DSP48E2 array computes N x 2N W4A8
//     outputs per cycle (M_LANES = 2*N, e.g., 32 x 64 = 2,048 MACs/cycle = 4,096 ops/cycle
//     per 1,024-PE CU) while keeping minimum tile cadence at T >= 2N + 2 and runtime W8A8
//     at N outputs/cycle (op_flags[3] = 1).
//   * PIPE_MREG = 1 (default when USE_DSP=1): 2-cycle DSP48E2 MREG + PREG PE datapath.
//   * Fmax control pipelining (target 420-450 MHz on Alveo U50):
//       - Pre-computed num_tokens_m1_q / k_tiles_m1_q / m_tiles_m1_q / total_tiles_m1_q
//       - Registered S_STORE_PREP transition separating compute_done from the wide out_sram
//         store latch (eliminates Lab 20's 358 MHz num_tokens_q -> st_entry_lo_q/CE path)
//       - Replicated per-bank latch enables for st_entry_lo_q
//
// AXI4-Lite control register map (s_axi_control, Vitis ap_ctrl_hs):
//   0x00 CTRL (ap_start/ap_done/ap_idle/ap_ready)
//   0x04 GIE, 0x08 IER, 0x0C ISR
//   0x10 act_addr (64b)       0x1C y_addr (64b)       0x28 w_addr (64b)
//   0x34 num_tokens (T, 32b)  0x3C k_tiles (32b)      0x44 m_tiles (32b)
//   0x4C g_tiles (32b)        0x54 w_beats (32b)      0x5C op_flags (32b)
//   0x64 PERF_TOTAL (RO)      0x68 PERF_COMPUTE (RO)
//   0x6C INFO (RO: {N[7:0], W_BITS=4[7:0], 6'd0, PACK_W2, USE_DSP, log2(SRAM_DEPTH)[7:0]})
//   0x70 CAP  (RO: {28'd0, PIPE_MREG, PACK_W2, SUPPORT_W8, 1'b1 /*DOUBLE_BUF_W*/})
module systolic_gemm_core #(
    parameter int N          = 32,       // physical array dimension: 4, 8, 16, 32, or 64
    parameter int SRAM_DEPTH = 4096,     // on-chip act_sram & out_sram depth (power of two)
    parameter bit USE_DSP    = 1'b1,     // 0: LUT+CARRY8 PEs, 1: 1 DSP48E2 per PE
    parameter bit PACK_W2    = USE_DSP,  // 1: 2x W4A8 weight packing (M_LANES = 2*N)
    parameter bit SUPPORT_W8 = USE_DSP,  // 1: runtime W8A8 mode (N lanes/cycle)
    parameter bit PIPE_MREG  = USE_DSP   // 1: 2-cycle DSP48E2 MREG + PREG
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

    // 512-bit AXI4 I/O master (HBM staging: act read + y write)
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

    // 512-bit AXI4 read-only weight+scale master (HBM)
    output logic         m_axi_w_arvalid,
    input  logic         m_axi_w_arready,
    output logic [63:0]  m_axi_w_araddr,
    output logic [7:0]   m_axi_w_arlen,
    output logic [2:0]   m_axi_w_arsize,
    output logic [1:0]   m_axi_w_arburst,
    input  logic         m_axi_w_rvalid,
    output logic         m_axi_w_rready,
    input  logic [511:0] m_axi_w_rdata
);
    localparam int W_BITS       = 4;
    localparam int M_LANES      = PACK_W2 ? (2 * N) : N;
    localparam int SYS_W_BITS   = (PACK_W2 || SUPPORT_W8) ? 8 : 4;
    localparam int PSUM_W       = 24;
    localparam int ACC_W        = 48;
    localparam int ACT_W        = 8 * N;
    localparam int OUT_W        = ACC_W * M_LANES;
    localparam int SRAM_AW      = $clog2(SRAM_DEPTH);
    localparam int ACT_PER_BEAT = 512 / ACT_W;                   // 16, 8, 4, 2, 1 for N=4..64
    localparam int ACT_SUB_W    = (ACT_PER_BEAT > 1) ? $clog2(ACT_PER_BEAT) : 1;
    // Weight slice per k-step: 4 * M_LANES in W4A8 (8N if PACK_W2 else 4N), 8*N in W8A8
    localparam int W4_SLICE_W   = 4 * M_LANES;                   // 32, 64, 128, 256, 512 if PACK_W2
    localparam int W4_PER_BEAT  = 512 / W4_SLICE_W;              // 16, 8, 4, 2, 1 if PACK_W2
    localparam int W8_SLICE_W   = 8 * N;                         // 32, 64, 128, 256, 512
    localparam int W8_PER_BEAT  = 512 / W8_SLICE_W;              // 16, 8, 4, 2, 1
    localparam int W_SUB_W      = (W4_PER_BEAT > 1) ? $clog2(W4_PER_BEAT) : 1;
    localparam int W8_SUB_W     = (W8_PER_BEAT > 1) ? $clog2(W8_PER_BEAT) : 1;
    localparam int SCALE_BEATS  = (M_LANES > 32) ? (M_LANES / 32) : 1;
    localparam int Y_MAX_BURST  = 64;                            // 64 x 64 B = 4,096 B

    wire _unused_ok = &{1'b0, s_axi_control_wstrb};

    // =========================================================================
    // 1. AXI4-Lite control registers (ap_ctrl_hs)
    // =========================================================================
    logic        ap_start_q, ap_done_q, ap_idle_q, ap_ready_q;
    logic        gie_q;
    logic [1:0]  ier_q, isr_q;
    logic [63:0] act_addr_q, y_addr_q, w_addr_q;
    logic [15:0] num_tokens_q, k_tiles_q, m_tiles_q, g_tiles_q;
    logic [31:0] w_beats_q;
    logic [3:0]  op_flags_q;
    logic [31:0] perf_total_q, perf_compute_q;

    typedef enum logic [2:0] {
        S_IDLE       = 3'd0,
        S_INIT       = 3'd1,
        S_LOAD_ACT   = 3'd2,
        S_COMP_PREP  = 3'd3,
        S_COMPUTE    = 3'd4,
        S_STORE_PREP = 3'd5,
        S_STORE_OUT  = 3'd6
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

    wire  run_start = (state == S_IDLE) && ap_start_q;
    wire  mode_w8   = SUPPORT_W8 && op_flags_q[3];
    logic all_done;

    always_ff @(posedge ap_clk) begin
        if (!ap_rst_n) begin
            aw_hold        <= 1'b0;
            w_hold         <= 1'b0;
            b_valid_q      <= 1'b0;
            r_valid_q      <= 1'b0;
            r_data_q       <= 32'd0;
            ap_start_q     <= 1'b0;
            ap_done_q      <= 1'b0;
            ap_idle_q      <= 1'b1;
            ap_ready_q     <= 1'b0;
            gie_q          <= 1'b0;
            ier_q          <= 2'b00;
            isr_q          <= 2'b00;
            act_addr_q     <= 64'd0;
            y_addr_q       <= 64'd0;
            w_addr_q       <= 64'd0;
            num_tokens_q   <= 16'd0;
            k_tiles_q      <= 16'd0;
            m_tiles_q      <= 16'd0;
            g_tiles_q      <= 16'd0;
            w_beats_q      <= 32'd0;
            op_flags_q     <= 4'b0111;
            perf_total_q   <= 32'd0;
            perf_compute_q <= 32'd0;
        end else begin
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

            if (run_start) begin
                ap_idle_q    <= 1'b0;
                perf_total_q <= 32'd0;
                if (op_flags_q[1]) perf_compute_q <= 32'd0;
            end else if (state != S_IDLE) begin
                perf_total_q <= perf_total_q + 32'd1;
                if (state == S_COMPUTE) perf_compute_q <= perf_compute_q + 32'd1;
            end

            if (all_done) begin
                ap_start_q <= 1'b0;
                ap_done_q  <= 1'b1;
                ap_ready_q <= 1'b1;
                ap_idle_q  <= 1'b1;
                if (ier_q[0]) isr_q[0] <= 1'b1;
                if (ier_q[1]) isr_q[1] <= 1'b1;
            end

            if (cs_wr_fire) begin
                case (cs_wr_addr)
                    8'h00: if (cs_wr_data[0] && state == S_IDLE) ap_start_q <= 1'b1;
                    8'h04: gie_q              <= cs_wr_data[0];
                    8'h08: ier_q              <= cs_wr_data[1:0];
                    8'h0C: isr_q              <= isr_q ^ cs_wr_data[1:0];
                    8'h10: act_addr_q[31:0]   <= cs_wr_data;
                    8'h14: act_addr_q[63:32]  <= cs_wr_data;
                    8'h1C: y_addr_q[31:0]     <= cs_wr_data;
                    8'h20: y_addr_q[63:32]    <= cs_wr_data;
                    8'h28: w_addr_q[31:0]     <= cs_wr_data;
                    8'h2C: w_addr_q[63:32]    <= cs_wr_data;
                    8'h34: num_tokens_q       <= cs_wr_data[15:0];
                    8'h3C: k_tiles_q          <= cs_wr_data[15:0];
                    8'h44: m_tiles_q          <= cs_wr_data[15:0];
                    8'h4C: g_tiles_q          <= cs_wr_data[15:0];
                    8'h54: w_beats_q          <= cs_wr_data;
                    8'h5C: op_flags_q         <= cs_wr_data[3:0];
                    default: ;
                endcase
            end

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
                    8'h28: r_data_q <= w_addr_q[31:0];
                    8'h2C: r_data_q <= w_addr_q[63:32];
                    8'h34: r_data_q <= {16'd0, num_tokens_q};
                    8'h3C: r_data_q <= {16'd0, k_tiles_q};
                    8'h44: r_data_q <= {16'd0, m_tiles_q};
                    8'h4C: r_data_q <= {16'd0, g_tiles_q};
                    8'h54: r_data_q <= w_beats_q;
                    8'h5C: r_data_q <= {28'd0, op_flags_q};
                    8'h64: r_data_q <= perf_total_q;
                    8'h68: r_data_q <= perf_compute_q;
                    8'h6C: r_data_q <= {8'(N), 8'(W_BITS), 6'd0, PACK_W2, USE_DSP, 8'(SRAM_AW)};
                    8'h70: r_data_q <= {28'd0, PIPE_MREG, PACK_W2, SUPPORT_W8, 1'b1};
                    default: r_data_q <= 32'd0;
                endcase
            end else if (r_valid_q && s_axi_control_rready) begin
                r_valid_q <= 1'b0;
            end
        end
    end

    // =========================================================================
    // 2. Registered entry, beat, tile counts & pre-computed -1 bounds (for 450 MHz)
    // =========================================================================
    logic [31:0] act_entries_q, act_entries_m1_q, out_entries_q, total_tiles_q, total_tiles_m1_q;
    logic [15:0] num_tokens_m1_q, k_tiles_m1_q, m_tiles_m1_q, g_tiles_m1_q;
    always_ff @(posedge ap_clk) begin
        if (!ap_rst_n) begin
            act_entries_q    <= 32'd0;
            act_entries_m1_q <= 32'd0;
            out_entries_q    <= 32'd0;
            total_tiles_q    <= 32'd0;
            total_tiles_m1_q <= 32'd0;
            num_tokens_m1_q  <= 16'd0;
            k_tiles_m1_q     <= 16'd0;
            m_tiles_m1_q     <= 16'd0;
            g_tiles_m1_q     <= 16'd0;
        end else if (run_start) begin
            act_entries_q    <= {16'd0, num_tokens_q} * {16'd0, k_tiles_q};
            out_entries_q    <= {16'd0, num_tokens_q} * {16'd0, m_tiles_q};
            total_tiles_q    <= {16'd0, m_tiles_q}    * {16'd0, k_tiles_q};
            num_tokens_m1_q  <= num_tokens_q - 16'd1;
            k_tiles_m1_q     <= k_tiles_q    - 16'd1;
            m_tiles_m1_q     <= m_tiles_q    - 16'd1;
            g_tiles_m1_q     <= g_tiles_q    - 16'd1;
        end else if (state == S_INIT) begin
            act_entries_m1_q <= act_entries_q - 32'd1;
            total_tiles_m1_q <= total_tiles_q - 32'd1;
        end
    end

    wire [31:0] act_512_beats = (ACT_PER_BEAT == 1)
                              ? act_entries_q
                              : ((act_entries_q + 32'(ACT_PER_BEAT - 1)) >> $clog2(ACT_PER_BEAT));

    // Output beats per entry: M_LANES/8 in W4A8, N/8 in W8A8 (N=4 W8/unpacked uses 2 entries/beat)
    wire [31:0] out_512_beats_w4 = (M_LANES == 4)
                                 ? ((out_entries_q + 32'd1) >> 1)
                                 : (out_entries_q << $clog2(M_LANES / 8));
    wire [31:0] out_512_beats_w8 = (N == 4)
                                 ? ((out_entries_q + 32'd1) >> 1)
                                 : (out_entries_q << $clog2(N / 8));
    wire [31:0] out_512_beats    = mode_w8 ? out_512_beats_w8 : out_512_beats_w4;

    logic act_dma_start;
    wire  w_dma_start = (state == S_COMP_PREP);
    wire  store_start = (state == S_STORE_PREP);

    // =========================================================================
    // 3. On-chip SRAMs: act_sram (8*N b) and out_sram (48*M_LANES b), SDP BRAM/URAM
    // =========================================================================
    logic               act_we;
    logic [SRAM_AW-1:0] act_waddr, act_raddr;
    logic [ACT_W-1:0]   act_wdata, act_rdata_oreg, act_rdata_q;

    if (SRAM_DEPTH >= 2048) begin : g_act_uram
        (* ram_style = "ultra" *) logic [ACT_W-1:0] act_mem [SRAM_DEPTH];
        logic [ACT_W-1:0] act_rdata_raw;
        always_ff @(posedge ap_clk) begin
            if (act_we) act_mem[act_waddr] <= act_wdata;
            act_rdata_raw  <= act_mem[act_raddr];
            act_rdata_oreg <= act_rdata_raw;
        end
    end else begin : g_act_bram
        (* ram_style = "block" *) logic [ACT_W-1:0] act_mem [SRAM_DEPTH];
        logic [ACT_W-1:0] act_rdata_raw;
        always_ff @(posedge ap_clk) begin
            if (act_we) act_mem[act_waddr] <= act_wdata;
            act_rdata_raw  <= act_mem[act_raddr];
            act_rdata_oreg <= act_rdata_raw;
        end
    end

    always_ff @(posedge ap_clk) begin
        act_rdata_q <= act_rdata_oreg;
    end

    logic               out_we;
    logic [SRAM_AW-1:0] out_waddr, out_raddr;
    logic [OUT_W-1:0]   out_wdata, out_rdata_oreg;

    if (SRAM_DEPTH >= 2048) begin : g_out_uram
        (* ram_style = "ultra" *) logic [OUT_W-1:0] out_mem [SRAM_DEPTH];
        logic [OUT_W-1:0] out_rdata_raw;
        always_ff @(posedge ap_clk) begin
            if (out_we) out_mem[out_waddr] <= out_wdata;
            out_rdata_raw  <= out_mem[out_raddr];
            out_rdata_oreg <= out_rdata_raw;
        end
    end else begin : g_out_bram
        (* ram_style = "block" *) logic [OUT_W-1:0] out_mem [SRAM_DEPTH];
        logic [OUT_W-1:0] out_rdata_raw;
        always_ff @(posedge ap_clk) begin
            if (out_we) out_mem[out_waddr] <= out_wdata;
            out_rdata_raw  <= out_mem[out_raddr];
            out_rdata_oreg <= out_rdata_raw;
        end
    end

    // =========================================================================
    // 4. Activation Loader (m_axi_io AR/R -> act_sram)
    // =========================================================================
    logic         act_dma_valid, act_dma_ready, act_dma_busy;
    logic [511:0] act_dma_data;

    axi_rd_dma_512 #(
        .FIFO_DEPTH (64),
        .MAX_BURST  (64)
    ) u_act_dma (
        .clk           (ap_clk),
        .rst_n         (ap_rst_n),
        .start         (act_dma_start),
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

    logic                 act_buf_valid;
    logic [511:0]         act_buf_q;
    logic [ACT_SUB_W-1:0] act_sub_idx;
    logic [31:0]          act_wr_cnt;

    assign act_dma_ready = (state == S_LOAD_ACT) && !act_buf_valid;
    assign act_we        = (state == S_LOAD_ACT) && act_buf_valid && (act_wr_cnt < act_entries_q);
    assign act_waddr     = act_wr_cnt[SRAM_AW-1:0];

    if (ACT_PER_BEAT == 1) begin : g_act_unpack_1
        assign act_wdata = act_buf_q[ACT_W-1:0];
    end else begin : g_act_unpack_n
        assign act_wdata = act_buf_q[int'(act_sub_idx) * ACT_W +: ACT_W];
    end

    wire act_load_done = (state == S_LOAD_ACT) &&
                         ((act_entries_q == 32'd0) ||
                          (act_we && (act_wr_cnt == act_entries_m1_q)));

    always_ff @(posedge ap_clk) begin
        if (!ap_rst_n || act_dma_start) begin
            act_buf_valid <= 1'b0;
            act_buf_q     <= 512'd0;
            act_sub_idx   <= '0;
            act_wr_cnt    <= 32'd0;
        end else if (state == S_LOAD_ACT) begin
            if (!act_buf_valid && act_dma_valid) begin
                act_buf_valid <= 1'b1;
                act_buf_q     <= act_dma_data;
                act_sub_idx   <= '0;
            end else if (act_buf_valid) begin
                if (act_wr_cnt < act_entries_q) begin
                    act_wr_cnt <= act_wr_cnt + 32'd1;
                    if ((int'(act_sub_idx) == ACT_PER_BEAT - 1) ||
                        (act_wr_cnt == act_entries_m1_q)) begin
                        act_buf_valid <= 1'b0;
                    end else begin
                        act_sub_idx <= act_sub_idx + 1'b1;
                    end
                end else begin
                    act_buf_valid <= 1'b0;
                end
            end
        end
    end

    // =========================================================================
    // 5. HBM Weight + Scale DMA (m_axi_w AR/R)
    // =========================================================================
    logic         w_s_valid, w_s_ready, w_dma_busy;
    logic [511:0] w_s_data;

    axi_rd_dma_512 #(
        .FIFO_DEPTH (128),
        .MAX_BURST  (64)
    ) u_w_dma (
        .clk           (ap_clk),
        .rst_n         (ap_rst_n),
        .start         (w_dma_start),
        .base_addr     (w_addr_q),
        .num_beats     (w_beats_q),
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

    wire _unused_dma = &{1'b0, act_dma_busy, w_dma_busy};

    // =========================================================================
    // 6. Double-Buffered Weight Prefetcher + Wave-Pipelined Streamer + Systolic MXU
    // =========================================================================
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

    logic [15:0] wl_mt, wl_kt, wl_gt;
    logic [15:0] wl_scale_idx, wl_load_cnt;
    logic [7:0]  swap_cooldown;

    logic [15:0] st_mt, st_kt, st_mt_base, st_kt_base;
    logic [15:0] act_rd_idx;
    logic        act_rd_v1, act_rd_v2, act_rd_v3;
    logic        swap_v1,   swap_v2,   swap_v3;

    logic [15:0] out_recv_cnt, out_wr_cnt;
    logic [31:0] out_tiles_done;

    // Active shadow group scale vector (M_LANES x uint16)
    logic [15:0] shadow_scale [M_LANES];

    // 4-entry tile metadata FIFO
    logic [15:0] tq_scale   [4][M_LANES];
    logic [15:0] tq_mt_base [4];
    logic        tq_acc     [4];
    logic [1:0]  tq_head, tq_tail;
    logic [2:0]  tq_count;
    wire         tq_full = (tq_count == 3'd4);

    // Weight gearbox: 512b beat -> W4_SLICE_W (8*N if PACK_W2 else 4*N) or W8_SLICE_W (8*N)
    logic               w_buf_valid;
    logic [511:0]       w_buf_q;
    logic [W_SUB_W-1:0] w_sub_idx;

    wire shadow_free  = (swap_cooldown == 8'd0);
    wire w_load_fire  = (state == S_COMPUTE) && (wl_state == WL_LOAD) && shadow_free && w_buf_valid;
    wire w_sub_last   = mode_w8 ? (int'(w_sub_idx) == W8_PER_BEAT - 1)
                                : (int'(w_sub_idx) == W4_PER_BEAT - 1);
    wire w_tile_last  = (wl_load_cnt == 16'(N - 1));
    wire w_pop_scale  = (state == S_COMPUTE) && (wl_state == WL_SCALE) && w_s_valid;
    wire w_pop_fill   = (state == S_COMPUTE) && (wl_state == WL_LOAD) && shadow_free && !w_buf_valid && w_s_valid;
    wire w_pop_refill = w_load_fire && w_sub_last && !w_tile_last && w_s_valid;
    assign w_s_ready  = w_pop_scale || w_pop_fill || w_pop_refill;

    // Load SCALE_BEATS beats of 32 x uint16 scales into shadow_scale[0..M_LANES-1]
    if (SCALE_BEATS == 1) begin : g_scale_1
        always_ff @(posedge ap_clk) begin
            if (!ap_rst_n) begin
                for (int c = 0; c < M_LANES; c++) shadow_scale[c] <= 16'd0;
            end else if (w_pop_scale) begin
                for (int c = 0; c < M_LANES; c++) shadow_scale[c] <= w_s_data[16*c +: 16];
            end
        end
    end else begin : g_scale_n
        always_ff @(posedge ap_clk) begin
            if (!ap_rst_n) begin
                for (int c = 0; c < M_LANES; c++) shadow_scale[c] <= 16'd0;
            end else if (w_pop_scale) begin
                for (int sb = 0; sb < SCALE_BEATS; sb++) begin
                    if (wl_scale_idx == 16'(sb)) begin
                        for (int c = 0; c < 32; c++) begin
                            if (sb * 32 + c < M_LANES)
                                shadow_scale[sb * 32 + c] <= w_s_data[16*c +: 16];
                        end
                    end
                end
            end
        end
    end

    // Unpack slice from 512b beat buffer:
    //   PACK_W2=1: both W4A8 (2N x 4b) and W8A8 (N x 8b) are identically 8*N bits/slice!
    //   PACK_W2=0, SUPPORT_W8=1: sign-extend W4 (4N) or pass W8 (8N) to 8N bits.
    //   PACK_W2=0, SUPPORT_W8=0: direct 4N bits.
    logic [SYS_W_BITS*N-1:0] sys_w_in_next;
    if (PACK_W2) begin : g_w_unpack_p2
        if (W4_PER_BEAT == 1) begin : g_p2_1
            assign sys_w_in_next = w_buf_q[SYS_W_BITS*N-1:0];
        end else begin : g_p2_n
            assign sys_w_in_next = w_buf_q[int'(w_sub_idx) * W4_SLICE_W +: W4_SLICE_W];
        end
    end else if (SUPPORT_W8) begin : g_w_unpack_w8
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

    // Register weight gearbox output and array reset before fanning across the N x N array
    logic                    sys_rst_q;
    logic                    sys_load_w_q;
    logic [SYS_W_BITS*N-1:0] sys_w_in_q;
    always_ff @(posedge ap_clk) begin
        sys_rst_q <= !ap_rst_n || run_start;
        if (!ap_rst_n || run_start) begin
            sys_load_w_q <= 1'b0;
            sys_w_in_q   <= '0;
        end else begin
            sys_load_w_q <= w_load_fire;
            sys_w_in_q   <= sys_w_in_next;
        end
    end

    logic                      sys_in_ready;
    logic                      sys_out_valid;
    logic [PSUM_W*M_LANES-1:0] sys_out_y;

    systolic_gemm #(
        .N            (N),
        .W_BITS       (SYS_W_BITS),
        .OUT_W        (PSUM_W),
        .USE_DSP      (USE_DSP),
        .PIPE_CTRL    (1'b1),
        .DOUBLE_BUF_W (1'b1),
        .PACK_W2      (PACK_W2),
        .SUPPORT_W8   (SUPPORT_W8),
        .PIPE_MREG    (PIPE_MREG)
    ) u_systolic (
        .clk       (ap_clk),
        .rst       (sys_rst_q),
        .mode_w8   (mode_w8),
        .load_w    (sys_load_w_q),
        .w_in      (sys_w_in_q),
        .in_valid  ((state == S_COMPUTE) && act_rd_v3),
        .in_ready  (sys_in_ready),
        .in_a      (act_rdata_q),
        .out_valid (sys_out_valid),
        .out_ready (1'b1),
        .out_y     (sys_out_y),
        .in_swap   ((state == S_COMPUTE) && swap_v3)
    );
    wire _unused_sys = &{1'b0, sys_in_ready};

    wire [15:0] act_raddr_full = st_kt_base + act_rd_idx;
    assign act_raddr = act_raddr_full[SRAM_AW-1:0];
    wire _unused_act_addr_hi = &{1'b0, act_raddr_full[15:SRAM_AW]};

    // Streamer swap handoff signals (using pre-computed *_m1_q bounds for high Fmax)
    wire st_can_swap  = (wl_state == WL_READY) && !tq_full;
    wire st_last_tok  = (act_rd_idx == num_tokens_m1_q);
    wire st_last_tile = (st_kt == k_tiles_m1_q) && (st_mt == m_tiles_m1_q);
    wire st_more_k    = (st_kt != k_tiles_m1_q);
    wire [15:0] next_kt      = st_more_k ? (st_kt + 16'd1)             : 16'd0;
    wire [15:0] next_kt_base = st_more_k ? (st_kt_base + num_tokens_q) : 16'd0;
    wire [15:0] next_mt      = st_more_k ? st_mt                       : (st_mt + 16'd1);
    wire [15:0] next_mt_base = st_more_k ? st_mt_base                  : (st_mt_base + num_tokens_q);

    wire swap_wait_fire = (state == S_COMPUTE) && (st_state == ST_WAIT_SWAP) && st_can_swap;
    wire swap_fast_fire = (state == S_COMPUTE) && (st_state == ST_RUN) &&
                          st_last_tok && !st_last_tile && st_can_swap;
    wire swap_req       = swap_wait_fire || swap_fast_fire;

    // 5-stage RMW output accumulator (S0 registers out_raddr for 450 MHz URAM288 timing)
    logic               rmw_s0_valid, rmw_s1_valid, rmw_s2_valid, rmw_s3_valid;
    logic [SRAM_AW-1:0] rmw_s0_addr,  rmw_s1_addr,  rmw_s2_addr,  rmw_s3_addr;
    logic               rmw_s0_acc,   rmw_s1_acc,   rmw_s2_acc;
    logic [OUT_W-1:0]   out_wdata_s3;

    logic signed [PSUM_W-1:0] p_s0    [M_LANES];
    logic        [15:0]       m_s0    [M_LANES];
    logic signed [PSUM_W-1:0] p_s1    [M_LANES];
    logic        [15:0]       m_s1    [M_LANES];
    (* use_dsp = "yes" *) logic signed [40:0] prod_s2 [M_LANES];

    wire rmw_fire_s0 = (state == S_COMPUTE) && sys_out_valid;
    wire tq_pop      = rmw_fire_s0 && (out_recv_cnt == num_tokens_m1_q);
    wire [15:0] comp_out_raddr_full = tq_mt_base[tq_head] + out_recv_cnt;
    wire _unused_out_addr_hi = &{1'b0, comp_out_raddr_full[15:SRAM_AW]};

    always_ff @(posedge ap_clk) begin
        if (!ap_rst_n || w_dma_start) begin
            rmw_s0_valid <= 1'b0;
            rmw_s1_valid <= 1'b0;
            rmw_s2_valid <= 1'b0;
            rmw_s3_valid <= 1'b0;
            rmw_s0_addr  <= '0;
            rmw_s1_addr  <= '0;
            rmw_s2_addr  <= '0;
            rmw_s3_addr  <= '0;
            rmw_s0_acc   <= 1'b0;
            rmw_s1_acc   <= 1'b0;
            rmw_s2_acc   <= 1'b0;
            out_wdata_s3 <= '0;
        end else begin
            rmw_s0_valid <= rmw_fire_s0;
            rmw_s0_addr  <= comp_out_raddr_full[SRAM_AW-1:0];
            rmw_s0_acc   <= tq_acc[tq_head];
            rmw_s1_valid <= rmw_s0_valid;
            rmw_s1_addr  <= rmw_s0_addr;
            rmw_s1_acc   <= rmw_s0_acc;
            rmw_s2_valid <= rmw_s1_valid;
            rmw_s2_addr  <= rmw_s1_addr;
            rmw_s2_acc   <= rmw_s1_acc;
            rmw_s3_valid <= rmw_s2_valid;
            rmw_s3_addr  <= rmw_s2_addr;
            for (int c = 0; c < M_LANES; c++) begin
                logic signed [ACC_W-1:0] term_ext, old_val, new_val;
                term_ext = {{(ACC_W-41){prod_s2[c][40]}}, prod_s2[c]};
                old_val  = $signed(out_rdata_oreg[ACC_W*c +: ACC_W]);
                new_val  = rmw_s2_acc ? (old_val + term_ext) : term_ext;
                out_wdata_s3[ACC_W*c +: ACC_W] <= new_val;
            end
        end
    end

    // Datapath pipeline registers (gated by rmw_s0/s1/s2_valid; zero reset fanout onto DSPs)
    always_ff @(posedge ap_clk) begin
        for (int c = 0; c < M_LANES; c++) begin
            p_s0[c]    <= $signed(sys_out_y[PSUM_W*c +: PSUM_W]);
            m_s0[c]    <= tq_scale[tq_head][c];
            p_s1[c]    <= p_s0[c];
            m_s1[c]    <= m_s0[c];
            prod_s2[c] <= $signed(p_s1[c]) * $signed({1'b0, m_s1[c]});
        end
    end

    assign out_we    = (state == S_COMPUTE) && rmw_s3_valid;
    assign out_waddr = rmw_s3_addr;
    assign out_wdata = out_wdata_s3;

    wire wr_tile_done = (state == S_COMPUTE) && rmw_s3_valid && (out_wr_cnt == num_tokens_m1_q);
    wire compute_done = wr_tile_done && (out_tiles_done == total_tiles_m1_q);

    always_ff @(posedge ap_clk) begin
        if (!ap_rst_n) begin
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
                for (int c = 0; c < M_LANES; c++) tq_scale[q][c] <= 16'd0;
            end
        end else if (w_dma_start) begin
            wl_state       <= mode_w8 ? WL_LOAD : WL_SCALE;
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
        end else if (state == S_COMPUTE) begin
            if (swap_req) begin
                swap_cooldown <= 8'(N + 1);
            end else if (swap_cooldown != 8'd0) begin
                swap_cooldown <= swap_cooldown - 8'd1;
            end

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
                        if (wl_kt != k_tiles_m1_q) begin
                            wl_kt <= wl_kt + 16'd1;
                            if (!mode_w8 && (wl_gt == g_tiles_m1_q)) begin
                                wl_gt    <= 16'd0;
                                wl_state <= WL_SCALE;
                            end else begin
                                wl_gt    <= wl_gt + 16'd1;
                                wl_state <= WL_LOAD;
                            end
                        end else if (wl_mt != m_tiles_m1_q) begin
                            wl_kt    <= 16'd0;
                            wl_gt    <= 16'd0;
                            wl_mt    <= wl_mt + 16'd1;
                            wl_state <= mode_w8 ? WL_LOAD : WL_SCALE;
                        end else begin
                            wl_state <= WL_DONE;
                        end
                    end
                end

                WL_DONE: ;
                default: wl_state <= WL_DONE;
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
                            if (!swap_fast_fire) begin
                                st_state <= ST_WAIT_SWAP;
                            end
                        end
                    end else begin
                        act_rd_idx <= act_rd_idx + 16'd1;
                    end
                end

                ST_DRAIN: begin
                    act_rd_v1 <= 1'b0;
                end

                default: st_state <= ST_DRAIN;
            endcase

            if (swap_req) begin
                tq_mt_base[tq_tail] <= swap_fast_fire ? next_mt_base : st_mt_base;
                tq_acc[tq_tail]     <= swap_fast_fire ? (next_kt != 16'd0) : (st_kt != 16'd0);
                for (int c = 0; c < M_LANES; c++) begin
                    tq_scale[tq_tail][c] <= mode_w8 ? 16'd1 : shadow_scale[c];
                end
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

            tq_count <= tq_count
                      + (swap_req ? 3'd1 : 3'd0)
                      - (tq_pop   ? 3'd1 : 3'd0);

            if (rmw_s3_valid) begin
                if (out_wr_cnt == num_tokens_m1_q) begin
                    out_wr_cnt     <= 16'd0;
                    out_tiles_done <= out_tiles_done + 32'd1;
                end else begin
                    out_wr_cnt <= out_wr_cnt + 16'd1;
                end
            end
        end
    end

    // =========================================================================
    // 7. Output Store Engine (out_sram -> sign-ext int64 -> 512b m_axi_io AW/W/B)
    // =========================================================================
    typedef enum logic [2:0] {
        SF_IDLE     = 3'd0,
        SF_REQ      = 3'd1,
        SF_WAIT     = 3'd2,
        SF_LATCH    = 3'd3,
        SF_REQ_HI   = 3'd4,
        SF_WAIT_HI  = 3'd5,
        SF_LATCH_HI = 3'd6,
        SF_EMIT     = 3'd7
    } sf_state_t;
    sf_state_t sf_state;

    typedef enum logic [1:0] {
        YW_IDLE = 2'd0,
        YW_AW   = 2'd1,
        YW_W    = 2'd2,
        YW_B    = 2'd3
    } yw_state_t;
    yw_state_t yw_state;

    localparam int BEATS_PER_OUT_W4 = (M_LANES >= 8) ? (M_LANES / 8) : 1;
    localparam int BEATS_PER_OUT_W8 = (N       >= 8) ? (N       / 8) : 1;
    localparam int OUT_SUB_W        = (BEATS_PER_OUT_W4 > 1) ? $clog2(BEATS_PER_OUT_W4) : 1;
    localparam int N_ST_BANKS       = (M_LANES >= 8) ? (M_LANES / 8) : 1;
    localparam int BANK_BITS        = OUT_W / N_ST_BANKS;

    // Two-entries-per-beat packing applies only when active output lanes == 4
    wire need_hi_pack = mode_w8 ? (N == 4) : (M_LANES == 4);
    wire [OUT_SUB_W:0] beats_per_out_eff = mode_w8
                                         ? (OUT_SUB_W + 1)'(BEATS_PER_OUT_W8)
                                         : (OUT_SUB_W + 1)'(BEATS_PER_OUT_W4);

    logic [31:0]          st_entry_idx;
    logic [OUT_W-1:0]     st_entry_lo_q, st_entry_hi_q;
    logic [OUT_SUB_W-1:0] st_sub_idx;
    wire _unused_st = &{1'b0, st_entry_hi_q, st_sub_idx};

    // Replicated per-bank latch enable for st_entry_lo_q (keeps CE fanout <= 384 FFs/driver)
    (* dont_touch = "true" *) logic [N_ST_BANKS-1:0] sf_latch_en_q;
    always_ff @(posedge ap_clk) begin
        if (!ap_rst_n) begin
            sf_latch_en_q <= '0;
        end else begin
            sf_latch_en_q <= {N_ST_BANKS{(state == S_STORE_OUT) && (sf_state == SF_WAIT)}};
        end
    end

    for (genvar b = 0; b < N_ST_BANKS; b++) begin : g_st_lo_bank
        always_ff @(posedge ap_clk) begin
            if (sf_latch_en_q[b]) begin
                st_entry_lo_q[b * BANK_BITS +: BANK_BITS] <= out_rdata_oreg[b * BANK_BITS +: BANK_BITS];
            end
        end
    end

    logic [63:0] st_addr_q;
    logic [31:0] st_beats_left_q;
    logic [7:0]  yw_bl_q, yw_rem_q;

    assign out_raddr = (state == S_STORE_OUT)
                     ? st_entry_idx[SRAM_AW-1:0]
                     : rmw_s0_addr;

    wire st_buf_valid = (sf_state == SF_EMIT);
    logic [511:0] st_buf_data;

    if (M_LANES == 4) begin : g_st_pack_m4
        always_comb begin
            for (int c = 0; c < 4; c++) begin
                logic signed [ACC_W-1:0] lo_v, hi_v;
                lo_v = $signed(st_entry_lo_q[ACC_W*c +: ACC_W]);
                hi_v = $signed(st_entry_hi_q[ACC_W*c +: ACC_W]);
                st_buf_data[64*c       +: 64] = {{(64-ACC_W){lo_v[ACC_W-1]}}, lo_v};
                st_buf_data[64*(c + 4) +: 64] = {{(64-ACC_W){hi_v[ACC_W-1]}}, hi_v};
            end
        end
    end else if (M_LANES == 8) begin : g_st_m8
        always_comb begin
            if (need_hi_pack) begin
                for (int c = 0; c < 4; c++) begin
                    logic signed [ACC_W-1:0] lo_v, hi_v;
                    lo_v = $signed(st_entry_lo_q[ACC_W*c +: ACC_W]);
                    hi_v = $signed(st_entry_hi_q[ACC_W*c +: ACC_W]);
                    st_buf_data[64*c       +: 64] = {{(64-ACC_W){lo_v[ACC_W-1]}}, lo_v};
                    st_buf_data[64*(c + 4) +: 64] = {{(64-ACC_W){hi_v[ACC_W-1]}}, hi_v};
                end
            end else begin
                for (int i = 0; i < 8; i++) begin
                    logic signed [ACC_W-1:0] v;
                    v = $signed(st_entry_lo_q[i * ACC_W +: ACC_W]);
                    st_buf_data[64*i +: 64] = {{(64-ACC_W){v[ACC_W-1]}}, v};
                end
            end
        end
    end else begin : g_st_slice_gt8
        always_comb begin
            for (int i = 0; i < 8; i++) begin
                logic signed [ACC_W-1:0] v;
                v = $signed(st_entry_lo_q[(int'(st_sub_idx) * 8 + i) * ACC_W +: ACC_W]);
                st_buf_data[64*i +: 64] = {{(64-ACC_W){v[ACC_W-1]}}, v};
            end
        end
    end

    wire [6:0] yw_to_4kb  = 7'd64 - {1'b0, st_addr_q[11:6]};
    wire [6:0] yw_rem_cap = (st_beats_left_q < 32'(Y_MAX_BURST)) ? st_beats_left_q[6:0] : 7'(Y_MAX_BURST);
    wire [6:0] yw_bl_next = (yw_rem_cap < yw_to_4kb) ? yw_rem_cap : yw_to_4kb;

    assign m_axi_io_awvalid = (state == S_STORE_OUT) && (yw_state == YW_AW);
    assign m_axi_io_awaddr  = {st_addr_q[63:6], 6'd0};
    assign m_axi_io_awlen   = yw_bl_q - 8'd1;
    assign m_axi_io_awsize  = 3'd6;
    assign m_axi_io_awburst = 2'b01;

    assign m_axi_io_wvalid  = (state == S_STORE_OUT) && (yw_state == YW_W) && st_buf_valid;
    assign m_axi_io_wdata   = st_buf_data;
    assign m_axi_io_wstrb   = 64'hFFFF_FFFF_FFFF_FFFF;
    assign m_axi_io_wlast   = (yw_rem_q == 8'd1);
    assign m_axi_io_bready  = (state == S_STORE_OUT) && (yw_state == YW_B);

    wire st_w_fire  = m_axi_io_wvalid && m_axi_io_wready;
    wire store_done = (state == S_STORE_OUT) &&
                      ((out_512_beats == 32'd0) ||
                       ((yw_state == YW_B) && m_axi_io_bvalid &&
                        (st_beats_left_q == {24'd0, yw_bl_q})));

    always_ff @(posedge ap_clk) begin
        if (!ap_rst_n) begin
            sf_state        <= SF_IDLE;
            yw_state        <= YW_IDLE;
            st_entry_idx    <= 32'd0;
            st_entry_hi_q   <= '0;
            st_sub_idx      <= '0;
            st_addr_q       <= 64'd0;
            st_beats_left_q <= 32'd0;
            yw_bl_q         <= 8'd0;
            yw_rem_q        <= 8'd0;
        end else if (store_start) begin
            st_entry_idx    <= 32'd0;
            st_sub_idx      <= '0;
            st_addr_q       <= {y_addr_q[63:6], 6'd0};
            st_beats_left_q <= out_512_beats;
            if (out_512_beats != 32'd0) begin
                sf_state <= SF_REQ;
                yw_state <= YW_IDLE;
            end else begin
                sf_state <= SF_IDLE;
                yw_state <= YW_IDLE;
            end
        end else if (state == S_STORE_OUT) begin
            case (sf_state)
                SF_REQ: begin
                    st_entry_idx <= st_entry_idx + 32'd1;
                    sf_state     <= SF_WAIT;
                end
                SF_WAIT: begin
                    sf_state <= SF_LATCH;
                end
                SF_LATCH: begin
                    // st_entry_lo_q latches via replicated sf_latch_en_q on this posedge
                    st_sub_idx <= '0;
                    if (need_hi_pack) begin
                        if (st_entry_idx < out_entries_q) begin
                            sf_state <= SF_REQ_HI;
                        end else begin
                            st_entry_hi_q <= '0;
                            sf_state      <= SF_EMIT;
                        end
                    end else begin
                        sf_state <= SF_EMIT;
                    end
                end
                SF_REQ_HI: begin
                    st_entry_idx <= st_entry_idx + 32'd1;
                    sf_state     <= SF_WAIT_HI;
                end
                SF_WAIT_HI: begin
                    sf_state <= SF_LATCH_HI;
                end
                SF_LATCH_HI: begin
                    st_entry_hi_q <= out_rdata_oreg;
                    sf_state      <= SF_EMIT;
                end
                SF_EMIT: begin
                    if (st_w_fire) begin
                        if (!need_hi_pack && ({1'b0, st_sub_idx} + (OUT_SUB_W + 1)'(1) < beats_per_out_eff)) begin
                            st_sub_idx <= st_sub_idx + 1'b1;
                        end else if (st_entry_idx < out_entries_q) begin
                            sf_state <= SF_REQ;
                        end else begin
                            sf_state <= SF_IDLE;
                        end
                    end
                end
                default: ;
            endcase

            case (yw_state)
                YW_IDLE: begin
                    if (st_beats_left_q != 32'd0) begin
                        yw_bl_q  <= {1'b0, yw_bl_next};
                        yw_rem_q <= {1'b0, yw_bl_next};
                        yw_state <= YW_AW;
                    end
                end
                YW_AW: begin
                    if (m_axi_io_awready) yw_state <= YW_W;
                end
                YW_W: begin
                    if (st_w_fire) begin
                        yw_rem_q <= yw_rem_q - 8'd1;
                        if (yw_rem_q == 8'd1) yw_state <= YW_B;
                    end
                end
                YW_B: begin
                    if (m_axi_io_bvalid) begin
                        st_addr_q       <= st_addr_q + {50'd0, yw_bl_q, 6'd0};
                        st_beats_left_q <= st_beats_left_q - {24'd0, yw_bl_q};
                        yw_state        <= YW_IDLE;
                    end
                end
                default: yw_state <= YW_IDLE;
            endcase
        end
    end

    // =========================================================================
    // 8. Top-level Phase Sequencing FSM (registered S_COMP_PREP & S_STORE_PREP)
    // =========================================================================
    always_comb begin
        act_dma_start = 1'b0;
        all_done      = 1'b0;

        case (state)
            S_INIT: begin
                if (op_flags_q[0])                          act_dma_start = 1'b1;
                else if (!op_flags_q[1] && !op_flags_q[2])  all_done      = 1'b1;
            end
            S_LOAD_ACT: begin
                if (act_load_done && !op_flags_q[1] && !op_flags_q[2]) all_done = 1'b1;
            end
            S_COMPUTE: begin
                if (compute_done && !op_flags_q[2]) all_done = 1'b1;
            end
            S_STORE_OUT: begin
                if (store_done) all_done = 1'b1;
            end
            default: ;
        endcase
    end

    always_ff @(posedge ap_clk) begin
        if (!ap_rst_n) begin
            state <= S_IDLE;
        end else begin
            case (state)
                S_IDLE: begin
                    if (ap_start_q) state <= S_INIT;
                end
                S_INIT: begin
                    if (op_flags_q[0])      state <= S_LOAD_ACT;
                    else if (op_flags_q[1]) state <= S_COMP_PREP;
                    else if (op_flags_q[2]) state <= S_STORE_PREP;
                    else                    state <= S_IDLE;
                end
                S_LOAD_ACT: begin
                    if (act_load_done) begin
                        if (op_flags_q[1])      state <= S_COMP_PREP;
                        else if (op_flags_q[2]) state <= S_STORE_PREP;
                        else                    state <= S_IDLE;
                    end
                end
                S_COMP_PREP: begin
                    state <= S_COMPUTE;
                end
                S_COMPUTE: begin
                    if (compute_done) begin
                        if (op_flags_q[2]) state <= S_STORE_PREP;
                        else               state <= S_IDLE;
                    end
                end
                S_STORE_PREP: begin
                    state <= S_STORE_OUT;
                end
                S_STORE_OUT: begin
                    if (store_done) state <= S_IDLE;
                end
                default: state <= S_IDLE;
            endcase
        end
    end
endmodule
