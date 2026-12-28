// Lab 7 (RTL track): hand-written AXI4 memory-mapped accelerator kernel wrapping Lab 3's gemv_w4a8.
//
// Drop-in interface match for the HLS track (gemv_w4a8_kernel in src/gemv_w4a8_kernel.cpp):
//   * s_axi_control : 32-bit AXI4-Lite slave with the exact Vitis HLS register map (0x00..0x54)
//   * m_axi_gmem0   : 128-bit AXI4 read master for weights (16-beat aligned INCR bursts, 4 KB safe,
//                     credit-based pipelined outstanding reads into a 64-beat FIFO)
//   * m_axi_gmem1   : 128-bit AXI4 read/write master for activations (AR/R) and packed 64-bit
//                     sign-extended results y (AW/W/B, 2 rows per 128-bit beat)
//   * Compute core  : Lab 3's gemv_w4a8 (P=16, 1 DSP48E2 vs. HLS's 9 DSP48E2)
//
// Because the port list and register map match HLS's gemv_w4a8_kernel identically, the same host
// drivers run both tracks on Alveo U50 (XRT/pyxrt) and AWS F2 (HBM2 + XDMA).
module gemv_w4a8_kernel_rtl #(
    parameter int C_S_AXI_CONTROL_ADDR_WIDTH = 7,
    parameter int C_S_AXI_CONTROL_DATA_WIDTH = 32,
    parameter int C_M_AXI_GMEM0_ID_WIDTH     = 1,
    parameter int C_M_AXI_GMEM0_ADDR_WIDTH   = 64,
    parameter int C_M_AXI_GMEM0_DATA_WIDTH   = 128,
    parameter int C_M_AXI_GMEM1_ID_WIDTH     = 1,
    parameter int C_M_AXI_GMEM1_ADDR_WIDTH   = 64,
    parameter int C_M_AXI_GMEM1_DATA_WIDTH   = 128,
    parameter int P                          = 16,
    parameter int MAX_K_BEATS                = 16
) (
    input  logic                                    ap_clk,
    input  logic                                    ap_rst_n,

    // AXI4-Lite control slave (exact Vitis HLS s_axi_control map)
    input  logic                                    s_axi_control_AWVALID,
    output logic                                    s_axi_control_AWREADY,
    input  logic [C_S_AXI_CONTROL_ADDR_WIDTH-1:0]   s_axi_control_AWADDR,
    input  logic                                    s_axi_control_WVALID,
    output logic                                    s_axi_control_WREADY,
    input  logic [C_S_AXI_CONTROL_DATA_WIDTH-1:0]   s_axi_control_WDATA,
    input  logic [C_S_AXI_CONTROL_DATA_WIDTH/8-1:0] s_axi_control_WSTRB,
    input  logic                                    s_axi_control_ARVALID,
    output logic                                    s_axi_control_ARREADY,
    input  logic [C_S_AXI_CONTROL_ADDR_WIDTH-1:0]   s_axi_control_ARADDR,
    output logic                                    s_axi_control_RVALID,
    input  logic                                    s_axi_control_RREADY,
    output logic [C_S_AXI_CONTROL_DATA_WIDTH-1:0]   s_axi_control_RDATA,
    output logic [1:0]                              s_axi_control_RRESP,
    output logic                                    s_axi_control_BVALID,
    input  logic                                    s_axi_control_BREADY,
    output logic [1:0]                              s_axi_control_BRESP,
    output logic                                    interrupt,

    // AXI4 master gmem0 (read-only weights; write channels tied off)
    output logic                                    m_axi_gmem0_AWVALID,
    input  logic                                    m_axi_gmem0_AWREADY,
    output logic [C_M_AXI_GMEM0_ADDR_WIDTH-1:0]     m_axi_gmem0_AWADDR,
    output logic [C_M_AXI_GMEM0_ID_WIDTH-1:0]       m_axi_gmem0_AWID,
    output logic [7:0]                              m_axi_gmem0_AWLEN,
    output logic [2:0]                              m_axi_gmem0_AWSIZE,
    output logic [1:0]                              m_axi_gmem0_AWBURST,
    output logic [1:0]                              m_axi_gmem0_AWLOCK,
    output logic [3:0]                              m_axi_gmem0_AWCACHE,
    output logic [2:0]                              m_axi_gmem0_AWPROT,
    output logic [3:0]                              m_axi_gmem0_AWQOS,
    output logic [3:0]                              m_axi_gmem0_AWREGION,
    output logic                                    m_axi_gmem0_WVALID,
    input  logic                                    m_axi_gmem0_WREADY,
    output logic [C_M_AXI_GMEM0_DATA_WIDTH-1:0]     m_axi_gmem0_WDATA,
    output logic [C_M_AXI_GMEM0_DATA_WIDTH/8-1:0]   m_axi_gmem0_WSTRB,
    output logic                                    m_axi_gmem0_WLAST,
    output logic                                    m_axi_gmem0_ARVALID,
    input  logic                                    m_axi_gmem0_ARREADY,
    output logic [C_M_AXI_GMEM0_ADDR_WIDTH-1:0]     m_axi_gmem0_ARADDR,
    output logic [C_M_AXI_GMEM0_ID_WIDTH-1:0]       m_axi_gmem0_ARID,
    output logic [7:0]                              m_axi_gmem0_ARLEN,
    output logic [2:0]                              m_axi_gmem0_ARSIZE,
    output logic [1:0]                              m_axi_gmem0_ARBURST,
    output logic [1:0]                              m_axi_gmem0_ARLOCK,
    output logic [3:0]                              m_axi_gmem0_ARCACHE,
    output logic [2:0]                              m_axi_gmem0_ARPROT,
    output logic [3:0]                              m_axi_gmem0_ARQOS,
    output logic [3:0]                              m_axi_gmem0_ARREGION,
    input  logic                                    m_axi_gmem0_RVALID,
    output logic                                    m_axi_gmem0_RREADY,
    input  logic [C_M_AXI_GMEM0_DATA_WIDTH-1:0]     m_axi_gmem0_RDATA,
    input  logic                                    m_axi_gmem0_RLAST,
    input  logic [C_M_AXI_GMEM0_ID_WIDTH-1:0]       m_axi_gmem0_RID,
    input  logic [1:0]                              m_axi_gmem0_RRESP,
    input  logic                                    m_axi_gmem0_BVALID,
    output logic                                    m_axi_gmem0_BREADY,
    input  logic [1:0]                              m_axi_gmem0_BRESP,
    input  logic [C_M_AXI_GMEM0_ID_WIDTH-1:0]       m_axi_gmem0_BID,

    // AXI4 master gmem1 (AR/R for activations, AW/W/B for results y)
    output logic                                    m_axi_gmem1_AWVALID,
    input  logic                                    m_axi_gmem1_AWREADY,
    output logic [C_M_AXI_GMEM1_ADDR_WIDTH-1:0]     m_axi_gmem1_AWADDR,
    output logic [C_M_AXI_GMEM1_ID_WIDTH-1:0]       m_axi_gmem1_AWID,
    output logic [7:0]                              m_axi_gmem1_AWLEN,
    output logic [2:0]                              m_axi_gmem1_AWSIZE,
    output logic [1:0]                              m_axi_gmem1_AWBURST,
    output logic [1:0]                              m_axi_gmem1_AWLOCK,
    output logic [3:0]                              m_axi_gmem1_AWCACHE,
    output logic [2:0]                              m_axi_gmem1_AWPROT,
    output logic [3:0]                              m_axi_gmem1_AWQOS,
    output logic [3:0]                              m_axi_gmem1_AWREGION,
    output logic                                    m_axi_gmem1_WVALID,
    input  logic                                    m_axi_gmem1_WREADY,
    output logic [C_M_AXI_GMEM1_DATA_WIDTH-1:0]     m_axi_gmem1_WDATA,
    output logic [C_M_AXI_GMEM1_DATA_WIDTH/8-1:0]   m_axi_gmem1_WSTRB,
    output logic                                    m_axi_gmem1_WLAST,
    output logic                                    m_axi_gmem1_ARVALID,
    input  logic                                    m_axi_gmem1_ARREADY,
    output logic [C_M_AXI_GMEM1_ADDR_WIDTH-1:0]     m_axi_gmem1_ARADDR,
    output logic [C_M_AXI_GMEM1_ID_WIDTH-1:0]       m_axi_gmem1_ARID,
    output logic [7:0]                              m_axi_gmem1_ARLEN,
    output logic [2:0]                              m_axi_gmem1_ARSIZE,
    output logic [1:0]                              m_axi_gmem1_ARBURST,
    output logic [1:0]                              m_axi_gmem1_ARLOCK,
    output logic [3:0]                              m_axi_gmem1_ARCACHE,
    output logic [2:0]                              m_axi_gmem1_ARPROT,
    output logic [3:0]                              m_axi_gmem1_ARQOS,
    output logic [3:0]                              m_axi_gmem1_ARREGION,
    input  logic                                    m_axi_gmem1_RVALID,
    output logic                                    m_axi_gmem1_RREADY,
    input  logic [C_M_AXI_GMEM1_DATA_WIDTH-1:0]     m_axi_gmem1_RDATA,
    input  logic                                    m_axi_gmem1_RLAST,
    input  logic [C_M_AXI_GMEM1_ID_WIDTH-1:0]       m_axi_gmem1_RID,
    input  logic [1:0]                              m_axi_gmem1_RRESP,
    input  logic                                    m_axi_gmem1_BVALID,
    output logic                                    m_axi_gmem1_BREADY,
    input  logic [1:0]                              m_axi_gmem1_BRESP,
    input  logic [C_M_AXI_GMEM1_ID_WIDTH-1:0]       m_axi_gmem1_BID
);
    localparam int BEAT_W       = 16 + 4 * P;  // 80 bits: {scale[15:0], weights[63:0]}
    localparam int W_FIFO_DEPTH = 64;          // 64 beats = 4 outstanding 16-beat bursts
    localparam int W_FIFO_AW    = $clog2(W_FIFO_DEPTH);
    localparam int W_MAX_BURST  = 16;          // 16 x 16 B = 256 B per AXI4 INCR burst
    localparam int Y_FIFO_DEPTH = 64;          // 64 packed 128-bit beats = 128 output rows
    localparam int Y_FIFO_AW    = $clog2(Y_FIFO_DEPTH);
    localparam int Y_MAX_BURST  = 16;          // 16 x 16 B = 256 B per AXI4 write burst
    localparam int ACT_AW       = $clog2(MAX_K_BEATS);

    // Silence unused tie-off inputs for strict lint cleanliness
    wire _unused_ok = &{1'b0,
        m_axi_gmem0_AWREADY, m_axi_gmem0_WREADY, m_axi_gmem0_RLAST,
        m_axi_gmem0_RID, m_axi_gmem0_RRESP, m_axi_gmem0_BVALID, m_axi_gmem0_BRESP, m_axi_gmem0_BID,
        m_axi_gmem1_RLAST, m_axi_gmem1_RID, m_axi_gmem1_RRESP, m_axi_gmem1_BRESP, m_axi_gmem1_BID,
        m_axi_gmem0_RDATA[127:BEAT_W], s_axi_control_WSTRB};

    // Constant AXI4 sideband tie-offs
    assign m_axi_gmem0_AWVALID  = 1'b0;
    assign m_axi_gmem0_AWADDR   = '0;
    assign m_axi_gmem0_AWID     = '0;
    assign m_axi_gmem0_AWLEN    = 8'd0;
    assign m_axi_gmem0_AWSIZE   = 3'd4;
    assign m_axi_gmem0_AWBURST  = 2'b01;
    assign m_axi_gmem0_AWLOCK   = 2'b00;
    assign m_axi_gmem0_AWCACHE  = 4'b0011;
    assign m_axi_gmem0_AWPROT   = 3'b000;
    assign m_axi_gmem0_AWQOS    = 4'd0;
    assign m_axi_gmem0_AWREGION = 4'd0;
    assign m_axi_gmem0_WVALID   = 1'b0;
    assign m_axi_gmem0_WDATA    = '0;
    assign m_axi_gmem0_WSTRB    = '0;
    assign m_axi_gmem0_WLAST    = 1'b0;
    assign m_axi_gmem0_BREADY   = 1'b1;

    assign m_axi_gmem0_ARID     = '0;
    assign m_axi_gmem0_ARSIZE   = 3'd4;    // 16 bytes / beat
    assign m_axi_gmem0_ARBURST  = 2'b01;   // INCR
    assign m_axi_gmem0_ARLOCK   = 2'b00;
    assign m_axi_gmem0_ARCACHE  = 4'b0011;
    assign m_axi_gmem0_ARPROT   = 3'b000;
    assign m_axi_gmem0_ARQOS    = 4'd0;
    assign m_axi_gmem0_ARREGION = 4'd0;

    assign m_axi_gmem1_AWID     = '0;
    assign m_axi_gmem1_AWSIZE   = 3'd4;    // 16 bytes / beat
    assign m_axi_gmem1_AWBURST  = 2'b01;   // INCR
    assign m_axi_gmem1_AWLOCK   = 2'b00;
    assign m_axi_gmem1_AWCACHE  = 4'b0011;
    assign m_axi_gmem1_AWPROT   = 3'b000;
    assign m_axi_gmem1_AWQOS    = 4'd0;
    assign m_axi_gmem1_AWREGION = 4'd0;

    assign m_axi_gmem1_ARID     = '0;
    assign m_axi_gmem1_ARSIZE   = 3'd4;    // 16 bytes / beat
    assign m_axi_gmem1_ARBURST  = 2'b01;   // INCR
    assign m_axi_gmem1_ARLOCK   = 2'b00;
    assign m_axi_gmem1_ARCACHE  = 4'b0011;
    assign m_axi_gmem1_ARPROT   = 3'b000;
    assign m_axi_gmem1_ARQOS    = 4'd0;
    assign m_axi_gmem1_ARREGION = 4'd0;

    // =========================================================================
    // 1. AXI4-Lite control slave (exact Vitis HLS s_axi_control register map)
    // =========================================================================
    typedef enum logic [1:0] { S_IDLE, S_LOAD_ACT, S_RUN } state_t;
    state_t state;

    logic        ap_start_q, ap_done_q, ap_ready_q, gie_q;
    logic [1:0]  ier_q, isr_q;
    logic [63:0] reg_wmem, reg_act, reg_y;
    logic [31:0] reg_base, reg_beats, reg_rows, reg_kb, reg_gb;
    logic        run_start, run_done;

    // Independent AW / W capture (AXI4-Lite compliant: VALID never waits on READY)
    logic                                  aw_got, w_got, bvalid_q;
    logic [C_S_AXI_CONTROL_ADDR_WIDTH-1:0] aw_addr_q;
    logic [31:0]                           w_data_q;
    logic                                  rvalid_q;
    logic [31:0]                           rdata_q;

    assign s_axi_control_AWREADY = !aw_got && !bvalid_q;
    assign s_axi_control_WREADY  = !w_got  && !bvalid_q;
    assign s_axi_control_BVALID  = bvalid_q;
    assign s_axi_control_BRESP   = 2'b00;
    assign s_axi_control_ARREADY = !rvalid_q;
    assign s_axi_control_RVALID  = rvalid_q;
    assign s_axi_control_RDATA   = rdata_q;
    assign s_axi_control_RRESP   = 2'b00;
    assign interrupt             = gie_q && (|(ier_q & isr_q));

    wire axil_wr_fire = aw_got && w_got;
    wire axil_rd_fire = s_axi_control_ARVALID && s_axi_control_ARREADY;
    assign run_start  = (state == S_IDLE) && ap_start_q;

    always_ff @(posedge ap_clk) begin
        if (!ap_rst_n) begin
            aw_got     <= 1'b0;
            w_got      <= 1'b0;
            bvalid_q   <= 1'b0;
            aw_addr_q  <= '0;
            w_data_q   <= 32'd0;
            rvalid_q   <= 1'b0;
            rdata_q    <= 32'd0;
            ap_start_q <= 1'b0;
            ap_done_q  <= 1'b0;
            ap_ready_q <= 1'b0;
            gie_q      <= 1'b0;
            ier_q      <= 2'b00;
            isr_q      <= 2'b00;
            reg_wmem   <= 64'd0;
            reg_act    <= 64'd0;
            reg_y      <= 64'd0;
            reg_base   <= 32'd0;
            reg_beats  <= 32'd0;
            reg_rows   <= 32'd0;
            reg_kb     <= 32'd0;
            reg_gb     <= 32'd0;
        end else begin
            // Write channel capture
            if (s_axi_control_AWVALID && s_axi_control_AWREADY) begin
                aw_got    <= 1'b1;
                aw_addr_q <= s_axi_control_AWADDR;
            end
            if (s_axi_control_WVALID && s_axi_control_WREADY) begin
                w_got    <= 1'b1;
                w_data_q <= s_axi_control_WDATA;
            end
            if (bvalid_q && s_axi_control_BREADY) bvalid_q <= 1'b0;

            // Clear ap_start once accepted; latch done/ready/isr on run completion
            if (run_start) ap_start_q <= 1'b0;
            if (run_done) begin
                ap_done_q  <= 1'b1;
                ap_ready_q <= 1'b1;
                isr_q      <= 2'b11;
            end

            // Register writes
            if (axil_wr_fire) begin
                aw_got   <= 1'b0;
                w_got    <= 1'b0;
                bvalid_q <= 1'b1;
                case (aw_addr_q)
                    7'h00: if (w_data_q[0] && (state == S_IDLE)) ap_start_q <= 1'b1;
                    7'h04: gie_q          <= w_data_q[0];
                    7'h08: ier_q          <= w_data_q[1:0];
                    7'h0C: isr_q          <= isr_q ^ w_data_q[1:0];  // toggle-on-write (HLS compat)
                    7'h10: reg_wmem[31:0]  <= w_data_q;
                    7'h14: reg_wmem[63:32] <= w_data_q;
                    7'h1C: reg_act[31:0]   <= w_data_q;
                    7'h20: reg_act[63:32]  <= w_data_q;
                    7'h28: reg_y[31:0]     <= w_data_q;
                    7'h2C: reg_y[63:32]    <= w_data_q;
                    7'h34: reg_base        <= w_data_q;
                    7'h3C: reg_beats       <= w_data_q;
                    7'h44: reg_rows        <= w_data_q;
                    7'h4C: reg_kb          <= w_data_q;
                    7'h54: reg_gb          <= w_data_q;
                    default: ;
                endcase
            end

            // Read channel (AP_CTRL[1]/AP_CTRL[3] and ISR clear on read, matching Vitis HLS)
            if (rvalid_q && s_axi_control_RREADY) rvalid_q <= 1'b0;
            if (axil_rd_fire) begin
                rvalid_q <= 1'b1;
                case (s_axi_control_ARADDR)
                    7'h00: begin
                        rdata_q <= {22'd0, interrupt, 5'd0, ap_ready_q,
                                    (state == S_IDLE), ap_done_q, ap_start_q};
                        if (!run_done) begin
                            ap_done_q  <= 1'b0;
                            ap_ready_q <= 1'b0;
                        end
                    end
                    7'h04: rdata_q <= {31'd0, gie_q};
                    7'h08: rdata_q <= {30'd0, ier_q};
                    7'h0C: begin
                        rdata_q <= {30'd0, isr_q};
                        if (!run_done) isr_q <= 2'b00;
                    end
                    7'h10: rdata_q <= reg_wmem[31:0];
                    7'h14: rdata_q <= reg_wmem[63:32];
                    7'h1C: rdata_q <= reg_act[31:0];
                    7'h20: rdata_q <= reg_act[63:32];
                    7'h28: rdata_q <= reg_y[31:0];
                    7'h2C: rdata_q <= reg_y[63:32];
                    7'h34: rdata_q <= reg_base;
                    7'h3C: rdata_q <= reg_beats;
                    7'h44: rdata_q <= reg_rows;
                    7'h4C: rdata_q <= reg_kb;
                    7'h54: rdata_q <= reg_gb;
                    default: rdata_q <= 32'd0;
                endcase
            end
        end
    end

    // =========================================================================
    // 2. Process 1: load_act over m_axi_gmem1 (AR/R -> gemv_w4a8 act_mem)
    // =========================================================================
    logic [63:0]       act_ar_addr;
    logic [7:0]        act_ar_left, act_rx_idx, act_rx_left;
    logic [7:0]        kb_q, gb_q;
    logic              act_ar_valid_q;
    logic [7:0]        act_ar_len_q;

    // 4 KB boundary helper: remaining 16-byte beats before next 4 KB boundary (1..256)
    function automatic logic [8:0] beats_to_4kb(input logic [63:0] addr);
        return 9'd256 - {1'b0, addr[11:4]};
    endfunction

    logic [8:0] act_4kb_lim, act_bl_next;
    always_comb begin
        act_4kb_lim = beats_to_4kb(act_ar_addr);
        act_bl_next = ({1'b0, act_ar_left} < act_4kb_lim) ? {1'b0, act_ar_left} : act_4kb_lim;
    end

    wire act_rx_fire    = (state == S_LOAD_ACT) && m_axi_gmem1_RVALID && m_axi_gmem1_RREADY;
    wire act_load_done  = act_rx_fire && (act_rx_left == 8'd1);

    assign m_axi_gmem1_ARVALID = act_ar_valid_q;
    assign m_axi_gmem1_ARADDR  = act_ar_addr;
    assign m_axi_gmem1_ARLEN   = act_ar_len_q;
    assign m_axi_gmem1_RREADY  = (state == S_LOAD_ACT);

    // =========================================================================
    // 3. Process 2: read_weights over m_axi_gmem0 (AR/R -> 64-deep FIFO)
    // =========================================================================
    logic [BEAT_W-1:0]  w_fifo [W_FIFO_DEPTH];
    logic [W_FIFO_AW-1:0] w_wr_ptr, w_rd_ptr;
    logic [W_FIFO_AW:0] w_fifo_count;     // beats currently stored in w_fifo
    logic [W_FIFO_AW:0] w_fifo_reserved;  // stored + in-flight beats requested on AR

    logic [63:0] w_ar_addr;
    logic [31:0] w_ar_left;
    logic        w_ar_valid_q;
    logic [7:0]  w_ar_len_q;
    logic [8:0]  w_ar_beats_q;            // w_ar_len_q + 1

    logic [8:0]  w_4kb_lim, w_rem_cap, w_bl_next;
    wire  [W_FIFO_AW:0] w_fifo_free = W_FIFO_DEPTH[W_FIFO_AW:0] - w_fifo_reserved;

    always_comb begin
        w_4kb_lim = beats_to_4kb(w_ar_addr);
        w_rem_cap = (w_ar_left < 32'(W_MAX_BURST)) ? w_ar_left[8:0] : 9'(W_MAX_BURST);
        w_bl_next = (w_rem_cap < w_4kb_lim) ? w_rem_cap : w_4kb_lim;
    end

    wire w_ar_fire  = m_axi_gmem0_ARVALID && m_axi_gmem0_ARREADY;
    wire w_r_fire   = (state == S_RUN) && m_axi_gmem0_RVALID && m_axi_gmem0_RREADY;
    wire w_can_issue = (state == S_RUN) && !w_ar_valid_q && (w_ar_left != 32'd0) &&
                       ({{(9-(W_FIFO_AW+1)){1'b0}}, w_fifo_free} >= w_bl_next);

    assign m_axi_gmem0_ARVALID = w_ar_valid_q;
    assign m_axi_gmem0_ARADDR  = w_ar_addr;
    assign m_axi_gmem0_ARLEN   = w_ar_len_q;
    assign m_axi_gmem0_RREADY  = (state == S_RUN);  // guaranteed room via w_fifo_reserved!

    // =========================================================================
    // 4. Process 3: Lab 3 W4A8 GEMV compute core (1 DSP48E2)
    // =========================================================================
    logic               gemv_w_valid, gemv_w_ready;
    logic [BEAT_W-1:0]  gemv_w_beat;
    logic               gemv_y_valid, gemv_y_ready;
    logic signed [47:0] gemv_y_data;

    assign gemv_w_valid = (state == S_RUN) && (w_fifo_count != '0);
    assign gemv_w_beat  = w_fifo[w_rd_ptr];
    wire   w_pop        = gemv_w_valid && gemv_w_ready;

    gemv_w4a8 #(
        .P           (P),
        .MAX_K_BEATS (MAX_K_BEATS),
        .ACC_W       (48),
        .REG_PROD    (1)
    ) u_gemv (
        .clk         (ap_clk),
        .rst         (!ap_rst_n),
        .clear       (run_start),
        .cfg_k_beats (kb_q),
        .cfg_g_beats (gb_q),
        .act_we      (act_rx_fire),
        .act_addr    (act_rx_idx[ACT_AW-1:0]),
        .act_wdata   (m_axi_gmem1_RDATA),
        .w_valid     (gemv_w_valid),
        .w_ready     (gemv_w_ready),
        .w_data      (gemv_w_beat[4*P-1:0]),
        .w_scale     (gemv_w_beat[BEAT_W-1:4*P]),
        .y_valid     (gemv_y_valid),
        .y_ready     (gemv_y_ready),
        .y_data      (gemv_y_data)
    );

    // =========================================================================
    // 5. Process 4: write_y over m_axi_gmem1 (AW/W/B, 2 x int64 rows / 128b beat)
    // =========================================================================
    logic [127:0] y_fifo_data [Y_FIFO_DEPTH];
    logic [15:0]  y_fifo_strb [Y_FIFO_DEPTH];
    logic [Y_FIFO_AW-1:0] y_wr_ptr, y_rd_ptr;
    logic [Y_FIFO_AW:0]   y_fifo_count;

    logic [31:0]  y_rows_total, y_rows_rx;
    logic [63:0]  y_lo_hold;
    logic         y_have_lo;

    wire [63:0]   y_sext     = {{16{gemv_y_data[47]}}, gemv_y_data};
    wire          y_rx_fire  = (state == S_RUN) && gemv_y_valid && gemv_y_ready;
    wire          y_last_row = (y_rows_rx + 32'd1 == y_rows_total);
    wire          y_push     = y_rx_fire && (y_have_lo || y_last_row);
    wire [127:0]  y_push_d   = y_have_lo ? {y_sext, y_lo_hold} : {64'd0, y_sext};
    wire [15:0]   y_push_s   = y_have_lo ? 16'hFFFF            : 16'h00FF;
    wire          y_all_rx   = (y_rows_rx == y_rows_total);

    assign gemv_y_ready = (state == S_RUN) && (y_fifo_count < (Y_FIFO_DEPTH[Y_FIFO_AW:0] - 1));

    typedef enum logic [1:0] { YW_IDLE, YW_AW, YW_W, YW_B } yw_state_t;
    yw_state_t   yw_state;
    logic [63:0] y_aw_addr;
    logic [31:0] y_beats_left;
    logic [7:0]  y_aw_len_q, y_w_left;

    logic [8:0]  y_4kb_lim, y_avail_cap, y_rem_cap, y_bl_next;
    always_comb begin
        y_4kb_lim   = beats_to_4kb(y_aw_addr);
        y_avail_cap = ({{(9-(Y_FIFO_AW+1)){1'b0}}, y_fifo_count} < 9'(Y_MAX_BURST))
                    ? {{(9-(Y_FIFO_AW+1)){1'b0}}, y_fifo_count} : 9'(Y_MAX_BURST);
        y_rem_cap   = (y_beats_left < 32'(Y_MAX_BURST)) ? y_beats_left[8:0] : 9'(Y_MAX_BURST);
        y_bl_next   = (y_avail_cap < y_rem_cap) ? y_avail_cap : y_rem_cap;
        if (y_4kb_lim < y_bl_next) y_bl_next = y_4kb_lim;
    end

    wire y_start_burst = (state == S_RUN) && (yw_state == YW_IDLE) && (y_beats_left != 32'd0) &&
                         ((y_fifo_count >= Y_MAX_BURST[Y_FIFO_AW:0]) ||
                          (y_all_rx && (y_fifo_count != '0)));
    wire y_w_fire = (yw_state == YW_W) && m_axi_gmem1_WVALID && m_axi_gmem1_WREADY;
    wire y_b_fire = (yw_state == YW_B) && m_axi_gmem1_BVALID && m_axi_gmem1_BREADY;

    assign m_axi_gmem1_AWVALID = (yw_state == YW_AW);
    assign m_axi_gmem1_AWADDR  = y_aw_addr;
    assign m_axi_gmem1_AWLEN   = y_aw_len_q;
    assign m_axi_gmem1_WVALID  = (yw_state == YW_W);
    assign m_axi_gmem1_WDATA   = y_fifo_data[y_rd_ptr];
    assign m_axi_gmem1_WSTRB   = y_fifo_strb[y_rd_ptr];
    assign m_axi_gmem1_WLAST   = (y_w_left == 8'd1);
    assign m_axi_gmem1_BREADY  = (yw_state == YW_B);

    assign run_done = (state == S_RUN) && y_b_fire && (y_beats_left == 32'd0);

    // =========================================================================
    // 6. Main sequential control & FIFO state
    // =========================================================================
    always_ff @(posedge ap_clk) begin
        if (!ap_rst_n) begin
            state           <= S_IDLE;
            kb_q            <= 8'd0;
            gb_q            <= 8'd0;
            act_ar_addr     <= 64'd0;
            act_ar_left     <= 8'd0;
            act_rx_idx      <= 8'd0;
            act_rx_left     <= 8'd0;
            act_ar_valid_q  <= 1'b0;
            act_ar_len_q    <= 8'd0;
            w_wr_ptr        <= '0;
            w_rd_ptr        <= '0;
            w_fifo_count    <= '0;
            w_fifo_reserved <= '0;
            w_ar_addr       <= 64'd0;
            w_ar_left       <= 32'd0;
            w_ar_valid_q    <= 1'b0;
            w_ar_len_q      <= 8'd0;
            w_ar_beats_q    <= 9'd0;
            y_wr_ptr        <= '0;
            y_rd_ptr        <= '0;
            y_fifo_count    <= '0;
            y_rows_total    <= 32'd0;
            y_rows_rx       <= 32'd0;
            y_lo_hold       <= 64'd0;
            y_have_lo       <= 1'b0;
            yw_state        <= YW_IDLE;
            y_aw_addr       <= 64'd0;
            y_beats_left    <= 32'd0;
            y_aw_len_q      <= 8'd0;
            y_w_left        <= 8'd0;
        end else begin
            // Default: start a new GEMV call
            if (run_start) begin
                state           <= S_LOAD_ACT;
                kb_q            <= reg_kb[7:0];
                gb_q            <= reg_gb[7:0];
                act_ar_addr     <= reg_act;
                act_ar_left     <= reg_kb[7:0];
                act_rx_idx      <= 8'd0;
                act_rx_left     <= reg_kb[7:0];
                act_ar_valid_q  <= 1'b0;
                w_wr_ptr        <= '0;
                w_rd_ptr        <= '0;
                w_fifo_count    <= '0;
                w_fifo_reserved <= '0;
                w_ar_addr       <= reg_wmem + {28'd0, reg_base, 4'b0};
                w_ar_left       <= reg_beats;
                w_ar_valid_q    <= 1'b0;
                y_wr_ptr        <= '0;
                y_rd_ptr        <= '0;
                y_fifo_count    <= '0;
                y_rows_total    <= reg_rows;
                y_rows_rx       <= 32'd0;
                y_have_lo       <= 1'b0;
                yw_state        <= YW_IDLE;
                y_aw_addr       <= reg_y;
                y_beats_left    <= (reg_rows + 32'd1) >> 1;
            end

            // Phase 1: load_act (gmem1 AR/R)
            if (state == S_LOAD_ACT) begin
                if (!act_ar_valid_q && (act_ar_left != 8'd0)) begin
                    act_ar_valid_q <= 1'b1;
                    act_ar_len_q   <= act_bl_next[7:0] - 8'd1;
                end else if (act_ar_valid_q && m_axi_gmem1_ARREADY) begin
                    act_ar_valid_q <= 1'b0;
                    act_ar_addr    <= act_ar_addr + {51'd0, ({1'b0, act_ar_len_q} + 9'd1), 4'b0};
                    act_ar_left    <= act_ar_left - (act_ar_len_q + 8'd1);
                end
                if (act_rx_fire) begin
                    act_rx_idx  <= act_rx_idx + 8'd1;
                    act_rx_left <= act_rx_left - 8'd1;
                end
                if (act_load_done) state <= S_RUN;
            end

            // Phase 2: concurrent read_weights + compute + write_y
            if (state == S_RUN) begin
                // Weight AR credit-based burst issuer
                if (w_can_issue) begin
                    w_ar_valid_q <= 1'b1;
                    w_ar_len_q   <= w_bl_next[7:0] - 8'd1;
                    w_ar_beats_q <= w_bl_next;
                end else if (w_ar_fire) begin
                    w_ar_valid_q <= 1'b0;
                    w_ar_addr    <= w_ar_addr + {51'd0, w_ar_beats_q, 4'b0};
                    w_ar_left    <= w_ar_left - {23'd0, w_ar_beats_q};
                end

                // Weight FIFO storage & credit accounting
                if (w_r_fire) begin
                    w_fifo[w_wr_ptr] <= m_axi_gmem0_RDATA[BEAT_W-1:0];
                    w_wr_ptr         <= w_wr_ptr + 1'b1;
                end
                if (w_pop) w_rd_ptr <= w_rd_ptr + 1'b1;
                w_fifo_count    <= w_fifo_count
                                 + (w_r_fire ? {{W_FIFO_AW{1'b0}}, 1'b1} : '0)
                                 - (w_pop    ? {{W_FIFO_AW{1'b0}}, 1'b1} : '0);
                w_fifo_reserved <= w_fifo_reserved
                                 + (w_can_issue ? w_bl_next[W_FIFO_AW:0] : '0)
                                 - (w_pop       ? {{W_FIFO_AW{1'b0}}, 1'b1} : '0);

                // Result packer + FIFO
                if (y_rx_fire) begin
                    y_rows_rx <= y_rows_rx + 32'd1;
                    if (!y_have_lo && !y_last_row) begin
                        y_lo_hold <= y_sext;
                        y_have_lo <= 1'b1;
                    end else begin
                        y_have_lo <= 1'b0;
                    end
                end
                if (y_push) begin
                    y_fifo_data[y_wr_ptr] <= y_push_d;
                    y_fifo_strb[y_wr_ptr] <= y_push_s;
                    y_wr_ptr              <= y_wr_ptr + 1'b1;
                end
                if (y_w_fire) y_rd_ptr <= y_rd_ptr + 1'b1;
                y_fifo_count <= y_fifo_count
                              + (y_push   ? {{Y_FIFO_AW{1'b0}}, 1'b1} : '0)
                              - (y_w_fire ? {{Y_FIFO_AW{1'b0}}, 1'b1} : '0);

                // Result AXI4 write master FSM
                case (yw_state)
                    YW_IDLE: begin
                        if (y_start_burst) begin
                            y_aw_len_q <= y_bl_next[7:0] - 8'd1;
                            y_w_left   <= y_bl_next[7:0];
                            yw_state   <= YW_AW;
                        end
                    end
                    YW_AW: begin
                        if (m_axi_gmem1_AWREADY) yw_state <= YW_W;
                    end
                    YW_W: begin
                        if (y_w_fire) begin
                            y_w_left <= y_w_left - 8'd1;
                            if (y_w_left == 8'd1) begin
                                y_aw_addr    <= y_aw_addr + {51'd0, ({1'b0, y_aw_len_q} + 9'd1), 4'b0};
                                y_beats_left <= y_beats_left - {23'd0, ({1'b0, y_aw_len_q} + 9'd1)};
                                yw_state     <= YW_B;
                            end
                        end
                    end
                    YW_B: begin
                        if (y_b_fire) begin
                            yw_state <= YW_IDLE;
                            if (y_beats_left == 32'd0) state <= S_IDLE;
                        end
                    end
                    default: yw_state <= YW_IDLE;
                endcase
            end
        end
    end
endmodule
