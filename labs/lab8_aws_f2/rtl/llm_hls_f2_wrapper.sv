// Wrapper adapting Vitis HLS gemv_w4a8_kernel (128-bit m_axi_gmem0 + gmem1, 7-bit s_axi_control)
// to AWS F2's cl_dram_hbm_dma interfaces (512-bit AXI4 master into cl_axi_sc_2x2_wrapper -> HBM2,
// 32-bit AXI4-Lite slave from OCL BAR0).
//
// IMPORTANT: AWS's cl_axi_sc_2x2 SmartConnect is configured with SUPPORTS_NARROW_BURST=0 on 512-bit
// ports! Therefore EVERY transaction emitted on m_axi_* is strictly full-width 64-byte aligned:
//   * Read bridge (gmem0 + gmem1): converts each 128-bit narrow INCR burst into one full-width
//     64-byte-aligned INCR burst (ARSIZE=3'd6) into a 32-line (2 KiB) buffer, then slices out
//     each 128-bit beat back to the HLS kernel.
//   * Write bridge (gmem1): coalesces consecutive narrow beats within each 64-byte line into one
//     full-width 64-byte-aligned masked write (AWSIZE=3'd6, AWLEN=8'd0) and emits a single B
//     response to the HLS kernel when the burst's WLAST completes.
//
// Register map (byte offsets relative to this wrapper's base; on F2 CL base is 0x1000):
//   0x000..0x0FF : passthrough to gemv_w4a8_kernel s_axi_control (see control_s_axi.v)
//   0x100 ID   (RO): 32'h4C4C_4D38 ("LLM8")
//   0x104 PERF (RO): cycle count from ap_start write until interrupt (ap_done) rising edge
//   0x108 DBG  (RO): {16'b0, wr_state[3:0], rd_err_cnt[3:0], r1_state[3:0], r0_state[3:0]}
module llm_hls_f2_wrapper (
    input  logic         clk,
    input  logic         rst_n,

    // AXI4-Lite slave (from OCL BAR0)
    input  logic [11:0]  s_axil_awaddr,
    input  logic         s_axil_awvalid,
    output logic         s_axil_awready,
    input  logic [31:0]  s_axil_wdata,
    input  logic [3:0]   s_axil_wstrb,
    input  logic         s_axil_wvalid,
    output logic         s_axil_wready,
    output logic [1:0]   s_axil_bresp,
    output logic         s_axil_bvalid,
    input  logic         s_axil_bready,
    input  logic [11:0]  s_axil_araddr,
    input  logic         s_axil_arvalid,
    output logic         s_axil_arready,
    output logic [31:0]  s_axil_rdata,
    output logic [1:0]   s_axil_rresp,
    output logic         s_axil_rvalid,
    input  logic         s_axil_rready,

    // 512-bit AXI4 master (full-width 64B-aligned only; SUPPORTS_NARROW_BURST=0)
    output logic [15:0]  m_axi_awid,
    output logic [63:0]  m_axi_awaddr,
    output logic [7:0]   m_axi_awlen,
    output logic [2:0]   m_axi_awsize,
    output logic [1:0]   m_axi_awburst,
    output logic         m_axi_awvalid,
    input  logic         m_axi_awready,
    output logic [511:0] m_axi_wdata,
    output logic [63:0]  m_axi_wstrb,
    output logic         m_axi_wlast,
    output logic         m_axi_wvalid,
    input  logic         m_axi_wready,
    input  logic [15:0]  m_axi_bid,
    input  logic [1:0]   m_axi_bresp,
    input  logic         m_axi_bvalid,
    output logic         m_axi_bready,
    output logic [15:0]  m_axi_arid,
    output logic [63:0]  m_axi_araddr,
    output logic [7:0]   m_axi_arlen,
    output logic [2:0]   m_axi_arsize,
    output logic [1:0]   m_axi_arburst,
    output logic         m_axi_arvalid,
    input  logic         m_axi_arready,
    input  logic [15:0]  m_axi_rid,
    input  logic [511:0] m_axi_rdata,
    input  logic [1:0]   m_axi_rresp,
    input  logic         m_axi_rlast,
    input  logic         m_axi_rvalid,
    output logic         m_axi_rready
);
    // ================================================================== kernel signals
    logic         k_awvalid, k_awready, k_wvalid, k_wready, k_bvalid, k_bready;
    logic [6:0]   k_awaddr, k_araddr;
    logic [31:0]  k_wdata, k_rdata;
    logic [3:0]   k_wstrb;
    logic [1:0]   k_bresp, k_rresp;
    logic         k_arvalid, k_arready, k_rvalid, k_rready;
    logic         k_interrupt, k_interrupt_q;

    // gmem0 (128-bit RO weights)
    logic         g0_awvalid, g0_wvalid, g0_wlast, g0_arvalid, g0_arready, g0_rvalid, g0_rready, g0_rlast;
    logic [63:0]  g0_awaddr, g0_araddr;
    logic [0:0]   g0_awid, g0_wid, g0_arid;
    logic [7:0]   g0_awlen, g0_arlen;
    logic [2:0]   g0_awsize, g0_arsize;
    logic [1:0]   g0_awburst, g0_arburst, g0_awlock, g0_arlock;
    logic [3:0]   g0_awcache, g0_arcache, g0_awqos, g0_arqos, g0_awregion, g0_arregion;
    logic [2:0]   g0_awprot, g0_arprot;
    logic [0:0]   g0_awuser, g0_wuser, g0_aruser;
    logic [127:0] g0_wdata, g0_rdata;
    logic [15:0]  g0_wstrb;
    logic         g0_bready;

    // gmem1 (128-bit RW activations + results)
    logic         g1_awvalid, g1_awready, g1_wvalid, g1_wready, g1_wlast, g1_bvalid, g1_bready;
    logic         g1_arvalid, g1_arready, g1_rvalid, g1_rready, g1_rlast;
    logic [63:0]  g1_awaddr, g1_araddr;
    logic [0:0]   g1_awid, g1_wid, g1_arid;
    logic [7:0]   g1_awlen, g1_arlen;
    logic [2:0]   g1_awsize, g1_arsize;
    logic [1:0]   g1_awburst, g1_arburst, g1_awlock, g1_arlock, g1_bresp;
    logic [3:0]   g1_awcache, g1_arcache, g1_awqos, g1_arqos, g1_awregion, g1_arregion;
    logic [2:0]   g1_awprot, g1_arprot;
    logic [0:0]   g1_awuser, g1_wuser, g1_aruser;
    logic [127:0] g1_wdata, g1_rdata;
    logic [15:0]  g1_wstrb;

    gemv_w4a8_kernel u_kernel (
        .ap_clk               (clk),
        .ap_rst_n             (rst_n),
        .s_axi_control_AWVALID(k_awvalid),
        .s_axi_control_AWREADY(k_awready),
        .s_axi_control_AWADDR (k_awaddr),
        .s_axi_control_WVALID (k_wvalid),
        .s_axi_control_WREADY (k_wready),
        .s_axi_control_WDATA  (k_wdata),
        .s_axi_control_WSTRB  (k_wstrb),
        .s_axi_control_ARVALID(k_arvalid),
        .s_axi_control_ARREADY(k_arready),
        .s_axi_control_ARADDR (k_araddr),
        .s_axi_control_RVALID (k_rvalid),
        .s_axi_control_RREADY (k_rready),
        .s_axi_control_RDATA  (k_rdata),
        .s_axi_control_RRESP  (k_rresp),
        .s_axi_control_BVALID (k_bvalid),
        .s_axi_control_BREADY (k_bready),
        .s_axi_control_BRESP  (k_bresp),
        .interrupt            (k_interrupt),

        .m_axi_gmem0_AWVALID  (g0_awvalid),
        .m_axi_gmem0_AWREADY  (1'b0),
        .m_axi_gmem0_AWADDR   (g0_awaddr),
        .m_axi_gmem0_AWID     (g0_awid),
        .m_axi_gmem0_AWLEN    (g0_awlen),
        .m_axi_gmem0_AWSIZE   (g0_awsize),
        .m_axi_gmem0_AWBURST  (g0_awburst),
        .m_axi_gmem0_AWLOCK   (g0_awlock),
        .m_axi_gmem0_AWCACHE  (g0_awcache),
        .m_axi_gmem0_AWPROT   (g0_awprot),
        .m_axi_gmem0_AWQOS    (g0_awqos),
        .m_axi_gmem0_AWREGION (g0_awregion),
        .m_axi_gmem0_AWUSER   (g0_awuser),
        .m_axi_gmem0_WVALID   (g0_wvalid),
        .m_axi_gmem0_WREADY   (1'b0),
        .m_axi_gmem0_WDATA    (g0_wdata),
        .m_axi_gmem0_WSTRB    (g0_wstrb),
        .m_axi_gmem0_WLAST    (g0_wlast),
        .m_axi_gmem0_WID      (g0_wid),
        .m_axi_gmem0_WUSER    (g0_wuser),
        .m_axi_gmem0_ARVALID  (g0_arvalid),
        .m_axi_gmem0_ARREADY  (g0_arready),
        .m_axi_gmem0_ARADDR   (g0_araddr),
        .m_axi_gmem0_ARID     (g0_arid),
        .m_axi_gmem0_ARLEN    (g0_arlen),
        .m_axi_gmem0_ARSIZE   (g0_arsize),
        .m_axi_gmem0_ARBURST  (g0_arburst),
        .m_axi_gmem0_ARLOCK   (g0_arlock),
        .m_axi_gmem0_ARCACHE  (g0_arcache),
        .m_axi_gmem0_ARPROT   (g0_arprot),
        .m_axi_gmem0_ARQOS    (g0_arqos),
        .m_axi_gmem0_ARREGION (g0_arregion),
        .m_axi_gmem0_ARUSER   (g0_aruser),
        .m_axi_gmem0_RVALID   (g0_rvalid),
        .m_axi_gmem0_RREADY   (g0_rready),
        .m_axi_gmem0_RDATA    (g0_rdata),
        .m_axi_gmem0_RLAST    (g0_rlast),
        .m_axi_gmem0_RID      (1'b0),
        .m_axi_gmem0_RUSER    (1'b0),
        .m_axi_gmem0_RRESP    (2'b00),
        .m_axi_gmem0_BVALID   (1'b0),
        .m_axi_gmem0_BREADY   (g0_bready),
        .m_axi_gmem0_BRESP    (2'b00),
        .m_axi_gmem0_BID      (1'b0),
        .m_axi_gmem0_BUSER    (1'b0),

        .m_axi_gmem1_AWVALID  (g1_awvalid),
        .m_axi_gmem1_AWREADY  (g1_awready),
        .m_axi_gmem1_AWADDR   (g1_awaddr),
        .m_axi_gmem1_AWID     (g1_awid),
        .m_axi_gmem1_AWLEN    (g1_awlen),
        .m_axi_gmem1_AWSIZE   (g1_awsize),
        .m_axi_gmem1_AWBURST  (g1_awburst),
        .m_axi_gmem1_AWLOCK   (g1_awlock),
        .m_axi_gmem1_AWCACHE  (g1_awcache),
        .m_axi_gmem1_AWPROT   (g1_awprot),
        .m_axi_gmem1_AWQOS    (g1_awqos),
        .m_axi_gmem1_AWREGION (g1_awregion),
        .m_axi_gmem1_AWUSER   (g1_awuser),
        .m_axi_gmem1_WVALID   (g1_wvalid),
        .m_axi_gmem1_WREADY   (g1_wready),
        .m_axi_gmem1_WDATA    (g1_wdata),
        .m_axi_gmem1_WSTRB    (g1_wstrb),
        .m_axi_gmem1_WLAST    (g1_wlast),
        .m_axi_gmem1_WID      (g1_wid),
        .m_axi_gmem1_WUSER    (g1_wuser),
        .m_axi_gmem1_ARVALID  (g1_arvalid),
        .m_axi_gmem1_ARREADY  (g1_arready),
        .m_axi_gmem1_ARADDR   (g1_araddr),
        .m_axi_gmem1_ARID     (g1_arid),
        .m_axi_gmem1_ARLEN    (g1_arlen),
        .m_axi_gmem1_ARSIZE   (g1_arsize),
        .m_axi_gmem1_ARBURST  (g1_arburst),
        .m_axi_gmem1_ARLOCK   (g1_arlock),
        .m_axi_gmem1_ARCACHE  (g1_arcache),
        .m_axi_gmem1_ARPROT   (g1_arprot),
        .m_axi_gmem1_ARQOS    (g1_arqos),
        .m_axi_gmem1_ARREGION (g1_arregion),
        .m_axi_gmem1_ARUSER   (g1_aruser),
        .m_axi_gmem1_RVALID   (g1_rvalid),
        .m_axi_gmem1_RREADY   (g1_rready),
        .m_axi_gmem1_RDATA    (g1_rdata),
        .m_axi_gmem1_RLAST    (g1_rlast),
        .m_axi_gmem1_RID      (1'b0),
        .m_axi_gmem1_RUSER    (1'b0),
        .m_axi_gmem1_RRESP    (2'b00),
        .m_axi_gmem1_BVALID   (g1_bvalid),
        .m_axi_gmem1_BREADY   (g1_bready),
        .m_axi_gmem1_BRESP    (g1_bresp),
        .m_axi_gmem1_BID      (1'b0),
        .m_axi_gmem1_BUSER    (1'b0)
    );

    // ================================================================== AXI4-Lite 1->2 + perf
    logic        wr_aw_got, wr_w_got, wr_local_bvalid;
    logic [11:0] wr_addr_q;
    logic [31:0] wr_data_q;
    logic [3:0]  wr_strb_q;
    logic        wr_k_aw_sent, wr_k_w_sent, wr_k_wait_b;

    logic        perf_busy;
    logic [31:0] perf_cycles;
    logic [3:0]  rd_err_cnt;

    logic        rd_local_rvalid, rd_k_active;
    logic [31:0] rd_local_rdata;

    typedef enum logic [2:0] {
        WR_IDLE, WR_DATA, WR_AW, WR_W, WR_B, WR_SEND_B
    } wr_state_t;
    wr_state_t wr_state;

    typedef enum logic [1:0] {
        RD_IDLE, RD_AR, RD_FILL, RD_DRAIN
    } rd_state_t;
    rd_state_t r0_state, r1_state;

    assign s_axil_awready = (!wr_aw_got && !wr_local_bvalid && !wr_k_wait_b);
    assign s_axil_wready  = (!wr_w_got  && !wr_local_bvalid && !wr_k_wait_b);

    wire wr_ready_pair = wr_aw_got && wr_w_got;
    wire wr_to_kernel  = wr_ready_pair && !wr_addr_q[8];
    assign k_awvalid   = wr_to_kernel && !wr_k_aw_sent;
    assign k_wvalid    = wr_to_kernel && !wr_k_w_sent;
    assign k_awaddr    = wr_addr_q[6:0];
    assign k_wdata     = wr_data_q;
    assign k_wstrb     = wr_strb_q;
    assign k_bready    = wr_k_wait_b && s_axil_bready;

    assign s_axil_bvalid = wr_local_bvalid || (wr_k_wait_b && k_bvalid);
    assign s_axil_bresp  = wr_local_bvalid ? 2'b00 : k_bresp;

    wire rd_idle     = !rd_local_rvalid && !rd_k_active;
    wire ar_is_local = s_axil_araddr[8];
    assign s_axil_arready = rd_idle && (ar_is_local ? 1'b1 : k_arready);
    assign k_arvalid      = rd_idle && s_axil_arvalid && !ar_is_local;
    assign k_araddr       = s_axil_araddr[6:0];
    assign k_rready       = rd_k_active && s_axil_rready;

    assign s_axil_rvalid = rd_local_rvalid || (rd_k_active && k_rvalid);
    assign s_axil_rdata  = rd_local_rvalid ? rd_local_rdata : k_rdata;
    assign s_axil_rresp  = rd_local_rvalid ? 2'b00 : k_rresp;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            wr_aw_got       <= 1'b0;
            wr_w_got        <= 1'b0;
            wr_addr_q       <= 12'd0;
            wr_data_q       <= 32'd0;
            wr_strb_q       <= 4'hF;
            wr_k_aw_sent    <= 1'b0;
            wr_k_w_sent     <= 1'b0;
            wr_k_wait_b     <= 1'b0;
            wr_local_bvalid <= 1'b0;
            rd_local_rvalid <= 1'b0;
            rd_local_rdata  <= 32'd0;
            rd_k_active     <= 1'b0;
            k_interrupt_q   <= 1'b0;
            perf_busy       <= 1'b0;
            perf_cycles     <= 32'd0;
            rd_err_cnt      <= 4'd0;
        end else begin
            k_interrupt_q <= k_interrupt;
            if (perf_busy) perf_cycles <= perf_cycles + 32'd1;
            if (k_interrupt && !k_interrupt_q) perf_busy <= 1'b0;

            if (m_axi_rvalid && m_axi_rready && (m_axi_rresp != 2'b00)) begin
                if (rd_err_cnt != 4'hF) rd_err_cnt <= rd_err_cnt + 4'd1;
            end

            if (s_axil_awvalid && s_axil_awready) begin
                wr_aw_got <= 1'b1;
                wr_addr_q <= s_axil_awaddr;
            end
            if (s_axil_wvalid && s_axil_wready) begin
                wr_w_got  <= 1'b1;
                wr_data_q <= s_axil_wdata;
                wr_strb_q <= s_axil_wstrb;
            end
            if (wr_ready_pair) begin
                if (wr_addr_q[8]) begin
                    wr_aw_got       <= 1'b0;
                    wr_w_got        <= 1'b0;
                    wr_local_bvalid <= 1'b1;
                end else begin
                    if (k_awvalid && k_awready) wr_k_aw_sent <= 1'b1;
                    if (k_wvalid  && k_wready)  wr_k_w_sent  <= 1'b1;
                    if ((wr_k_aw_sent || (k_awvalid && k_awready)) &&
                        (wr_k_w_sent  || (k_wvalid  && k_wready))) begin
                        wr_aw_got    <= 1'b0;
                        wr_w_got     <= 1'b0;
                        wr_k_aw_sent <= 1'b0;
                        wr_k_w_sent  <= 1'b0;
                        wr_k_wait_b  <= 1'b1;
                        if (wr_addr_q[6:0] == 7'h00 && wr_data_q[0]) begin
                            perf_busy   <= 1'b1;
                            perf_cycles <= 32'd0;
                        end
                    end
                end
            end
            if (wr_local_bvalid && s_axil_bready) wr_local_bvalid <= 1'b0;
            if (wr_k_wait_b && k_bvalid && s_axil_bready) wr_k_wait_b <= 1'b0;

            if (rd_idle && s_axil_arvalid && s_axil_arready) begin
                if (ar_is_local) begin
                    rd_local_rvalid <= 1'b1;
                    case (s_axil_araddr[7:0])
                        8'h00:   rd_local_rdata <= 32'h4C4C_4D38; // "LLM8"
                        8'h04:   rd_local_rdata <= perf_cycles;
                        8'h08:   rd_local_rdata <= {16'b0, 1'b0, wr_state, rd_err_cnt, 2'b0, r1_state, 2'b0, r0_state};
                        default: rd_local_rdata <= 32'd0;
                    endcase
                end else begin
                    rd_k_active <= 1'b1;
                end
            end
            if (rd_local_rvalid && s_axil_rready) rd_local_rvalid <= 1'b0;
            if (rd_k_active && k_rvalid && s_axil_rready) rd_k_active <= 1'b0;
        end
    end

    // ================================================================== full-width 64B write bridge (gmem1)
    // Coalesces consecutive narrow beats inside the same 64-byte line into one 64B-aligned write
    // (AWSIZE=3'd6, AWLEN=8'd0) with byte-masked WSTRB.
    logic [63:0]  wr_addr, wr_line_base, wr_step;
    logic [511:0] wr_line_data;
    logic [63:0]  wr_line_strb;
    logic         wr_line_last;
    logic [1:0]   wr_bresp_q;

    wire [63:0]   wr_next_addr = wr_addr + wr_step;
    wire          wr_crosses_line = (wr_next_addr[63:6] != wr_addr[63:6]);

    assign g1_awready    = (wr_state == WR_IDLE);
    assign g1_wready     = (wr_state == WR_DATA);
    assign m_axi_awid    = 16'h0001;
    assign m_axi_awaddr  = {wr_line_base[63:6], 6'b0};
    assign m_axi_awlen   = 8'd0;
    assign m_axi_awsize  = 3'd6;
    assign m_axi_awburst = 2'b01;
    assign m_axi_awvalid = (wr_state == WR_AW);
    assign m_axi_wdata   = wr_line_data;
    assign m_axi_wstrb   = wr_line_strb;
    assign m_axi_wlast   = 1'b1;
    assign m_axi_wvalid  = (wr_state == WR_W);
    assign m_axi_bready  = (wr_state == WR_B);
    assign g1_bvalid     = (wr_state == WR_SEND_B);
    assign g1_bresp      = wr_bresp_q;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            wr_state     <= WR_IDLE;
            wr_addr      <= 64'd0;
            wr_line_base <= 64'd0;
            wr_step      <= 64'd0;
            wr_line_data <= 512'd0;
            wr_line_strb <= 64'd0;
            wr_line_last <= 1'b0;
            wr_bresp_q   <= 2'b00;
        end else begin
            case (wr_state)
                WR_IDLE: begin
                    if (g1_awvalid) begin
                        wr_addr      <= g1_awaddr;
                        wr_line_base <= {g1_awaddr[63:6], 6'b0};
                        wr_step      <= 64'd1 << g1_awsize;
                        wr_line_data <= 512'd0;
                        wr_line_strb <= 64'd0;
                        wr_line_last <= 1'b0;
                        wr_bresp_q   <= 2'b00;
                        wr_state     <= WR_DATA;
                    end
                end
                WR_DATA: begin
                    if (g1_wvalid) begin
                        for (int b = 0; b < 16; b++) begin
                            if (g1_wstrb[b]) begin
                                wr_line_data[(int'(wr_addr[5:4]) * 16 + b) * 8 +: 8] <= g1_wdata[8*b +: 8];
                                wr_line_strb[int'(wr_addr[5:4]) * 16 + b]            <= 1'b1;
                            end
                        end
                        wr_addr      <= wr_next_addr;
                        wr_line_last <= g1_wlast;
                        if (g1_wlast || wr_crosses_line) begin
                            wr_state <= WR_AW;
                        end
                    end
                end
                WR_AW: begin
                    if (m_axi_awready) wr_state <= WR_W;
                end
                WR_W: begin
                    if (m_axi_wready) wr_state <= WR_B;
                end
                WR_B: begin
                    if (m_axi_bvalid) begin
                        if (m_axi_bresp != 2'b00) wr_bresp_q <= m_axi_bresp;
                        if (wr_line_last) begin
                            wr_state <= WR_SEND_B;
                        end else begin
                            wr_line_base <= {wr_addr[63:6], 6'b0};
                            wr_line_data <= 512'd0;
                            wr_line_strb <= 64'd0;
                            wr_state     <= WR_DATA;
                        end
                    end
                end
                WR_SEND_B: begin
                    if (g1_bready) wr_state <= WR_IDLE;
                end
                default: wr_state <= WR_IDLE;
            endcase
        end
    end

    // ================================================================== full-width 64B bursting read bridges
    // Each channel (g0, g1) converts a narrow 128b INCR burst (<= 1 KiB, max 17x 64B lines)
    // into a single full-width 64B-aligned INCR burst (ARSIZE=3'd6) into a 32-line buffer,
    // then drains each 128b beat back to the HLS kernel.
    localparam int RBUF_LINES = 32;
    logic [511:0] r0_buf [RBUF_LINES];
    logic [511:0] r1_buf [RBUF_LINES];

    logic [63:0] r0_base_addr, r0_cur_addr, r0_step;
    logic [7:0]  r0_beats_left, r0_arlen_m1;
    logic [4:0]  r0_fill_idx;

    logic [63:0] r1_base_addr, r1_cur_addr, r1_step;
    logic [7:0]  r1_beats_left, r1_arlen_m1;
    logic [4:0]  r1_fill_idx;

    logic        ar_rr_pref;

    wire [63:0] r0_end_addr = g0_araddr + ({56'd0, g0_arlen} << g0_arsize);
    wire [63:0] r1_end_addr = g1_araddr + ({56'd0, g1_arlen} << g1_arsize);

    wire r0_ar_req = (r0_state == RD_AR);
    wire r1_ar_req = (r1_state == RD_AR);
    wire ar_sel_g1 = r1_ar_req && (!r0_ar_req || ar_rr_pref);

    assign m_axi_arvalid = r0_ar_req || r1_ar_req;
    assign m_axi_arid    = ar_sel_g1 ? 16'h0001 : 16'h0000;
    assign m_axi_araddr  = ar_sel_g1 ? {r1_base_addr[63:6], 6'b0} : {r0_base_addr[63:6], 6'b0};
    assign m_axi_arlen   = ar_sel_g1 ? r1_arlen_m1 : r0_arlen_m1;
    assign m_axi_arsize  = 3'd6;
    assign m_axi_arburst = 2'b01;

    assign g0_arready = (r0_state == RD_IDLE);
    assign g1_arready = (r1_state == RD_IDLE);

    // Accept R beats immediately into the matching channel's line buffer
    wire r_to_g1 = m_axi_rid[0];
    assign m_axi_rready = r_to_g1 ? (r1_state == RD_FILL) : (r0_state == RD_FILL);

    wire [4:0]   r0_line_idx = 5'(r0_cur_addr[63:6] - r0_base_addr[63:6]);
    wire [4:0]   r1_line_idx = 5'(r1_cur_addr[63:6] - r1_base_addr[63:6]);
    wire [511:0] r0_line     = r0_buf[r0_line_idx];
    wire [511:0] r1_line     = r1_buf[r1_line_idx];

    always_comb begin
        case (r0_cur_addr[5:4])
            2'd0: g0_rdata = r0_line[127:0];
            2'd1: g0_rdata = r0_line[255:128];
            2'd2: g0_rdata = r0_line[383:256];
            2'd3: g0_rdata = r0_line[511:384];
        endcase
        case (r1_cur_addr[5:4])
            2'd0: g1_rdata = r1_line[127:0];
            2'd1: g1_rdata = r1_line[255:128];
            2'd2: g1_rdata = r1_line[383:256];
            2'd3: g1_rdata = r1_line[511:384];
        endcase
    end

    assign g0_rvalid = (r0_state == RD_DRAIN);
    assign g0_rlast  = (r0_beats_left == 8'd0);
    assign g1_rvalid = (r1_state == RD_DRAIN);
    assign g1_rlast  = (r1_beats_left == 8'd0);

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            r0_state      <= RD_IDLE;
            r0_base_addr  <= 64'd0;
            r0_cur_addr   <= 64'd0;
            r0_step       <= 64'd0;
            r0_beats_left <= 8'd0;
            r0_arlen_m1   <= 8'd0;
            r0_fill_idx   <= 5'd0;
            r1_state      <= RD_IDLE;
            r1_base_addr  <= 64'd0;
            r1_cur_addr   <= 64'd0;
            r1_step       <= 64'd0;
            r1_beats_left <= 8'd0;
            r1_arlen_m1   <= 8'd0;
            r1_fill_idx   <= 5'd0;
            ar_rr_pref    <= 1'b0;
        end else begin
            if (m_axi_arvalid && m_axi_arready) ar_rr_pref <= !ar_sel_g1;

            // Channel 0 (gmem0)
            case (r0_state)
                RD_IDLE: begin
                    if (g0_arvalid) begin
                        r0_base_addr  <= g0_araddr;
                        r0_cur_addr   <= g0_araddr;
                        r0_step       <= 64'd1 << g0_arsize;
                        r0_beats_left <= g0_arlen;
                        r0_arlen_m1   <= 8'(r0_end_addr[63:6] - g0_araddr[63:6]);
                        r0_fill_idx   <= 5'd0;
                        r0_state      <= RD_AR;
                    end
                end
                RD_AR: begin
                    if (m_axi_arready && !ar_sel_g1) r0_state <= RD_FILL;
                end
                RD_FILL: begin
                    if (m_axi_rvalid && !r_to_g1) begin
                        r0_buf[r0_fill_idx] <= m_axi_rdata;
                        r0_fill_idx         <= r0_fill_idx + 5'd1;
                        if (m_axi_rlast) r0_state <= RD_DRAIN;
                    end
                end
                RD_DRAIN: begin
                    if (g0_rready) begin
                        if (r0_beats_left == 8'd0) begin
                            r0_state <= RD_IDLE;
                        end else begin
                            r0_cur_addr   <= r0_cur_addr + r0_step;
                            r0_beats_left <= r0_beats_left - 8'd1;
                        end
                    end
                end
                default: r0_state <= RD_IDLE;
            endcase

            // Channel 1 (gmem1)
            case (r1_state)
                RD_IDLE: begin
                    if (g1_arvalid) begin
                        r1_base_addr  <= g1_araddr;
                        r1_cur_addr   <= g1_araddr;
                        r1_step       <= 64'd1 << g1_arsize;
                        r1_beats_left <= g1_arlen;
                        r1_arlen_m1   <= 8'(r1_end_addr[63:6] - g1_araddr[63:6]);
                        r1_fill_idx   <= 5'd0;
                        r1_state      <= RD_AR;
                    end
                end
                RD_AR: begin
                    if (m_axi_arready && ar_sel_g1) r1_state <= RD_FILL;
                end
                RD_FILL: begin
                    if (m_axi_rvalid && r_to_g1) begin
                        r1_buf[r1_fill_idx] <= m_axi_rdata;
                        r1_fill_idx         <= r1_fill_idx + 5'd1;
                        if (m_axi_rlast) r1_state <= RD_DRAIN;
                    end
                end
                RD_DRAIN: begin
                    if (g1_rready) begin
                        if (r1_beats_left == 8'd0) begin
                            r1_state <= RD_IDLE;
                        end else begin
                            r1_cur_addr   <= r1_cur_addr + r1_step;
                            r1_beats_left <= r1_beats_left - 8'd1;
                        end
                    end
                end
                default: r1_state <= RD_IDLE;
            endcase
        end
    end

    // Explicit unused sink
    logic unused_ok;
    assign unused_ok = ^{
        m_axi_bid, m_axi_rid[15:1],
        s_axil_awaddr[11:9], s_axil_araddr[11:9],
        g0_awvalid, g0_wvalid, g0_wlast, g0_awaddr, g0_awid, g0_wid, g0_awlen, g0_awsize,
        g0_awburst, g0_awlock, g0_awcache, g0_awprot, g0_awqos, g0_awregion, g0_awuser,
        g0_wdata, g0_wstrb, g0_wuser, g0_bready, g0_arid, g0_arburst, g0_arlock,
        g0_arcache, g0_arprot, g0_arqos, g0_arregion, g0_aruser,
        g1_awid, g1_wid, g1_awburst, g1_awlock, g1_awcache, g1_awprot, g1_awqos,
        g1_awregion, g1_awuser, g1_wuser, g1_arid, g1_arburst, g1_arlock, g1_arcache,
        g1_arprot, g1_arqos, g1_arregion, g1_aruser
    };
endmodule
