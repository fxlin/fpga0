// Bridgeless AWS F2 wrapper for Lab 7's 4x row-parallel native 512-bit kernel
// (gemv_w4a8_kernel_4x_rtl).
//
// Because the kernel natively speaks full-width 64-byte-aligned 512-bit AXI4 (AxSIZE=3'd6,
// AxADDR[5:0]==0), it satisfies AWS cl_axi_sc_2x2's SUPPORTS_NARROW_BURST=0 constraint directly:
//   * ZERO width conversion (no 128b -> 512b read line buffers, no write-coalescing FSM)
//   * Direct 512-bit AW/W/B passthrough from gmem1 -> m_axi_*
//   * Stateless 2-to-1 AR/R mux combining gmem0 (ARID=0) and gmem1 (ARID=1) onto cl_axi_mstr_bus
//
// Same top-level port list as llm_hls_f2_wrapper so cl_dram_hbm_dma connects identically.
// Register map (OCL BAR0 CL base 0x1000):
//   0x000..0x0FF : passthrough to gemv_w4a8_kernel_4x_rtl s_axi_control
//   0x100 ID   (RO): 32'h4C4C_4D34 ("LLM4")
//   0x104 PERF (RO): cycle count from ap_start write until interrupt (ap_done) rising edge
//   0x108 DBG  (RO): {28'd0, axi_err_cnt[3:0]}
module llm_f2_512_wrapper (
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

    // 512-bit AXI4 master (native full-width 64B-aligned passthrough to cl_axi_sc_2x2)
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

    // gmem0 (512-bit RO weights)
    logic         g0_awvalid, g0_wvalid, g0_wlast, g0_arvalid, g0_arready, g0_rvalid, g0_rready, g0_rlast;
    logic [63:0]  g0_awaddr, g0_araddr;
    logic [0:0]   g0_awid, g0_arid;
    logic [7:0]   g0_awlen, g0_arlen;
    logic [2:0]   g0_awsize, g0_arsize;
    logic [1:0]   g0_awburst, g0_arburst, g0_awlock, g0_arlock;
    logic [3:0]   g0_awcache, g0_arcache, g0_awqos, g0_arqos, g0_awregion, g0_arregion;
    logic [2:0]   g0_awprot, g0_arprot;
    logic [511:0] g0_wdata, g0_rdata;
    logic [63:0]  g0_wstrb;
    logic         g0_bready;

    // gmem1 (512-bit RW activations + results)
    logic         g1_awvalid, g1_wvalid, g1_wlast, g1_bready;
    logic         g1_arvalid, g1_arready, g1_rvalid, g1_rready, g1_rlast;
    logic [63:0]  g1_awaddr, g1_araddr;
    logic [0:0]   g1_awid, g1_arid;
    logic [7:0]   g1_awlen, g1_arlen;
    logic [2:0]   g1_awsize, g1_arsize;
    logic [1:0]   g1_awburst, g1_arburst, g1_awlock, g1_arlock;
    logic [3:0]   g1_awcache, g1_arcache, g1_awqos, g1_arqos, g1_awregion, g1_arregion;
    logic [2:0]   g1_awprot, g1_arprot;
    logic [511:0] g1_wdata, g1_rdata;
    logic [63:0]  g1_wstrb;

    gemv_w4a8_kernel_4x_rtl u_kernel (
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
        .m_axi_gmem0_WVALID   (g0_wvalid),
        .m_axi_gmem0_WREADY   (1'b0),
        .m_axi_gmem0_WDATA    (g0_wdata),
        .m_axi_gmem0_WSTRB    (g0_wstrb),
        .m_axi_gmem0_WLAST    (g0_wlast),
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
        .m_axi_gmem0_RVALID   (g0_rvalid),
        .m_axi_gmem0_RREADY   (g0_rready),
        .m_axi_gmem0_RDATA    (g0_rdata),
        .m_axi_gmem0_RLAST    (g0_rlast),
        .m_axi_gmem0_RID      (1'b0),
        .m_axi_gmem0_RRESP    (m_axi_rresp),
        .m_axi_gmem0_BVALID   (1'b0),
        .m_axi_gmem0_BREADY   (g0_bready),
        .m_axi_gmem0_BRESP    (2'b00),
        .m_axi_gmem0_BID      (1'b0),

        .m_axi_gmem1_AWVALID  (g1_awvalid),
        .m_axi_gmem1_AWREADY  (m_axi_awready),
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
        .m_axi_gmem1_WVALID   (g1_wvalid),
        .m_axi_gmem1_WREADY   (m_axi_wready),
        .m_axi_gmem1_WDATA    (g1_wdata),
        .m_axi_gmem1_WSTRB    (g1_wstrb),
        .m_axi_gmem1_WLAST    (g1_wlast),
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
        .m_axi_gmem1_RVALID   (g1_rvalid),
        .m_axi_gmem1_RREADY   (g1_rready),
        .m_axi_gmem1_RDATA    (g1_rdata),
        .m_axi_gmem1_RLAST    (g1_rlast),
        .m_axi_gmem1_RID      (1'b0),
        .m_axi_gmem1_RRESP    (m_axi_rresp),
        .m_axi_gmem1_BVALID   (m_axi_bvalid),
        .m_axi_gmem1_BREADY   (g1_bready),
        .m_axi_gmem1_BRESP    (m_axi_bresp),
        .m_axi_gmem1_BID      (1'b0)
    );

    // ================================================================== Direct 512-bit AXI4 wires
    // Write path: 0-cycle direct passthrough (gmem1 -> m_axi)
    assign m_axi_awid    = 16'h0001;
    assign m_axi_awaddr  = g1_awaddr;
    assign m_axi_awlen   = g1_awlen;
    assign m_axi_awsize  = g1_awsize;
    assign m_axi_awburst = g1_awburst;
    assign m_axi_awvalid = g1_awvalid;
    assign m_axi_wdata   = g1_wdata;
    assign m_axi_wstrb   = g1_wstrb;
    assign m_axi_wlast   = g1_wlast;
    assign m_axi_wvalid  = g1_wvalid;
    assign m_axi_bready  = g1_bready;

    // Read path: stateless 2-to-1 AR/R mux (ARID=0 -> gmem0 weights, ARID=1 -> gmem1 acts)
    logic ar_rr_pref, ar_lock_q, ar_lock_g1_q;
    wire  ar_sel_g1 = ar_lock_q ? ar_lock_g1_q : (g1_arvalid && (!g0_arvalid || ar_rr_pref));

    assign m_axi_arvalid = g0_arvalid || g1_arvalid;
    assign m_axi_arid    = ar_sel_g1 ? 16'h0001 : 16'h0000;
    assign m_axi_araddr  = ar_sel_g1 ? g1_araddr  : g0_araddr;
    assign m_axi_arlen   = ar_sel_g1 ? g1_arlen   : g0_arlen;
    assign m_axi_arsize  = ar_sel_g1 ? g1_arsize  : g0_arsize;
    assign m_axi_arburst = ar_sel_g1 ? g1_arburst : g0_arburst;
    assign g0_arready    = !ar_sel_g1 && m_axi_arready;
    assign g1_arready    =  ar_sel_g1 && m_axi_arready;

    wire   r_to_g1       = m_axi_rid[0];
    assign g0_rvalid     = m_axi_rvalid && !r_to_g1;
    assign g1_rvalid     = m_axi_rvalid &&  r_to_g1;
    assign g0_rdata      = m_axi_rdata;
    assign g1_rdata      = m_axi_rdata;
    assign g0_rlast      = m_axi_rlast;
    assign g1_rlast      = m_axi_rlast;
    assign m_axi_rready  = r_to_g1 ? g1_rready : g0_rready;

    // ================================================================== AXI4-Lite 1->2 + perf CSRs
    logic        wr_aw_got, wr_w_got, wr_local_bvalid;
    logic [11:0] wr_addr_q;
    logic [31:0] wr_data_q;
    logic [3:0]  wr_strb_q;
    logic        wr_k_aw_sent, wr_k_w_sent, wr_k_wait_b;

    logic        perf_busy;
    logic [31:0] perf_cycles;
    logic [3:0]  axi_err_cnt;

    logic        rd_local_rvalid, rd_k_active;
    logic [31:0] rd_local_rdata;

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
            ar_rr_pref      <= 1'b0;
            ar_lock_q       <= 1'b0;
            ar_lock_g1_q    <= 1'b0;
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
            axi_err_cnt     <= 4'd0;
        end else begin
            // AR arbitration lock (AXI4: hold ARID/ARADDR stable until ARREADY)
            if (m_axi_arvalid && !m_axi_arready) begin
                ar_lock_q    <= 1'b1;
                ar_lock_g1_q <= ar_sel_g1;
            end else if (m_axi_arvalid && m_axi_arready) begin
                ar_lock_q  <= 1'b0;
                ar_rr_pref <= !ar_sel_g1;
            end

            k_interrupt_q <= k_interrupt;
            if (perf_busy) perf_cycles <= perf_cycles + 32'd1;
            if (k_interrupt && !k_interrupt_q) perf_busy <= 1'b0;

            if ((m_axi_rvalid && m_axi_rready && (m_axi_rresp != 2'b00)) ||
                (m_axi_bvalid && m_axi_bready && (m_axi_bresp != 2'b00))) begin
                if (axi_err_cnt != 4'hF) axi_err_cnt <= axi_err_cnt + 4'd1;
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
                        8'h00:   rd_local_rdata <= 32'h4C4C_4D34; // "LLM4"
                        8'h04:   rd_local_rdata <= perf_cycles;
                        8'h08:   rd_local_rdata <= {28'd0, axi_err_cnt};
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

    wire unused_ok = &{1'b0,
        m_axi_bid, m_axi_rid[15:1],
        s_axil_awaddr[11:9], s_axil_araddr[11:9], wr_addr_q[11:9], wr_addr_q[7],
        g0_awvalid, g0_wvalid, g0_wlast, g0_awaddr, g0_awid, g0_awlen, g0_awsize,
        g0_awburst, g0_awlock, g0_awcache, g0_awprot, g0_awqos, g0_awregion,
        g0_wdata, g0_wstrb, g0_bready, g0_arid, g0_arlock, g0_arcache, g0_arprot, g0_arqos, g0_arregion,
        g1_awid, g1_awlock, g1_awcache, g1_awprot, g1_awqos, g1_awregion,
        g1_arid, g1_arlock, g1_arcache, g1_arprot, g1_arqos, g1_arregion};
endmodule
