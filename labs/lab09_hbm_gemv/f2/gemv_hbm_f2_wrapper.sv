// Lab 9 AWS EC2 F2 Wrapper for gemv_hbm_core (4-PC 512-bit dense-packed W4A8 GEMV).
//
// Connects directly into AWS's cl_dram_hbm_dma (xdma_shell, 250 MHz clk_main_a0, 16 GiB HBM2):
//   * OCL BAR0 (0x1000..0x1FFF):
//       0x000..0x0FF : passthrough to gemv_hbm_core s_axi_control (0x00..0x80 incl. PERF @ 0x78, INFO @ 0x80)
//       0x100 ID (RO): 32'h4C4C_4D39 ("LLM9")
//   * m_axi_io (512-bit, strictly AxSIZE=6 64B aligned): directly onto cl_axi_mstr_bus ->
//       cl_axi_sc_2x2 -> HBM Port 0 (AXI_15 / PC15 @ 0x11_E000_0000) for act reads + y writes.
//   * m_axi_w[0..3] (4 x 512-bit read-only, strictly ARSIZE=6 64B aligned): directly into
//       cl_hbm_axi4 Ports 1..4 (AXI_14..AXI_11 / PC14..PC11 @ 0x11_C000_0000 .. 0x11_6000_0000)
//       via dedicated 250 MHz 512b AXI4 -> 450 MHz 256b AXI3 converters (zero lateral switch hops!).
module gemv_hbm_f2_wrapper #(
    parameter int C           = 4,
    parameter int R           = 8,
    parameter int P           = 16,
    parameter int MAX_K_BEATS = 512
) (
    input  logic         clk,
    input  logic         rst_n,

    // AXI4-Lite slave (from OCL BAR0 0x1000..0x1FFF)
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

    // 512-bit AXI4 I/O master (onto cl_axi_mstr_bus -> cl_axi_sc_2x2 -> HBM PC15)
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
    output logic         m_axi_rready,

    // 4 x 512-bit read-only weight masters (directly into cl_hbm_axi4 Ports 1..4)
    output logic [C-1:0]        w_arvalid,
    input  logic [C-1:0]        w_arready,
    output logic [C-1:0][63:0]  w_araddr,
    output logic [C-1:0][7:0]   w_arlen,
    output logic [C-1:0][2:0]   w_arsize,
    output logic [C-1:0][1:0]   w_arburst,
    input  logic [C-1:0]        w_rvalid,
    output logic [C-1:0]        w_rready,
    input  logic [C-1:0][511:0] w_rdata,
    input  logic [C-1:0]        w_rlast,
    input  logic [C-1:0][1:0]   w_rresp
);
    // ------------------------------------------------------------------ AXI4-Lite 1->2 (local ID @ 0x100 vs kernel @ 0x000..0x0FF)
    logic        k_awvalid, k_awready, k_wvalid, k_wready, k_bvalid, k_bready;
    logic [7:0]  k_awaddr, k_araddr;
    logic [31:0] k_wdata, k_rdata;
    logic [3:0]  k_wstrb;
    logic [1:0]  k_bresp, k_rresp;
    logic        k_arvalid, k_arready, k_rvalid, k_rready;
    logic        k_interrupt;

    logic        wr_aw_got, wr_w_got, wr_local_bvalid;
    logic [8:0]  wr_addr_q;
    logic [31:0] wr_data_q;
    logic [3:0]  wr_strb_q;
    logic        wr_k_aw_sent, wr_k_w_sent, wr_k_wait_b;

    logic        rd_local_rvalid, rd_k_active;
    logic [31:0] rd_local_rdata;

    assign s_axil_awready = (!wr_aw_got && !wr_local_bvalid && !wr_k_wait_b);
    assign s_axil_wready  = (!wr_w_got  && !wr_local_bvalid && !wr_k_wait_b);

    wire wr_ready_pair = wr_aw_got && wr_w_got;
    wire wr_to_kernel  = wr_ready_pair && !wr_addr_q[8];
    assign k_awvalid   = wr_to_kernel && !wr_k_aw_sent;
    assign k_wvalid    = wr_to_kernel && !wr_k_w_sent;
    assign k_awaddr    = wr_addr_q[7:0];
    assign k_wdata     = wr_data_q;
    assign k_wstrb     = wr_strb_q;
    assign k_bready    = wr_k_wait_b && s_axil_bready;

    assign s_axil_bvalid = wr_local_bvalid || (wr_k_wait_b && k_bvalid);
    assign s_axil_bresp  = wr_local_bvalid ? 2'b00 : k_bresp;

    wire rd_idle     = !rd_local_rvalid && !rd_k_active;
    wire ar_is_local = s_axil_araddr[8];
    assign s_axil_arready = rd_idle && (ar_is_local ? 1'b1 : k_arready);
    assign k_arvalid      = rd_idle && s_axil_arvalid && !ar_is_local;
    assign k_araddr       = s_axil_araddr[7:0];
    assign k_rready       = rd_k_active && s_axil_rready;

    assign s_axil_rvalid = rd_local_rvalid || (rd_k_active && k_rvalid);
    assign s_axil_rdata  = rd_local_rvalid ? rd_local_rdata : k_rdata;
    assign s_axil_rresp  = rd_local_rvalid ? 2'b00 : k_rresp;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            wr_aw_got       <= 1'b0;
            wr_w_got        <= 1'b0;
            wr_addr_q       <= 9'd0;
            wr_data_q       <= 32'd0;
            wr_strb_q       <= 4'hF;
            wr_k_aw_sent    <= 1'b0;
            wr_k_w_sent     <= 1'b0;
            wr_k_wait_b     <= 1'b0;
            wr_local_bvalid <= 1'b0;
            rd_local_rvalid <= 1'b0;
            rd_local_rdata  <= 32'd0;
            rd_k_active     <= 1'b0;
        end else begin
            if (s_axil_awvalid && s_axil_awready) begin
                wr_aw_got <= 1'b1;
                wr_addr_q <= s_axil_awaddr[8:0];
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
                    end
                end
            end
            if (wr_local_bvalid && s_axil_bready) wr_local_bvalid <= 1'b0;
            if (wr_k_wait_b && k_bvalid && s_axil_bready) wr_k_wait_b <= 1'b0;

            if (rd_idle && s_axil_arvalid && s_axil_arready) begin
                if (ar_is_local) begin
                    rd_local_rvalid <= 1'b1;
                    case (s_axil_araddr[7:0])
                        8'h00:   rd_local_rdata <= 32'h4C4C_4D39; // "LLM9"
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

    // ------------------------------------------------------------------ Lab 9 4-PC 512b core
    assign m_axi_awid = 16'h0001;
    assign m_axi_arid = 16'h0000;

    gemv_hbm_core #(
        .C           (C),
        .R           (R),
        .P           (P),
        .MAX_K_BEATS (MAX_K_BEATS)
    ) u_core (
        .ap_clk                (clk),
        .ap_rst_n              (rst_n),
        .s_axi_control_awvalid (k_awvalid),
        .s_axi_control_awready (k_awready),
        .s_axi_control_awaddr  (k_awaddr),
        .s_axi_control_wvalid  (k_wvalid),
        .s_axi_control_wready  (k_wready),
        .s_axi_control_wdata   (k_wdata),
        .s_axi_control_wstrb   (k_wstrb),
        .s_axi_control_arvalid (k_arvalid),
        .s_axi_control_arready (k_arready),
        .s_axi_control_araddr  (k_araddr),
        .s_axi_control_rvalid  (k_rvalid),
        .s_axi_control_rready  (k_rready),
        .s_axi_control_rdata   (k_rdata),
        .s_axi_control_rresp   (k_rresp),
        .s_axi_control_bvalid  (k_bvalid),
        .s_axi_control_bready  (k_bready),
        .s_axi_control_bresp   (k_bresp),
        .interrupt             (k_interrupt),

        .m_axi_io_awvalid      (m_axi_awvalid),
        .m_axi_io_awready      (m_axi_awready),
        .m_axi_io_awaddr       (m_axi_awaddr),
        .m_axi_io_awlen        (m_axi_awlen),
        .m_axi_io_awsize       (m_axi_awsize),
        .m_axi_io_awburst      (m_axi_awburst),
        .m_axi_io_wvalid       (m_axi_wvalid),
        .m_axi_io_wready       (m_axi_wready),
        .m_axi_io_wdata        (m_axi_wdata),
        .m_axi_io_wstrb        (m_axi_wstrb),
        .m_axi_io_wlast        (m_axi_wlast),
        .m_axi_io_bvalid       (m_axi_bvalid),
        .m_axi_io_bready       (m_axi_bready),
        .m_axi_io_arvalid      (m_axi_arvalid),
        .m_axi_io_arready      (m_axi_arready),
        .m_axi_io_araddr       (m_axi_araddr),
        .m_axi_io_arlen        (m_axi_arlen),
        .m_axi_io_arsize       (m_axi_arsize),
        .m_axi_io_arburst      (m_axi_arburst),
        .m_axi_io_rvalid       (m_axi_rvalid),
        .m_axi_io_rready       (m_axi_rready),
        .m_axi_io_rdata        (m_axi_rdata),

        .m_axi_w_arvalid       (w_arvalid),
        .m_axi_w_arready       (w_arready),
        .m_axi_w_araddr        (w_araddr),
        .m_axi_w_arlen         (w_arlen),
        .m_axi_w_arsize        (w_arsize),
        .m_axi_w_arburst       (w_arburst),
        .m_axi_w_rvalid        (w_rvalid),
        .m_axi_w_rready        (w_rready),
        .m_axi_w_rdata         (w_rdata)
    );

    wire _unused_ok = &{1'b0, k_interrupt, m_axi_bid, m_axi_bresp, m_axi_rid, m_axi_rresp,
                        m_axi_rlast, w_rlast, w_rresp, s_axil_awaddr[11:9], s_axil_araddr[11:9]};
endmodule
