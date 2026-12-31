// Lab 9: Flat-Port Vitis / Alveo U50 Top Wrapper for gemv_hbm_core (C=4 HBM2 PCs, 512 lanes).
//
// Exposes flat AXI4/AXI4-Lite port names required by Vivado IP Packager (package_xo) and Vitis:
//   * s_axi_control : 32-bit AXI4-Lite slave (ap_ctrl_hs register map)
//   * m_axi_io      : 512-bit AXI4 master for activations (AR/R) and outputs y (AW/W/B) -> HBM[4]
//   * m_axi_w0..w3  : 4 x 512-bit AXI4 read masters for row-sharded weights -> HBM[0..3]
//
// 4 PCs x 8 rows/PC x 16 lanes/row = 512 parallel int4*int8 MACs/cycle (~57.6 GB/s HBM2 peak).
module gemv_hbm_u50_top #(
    parameter int C_S_AXI_CONTROL_ADDR_WIDTH = 8,
    parameter int C_S_AXI_CONTROL_DATA_WIDTH = 32,
    parameter int C_M_AXI_DATA_WIDTH         = 512,
    parameter int C_M_AXI_ADDR_WIDTH         = 64,
    parameter int C_M_AXI_ID_WIDTH           = 1,
    parameter int MAX_K_BEATS                = 512
) (
    input  logic                                    ap_clk,
    input  logic                                    ap_rst_n,

    // AXI4-Lite control slave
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

    // Shared 512-bit AXI4 I/O master (act read + y write)
    output logic                                    m_axi_io_AWVALID,
    input  logic                                    m_axi_io_AWREADY,
    output logic [C_M_AXI_ADDR_WIDTH-1:0]           m_axi_io_AWADDR,
    output logic [C_M_AXI_ID_WIDTH-1:0]             m_axi_io_AWID,
    output logic [7:0]                              m_axi_io_AWLEN,
    output logic [2:0]                              m_axi_io_AWSIZE,
    output logic [1:0]                              m_axi_io_AWBURST,
    output logic [1:0]                              m_axi_io_AWLOCK,
    output logic [3:0]                              m_axi_io_AWCACHE,
    output logic [2:0]                              m_axi_io_AWPROT,
    output logic [3:0]                              m_axi_io_AWQOS,
    output logic [3:0]                              m_axi_io_AWREGION,
    output logic                                    m_axi_io_WVALID,
    input  logic                                    m_axi_io_WREADY,
    output logic [C_M_AXI_DATA_WIDTH-1:0]           m_axi_io_WDATA,
    output logic [C_M_AXI_DATA_WIDTH/8-1:0]         m_axi_io_WSTRB,
    output logic                                    m_axi_io_WLAST,
    input  logic                                    m_axi_io_BVALID,
    output logic                                    m_axi_io_BREADY,
    input  logic [1:0]                              m_axi_io_BRESP,
    input  logic [C_M_AXI_ID_WIDTH-1:0]             m_axi_io_BID,
    output logic                                    m_axi_io_ARVALID,
    input  logic                                    m_axi_io_ARREADY,
    output logic [C_M_AXI_ADDR_WIDTH-1:0]           m_axi_io_ARADDR,
    output logic [C_M_AXI_ID_WIDTH-1:0]             m_axi_io_ARID,
    output logic [7:0]                              m_axi_io_ARLEN,
    output logic [2:0]                              m_axi_io_ARSIZE,
    output logic [1:0]                              m_axi_io_ARBURST,
    output logic [1:0]                              m_axi_io_ARLOCK,
    output logic [3:0]                              m_axi_io_ARCACHE,
    output logic [2:0]                              m_axi_io_ARPROT,
    output logic [3:0]                              m_axi_io_ARQOS,
    output logic [3:0]                              m_axi_io_ARREGION,
    input  logic                                    m_axi_io_RVALID,
    output logic                                    m_axi_io_RREADY,
    input  logic [C_M_AXI_DATA_WIDTH-1:0]           m_axi_io_RDATA,
    input  logic                                    m_axi_io_RLAST,
    input  logic [C_M_AXI_ID_WIDTH-1:0]             m_axi_io_RID,
    input  logic [1:0]                              m_axi_io_RRESP,

    // 4 x 512-bit AXI4 read-only weight masters (HBM PC0..PC3)
    output logic m_axi_w0_ARVALID, input logic m_axi_w0_ARREADY, output logic [63:0] m_axi_w0_ARADDR,
    output logic [0:0] m_axi_w0_ARID, output logic [7:0] m_axi_w0_ARLEN, output logic [2:0] m_axi_w0_ARSIZE,
    output logic [1:0] m_axi_w0_ARBURST, output logic [1:0] m_axi_w0_ARLOCK, output logic [3:0] m_axi_w0_ARCACHE,
    output logic [2:0] m_axi_w0_ARPROT, output logic [3:0] m_axi_w0_ARQOS, output logic [3:0] m_axi_w0_ARREGION,
    input  logic m_axi_w0_RVALID, output logic m_axi_w0_RREADY, input logic [511:0] m_axi_w0_RDATA,
    input  logic m_axi_w0_RLAST, input logic [0:0] m_axi_w0_RID, input logic [1:0] m_axi_w0_RRESP,

    output logic m_axi_w1_ARVALID, input logic m_axi_w1_ARREADY, output logic [63:0] m_axi_w1_ARADDR,
    output logic [0:0] m_axi_w1_ARID, output logic [7:0] m_axi_w1_ARLEN, output logic [2:0] m_axi_w1_ARSIZE,
    output logic [1:0] m_axi_w1_ARBURST, output logic [1:0] m_axi_w1_ARLOCK, output logic [3:0] m_axi_w1_ARCACHE,
    output logic [2:0] m_axi_w1_ARPROT, output logic [3:0] m_axi_w1_ARQOS, output logic [3:0] m_axi_w1_ARREGION,
    input  logic m_axi_w1_RVALID, output logic m_axi_w1_RREADY, input logic [511:0] m_axi_w1_RDATA,
    input  logic m_axi_w1_RLAST, input logic [0:0] m_axi_w1_RID, input logic [1:0] m_axi_w1_RRESP,

    output logic m_axi_w2_ARVALID, input logic m_axi_w2_ARREADY, output logic [63:0] m_axi_w2_ARADDR,
    output logic [0:0] m_axi_w2_ARID, output logic [7:0] m_axi_w2_ARLEN, output logic [2:0] m_axi_w2_ARSIZE,
    output logic [1:0] m_axi_w2_ARBURST, output logic [1:0] m_axi_w2_ARLOCK, output logic [3:0] m_axi_w2_ARCACHE,
    output logic [2:0] m_axi_w2_ARPROT, output logic [3:0] m_axi_w2_ARQOS, output logic [3:0] m_axi_w2_ARREGION,
    input  logic m_axi_w2_RVALID, output logic m_axi_w2_RREADY, input logic [511:0] m_axi_w2_RDATA,
    input  logic m_axi_w2_RLAST, input logic [0:0] m_axi_w2_RID, input logic [1:0] m_axi_w2_RRESP,

    output logic m_axi_w3_ARVALID, input logic m_axi_w3_ARREADY, output logic [63:0] m_axi_w3_ARADDR,
    output logic [0:0] m_axi_w3_ARID, output logic [7:0] m_axi_w3_ARLEN, output logic [2:0] m_axi_w3_ARSIZE,
    output logic [1:0] m_axi_w3_ARBURST, output logic [1:0] m_axi_w3_ARLOCK, output logic [3:0] m_axi_w3_ARCACHE,
    output logic [2:0] m_axi_w3_ARPROT, output logic [3:0] m_axi_w3_ARQOS, output logic [3:0] m_axi_w3_ARREGION,
    input  logic m_axi_w3_RVALID, output logic m_axi_w3_RREADY, input logic [511:0] m_axi_w3_RDATA,
    input  logic m_axi_w3_RLAST, input logic [0:0] m_axi_w3_RID, input logic [1:0] m_axi_w3_RRESP
);
    // Constant AXI4 sideband tie-offs
    assign m_axi_io_AWID = '0; assign m_axi_io_AWLOCK = 2'b00; assign m_axi_io_AWCACHE = 4'b0011;
    assign m_axi_io_AWPROT = 3'b000; assign m_axi_io_AWQOS = 4'd0; assign m_axi_io_AWREGION = 4'd0;
    assign m_axi_io_ARID = '0; assign m_axi_io_ARLOCK = 2'b00; assign m_axi_io_ARCACHE = 4'b0011;
    assign m_axi_io_ARPROT = 3'b000; assign m_axi_io_ARQOS = 4'd0; assign m_axi_io_ARREGION = 4'd0;

    assign m_axi_w0_ARID = '0; assign m_axi_w0_ARLOCK = 2'b00; assign m_axi_w0_ARCACHE = 4'b0011;
    assign m_axi_w0_ARPROT = 3'b000; assign m_axi_w0_ARQOS = 4'd0; assign m_axi_w0_ARREGION = 4'd0;
    assign m_axi_w1_ARID = '0; assign m_axi_w1_ARLOCK = 2'b00; assign m_axi_w1_ARCACHE = 4'b0011;
    assign m_axi_w1_ARPROT = 3'b000; assign m_axi_w1_ARQOS = 4'd0; assign m_axi_w1_ARREGION = 4'd0;
    assign m_axi_w2_ARID = '0; assign m_axi_w2_ARLOCK = 2'b00; assign m_axi_w2_ARCACHE = 4'b0011;
    assign m_axi_w2_ARPROT = 3'b000; assign m_axi_w2_ARQOS = 4'd0; assign m_axi_w2_ARREGION = 4'd0;
    assign m_axi_w3_ARID = '0; assign m_axi_w3_ARLOCK = 2'b00; assign m_axi_w3_ARCACHE = 4'b0011;
    assign m_axi_w3_ARPROT = 3'b000; assign m_axi_w3_ARQOS = 4'd0; assign m_axi_w3_ARREGION = 4'd0;

    wire _unused_ok = &{1'b0,
        m_axi_io_BRESP, m_axi_io_BID, m_axi_io_RLAST, m_axi_io_RID, m_axi_io_RRESP,
        m_axi_w0_RLAST, m_axi_w0_RID, m_axi_w0_RRESP,
        m_axi_w1_RLAST, m_axi_w1_RID, m_axi_w1_RRESP,
        m_axi_w2_RLAST, m_axi_w2_RID, m_axi_w2_RRESP,
        m_axi_w3_RLAST, m_axi_w3_RID, m_axi_w3_RRESP};

    logic [3:0]        w_arvalid, w_arready, w_rvalid, w_rready;
    logic [3:0][63:0]  w_araddr;
    logic [3:0][7:0]   w_arlen;
    logic [3:0][2:0]   w_arsize;
    logic [3:0][1:0]   w_arburst;
    logic [3:0][511:0] w_rdata;

    assign m_axi_w0_ARVALID = w_arvalid[0]; assign w_arready[0] = m_axi_w0_ARREADY;
    assign m_axi_w0_ARADDR  = w_araddr[0];  assign m_axi_w0_ARLEN = w_arlen[0];
    assign m_axi_w0_ARSIZE  = w_arsize[0];  assign m_axi_w0_ARBURST = w_arburst[0];
    assign w_rvalid[0]      = m_axi_w0_RVALID; assign m_axi_w0_RREADY = w_rready[0];
    assign w_rdata[0]       = m_axi_w0_RDATA;

    assign m_axi_w1_ARVALID = w_arvalid[1]; assign w_arready[1] = m_axi_w1_ARREADY;
    assign m_axi_w1_ARADDR  = w_araddr[1];  assign m_axi_w1_ARLEN = w_arlen[1];
    assign m_axi_w1_ARSIZE  = w_arsize[1];  assign m_axi_w1_ARBURST = w_arburst[1];
    assign w_rvalid[1]      = m_axi_w1_RVALID; assign m_axi_w1_RREADY = w_rready[1];
    assign w_rdata[1]       = m_axi_w1_RDATA;

    assign m_axi_w2_ARVALID = w_arvalid[2]; assign w_arready[2] = m_axi_w2_ARREADY;
    assign m_axi_w2_ARADDR  = w_araddr[2];  assign m_axi_w2_ARLEN = w_arlen[2];
    assign m_axi_w2_ARSIZE  = w_arsize[2];  assign m_axi_w2_ARBURST = w_arburst[2];
    assign w_rvalid[2]      = m_axi_w2_RVALID; assign m_axi_w2_RREADY = w_rready[2];
    assign w_rdata[2]       = m_axi_w2_RDATA;

    assign m_axi_w3_ARVALID = w_arvalid[3]; assign w_arready[3] = m_axi_w3_ARREADY;
    assign m_axi_w3_ARADDR  = w_araddr[3];  assign m_axi_w3_ARLEN = w_arlen[3];
    assign m_axi_w3_ARSIZE  = w_arsize[3];  assign m_axi_w3_ARBURST = w_arburst[3];
    assign w_rvalid[3]      = m_axi_w3_RVALID; assign m_axi_w3_RREADY = w_rready[3];
    assign w_rdata[3]       = m_axi_w3_RDATA;

    gemv_hbm_core #(
        .C           (4),
        .R           (8),
        .P           (16),
        .MAX_K_BEATS (MAX_K_BEATS)
    ) u_core (
        .ap_clk                (ap_clk),
        .ap_rst_n              (ap_rst_n),
        .s_axi_control_awvalid (s_axi_control_AWVALID),
        .s_axi_control_awready (s_axi_control_AWREADY),
        .s_axi_control_awaddr  (s_axi_control_AWADDR),
        .s_axi_control_wvalid  (s_axi_control_WVALID),
        .s_axi_control_wready  (s_axi_control_WREADY),
        .s_axi_control_wdata   (s_axi_control_WDATA),
        .s_axi_control_wstrb   (s_axi_control_WSTRB),
        .s_axi_control_arvalid (s_axi_control_ARVALID),
        .s_axi_control_arready (s_axi_control_ARREADY),
        .s_axi_control_araddr  (s_axi_control_ARADDR),
        .s_axi_control_rvalid  (s_axi_control_RVALID),
        .s_axi_control_rready  (s_axi_control_RREADY),
        .s_axi_control_rdata   (s_axi_control_RDATA),
        .s_axi_control_rresp   (s_axi_control_RRESP),
        .s_axi_control_bvalid  (s_axi_control_BVALID),
        .s_axi_control_bready  (s_axi_control_BREADY),
        .s_axi_control_bresp   (s_axi_control_BRESP),
        .interrupt             (interrupt),
        .m_axi_io_awvalid      (m_axi_io_AWVALID),
        .m_axi_io_awready      (m_axi_io_AWREADY),
        .m_axi_io_awaddr       (m_axi_io_AWADDR),
        .m_axi_io_awlen        (m_axi_io_AWLEN),
        .m_axi_io_awsize       (m_axi_io_AWSIZE),
        .m_axi_io_awburst      (m_axi_io_AWBURST),
        .m_axi_io_wvalid       (m_axi_io_WVALID),
        .m_axi_io_wready       (m_axi_io_WREADY),
        .m_axi_io_wdata        (m_axi_io_WDATA),
        .m_axi_io_wstrb        (m_axi_io_WSTRB),
        .m_axi_io_wlast        (m_axi_io_WLAST),
        .m_axi_io_bvalid       (m_axi_io_BVALID),
        .m_axi_io_bready       (m_axi_io_BREADY),
        .m_axi_io_arvalid      (m_axi_io_ARVALID),
        .m_axi_io_arready      (m_axi_io_ARREADY),
        .m_axi_io_araddr       (m_axi_io_ARADDR),
        .m_axi_io_arlen        (m_axi_io_ARLEN),
        .m_axi_io_arsize       (m_axi_io_ARSIZE),
        .m_axi_io_arburst      (m_axi_io_ARBURST),
        .m_axi_io_rvalid       (m_axi_io_RVALID),
        .m_axi_io_rready       (m_axi_io_RREADY),
        .m_axi_io_rdata        (m_axi_io_RDATA),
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
endmodule
