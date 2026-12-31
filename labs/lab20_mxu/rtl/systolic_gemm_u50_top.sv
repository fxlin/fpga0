// Lab 10: Flat-Port Vitis / Alveo U50 Top Wrapper for systolic_gemm_core (W4A8, build-time N).
//
// Exposes flat AXI4/AXI4-Lite port names required by Vivado IP Packager (package_xo) and Vitis:
//   * s_axi_control : 32-bit AXI4-Lite slave (ap_ctrl_hs register map + INFO @ 0x6C)
//   * m_axi_io      : 512-bit AXI4 master for activation load (AR/R) and result store (AW/W/B) -> HBM[1]
//   * m_axi_w       : 512-bit AXI4 read master for dense W4A8 weights + group scales -> HBM[0]
//
// External port widths stay fixed (32b / 512b) for any build-time N in {4, 8, 16, 32, 64}.
module systolic_gemm_u50_top #(
    parameter int C_S_AXI_CONTROL_ADDR_WIDTH = 8,
    parameter int C_S_AXI_CONTROL_DATA_WIDTH = 32,
    parameter int C_M_AXI_DATA_WIDTH         = 512,
    parameter int C_M_AXI_ADDR_WIDTH         = 64,
    parameter int C_M_AXI_ID_WIDTH           = 1,
    parameter int N                          = 32,
    parameter int SRAM_DEPTH                 = 4096,
    parameter bit USE_DSP                    = 1'b0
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

    // 512-bit AXI4 I/O master (act read + y write -> HBM[1])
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

    // 512-bit AXI4 read-only weight+scale master (-> HBM[0])
    output logic                                    m_axi_w_ARVALID,
    input  logic                                    m_axi_w_ARREADY,
    output logic [C_M_AXI_ADDR_WIDTH-1:0]           m_axi_w_ARADDR,
    output logic [C_M_AXI_ID_WIDTH-1:0]             m_axi_w_ARID,
    output logic [7:0]                              m_axi_w_ARLEN,
    output logic [2:0]                              m_axi_w_ARSIZE,
    output logic [1:0]                              m_axi_w_ARBURST,
    output logic [1:0]                              m_axi_w_ARLOCK,
    output logic [3:0]                              m_axi_w_ARCACHE,
    output logic [2:0]                              m_axi_w_ARPROT,
    output logic [3:0]                              m_axi_w_ARQOS,
    output logic [3:0]                              m_axi_w_ARREGION,
    input  logic                                    m_axi_w_RVALID,
    output logic                                    m_axi_w_RREADY,
    input  logic [C_M_AXI_DATA_WIDTH-1:0]           m_axi_w_RDATA,
    input  logic                                    m_axi_w_RLAST,
    input  logic [C_M_AXI_ID_WIDTH-1:0]             m_axi_w_RID,
    input  logic [1:0]                              m_axi_w_RRESP
);
    // Constant AXI4 sideband tie-offs
    assign m_axi_io_AWID = '0; assign m_axi_io_AWLOCK = 2'b00; assign m_axi_io_AWCACHE = 4'b0011;
    assign m_axi_io_AWPROT = 3'b000; assign m_axi_io_AWQOS = 4'd0; assign m_axi_io_AWREGION = 4'd0;
    assign m_axi_io_ARID = '0; assign m_axi_io_ARLOCK = 2'b00; assign m_axi_io_ARCACHE = 4'b0011;
    assign m_axi_io_ARPROT = 3'b000; assign m_axi_io_ARQOS = 4'd0; assign m_axi_io_ARREGION = 4'd0;

    assign m_axi_w_ARID = '0; assign m_axi_w_ARLOCK = 2'b00; assign m_axi_w_ARCACHE = 4'b0011;
    assign m_axi_w_ARPROT = 3'b000; assign m_axi_w_ARQOS = 4'd0; assign m_axi_w_ARREGION = 4'd0;

    wire _unused_ok = &{1'b0,
        m_axi_io_BRESP, m_axi_io_BID, m_axi_io_RLAST, m_axi_io_RID, m_axi_io_RRESP,
        m_axi_w_RLAST,  m_axi_w_RID,  m_axi_w_RRESP};

    systolic_gemm_core #(
        .N          (N),
        .SRAM_DEPTH (SRAM_DEPTH),
        .USE_DSP    (USE_DSP)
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

        .m_axi_w_arvalid       (m_axi_w_ARVALID),
        .m_axi_w_arready       (m_axi_w_ARREADY),
        .m_axi_w_araddr        (m_axi_w_ARADDR),
        .m_axi_w_arlen         (m_axi_w_ARLEN),
        .m_axi_w_arsize        (m_axi_w_ARSIZE),
        .m_axi_w_arburst       (m_axi_w_ARBURST),
        .m_axi_w_rvalid        (m_axi_w_RVALID),
        .m_axi_w_rready        (m_axi_w_RREADY),
        .m_axi_w_rdata         (m_axi_w_RDATA)
    );
endmodule
