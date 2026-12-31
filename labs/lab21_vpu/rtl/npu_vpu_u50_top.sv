// Lab 21: Flat-Port Vitis / Alveo U50 Top Wrapper for npu_vpu_core (MXU + VPU + URAM Scratchpads).
module npu_vpu_u50_top #(
    parameter int N           = 32,
    parameter int SRAM_DEPTH  = 4096,
    parameter int GAMMA_DEPTH = 512,
    parameter int MAX_TOKENS  = 256,
    parameter int CMD_DEPTH   = 512,
    parameter bit USE_DSP     = 1'b1
) (
    input  logic         ap_clk,
    input  logic         ap_rst_n,

    // AXI4-Lite control slave
    input  logic         s_axi_control_AWVALID,
    output logic         s_axi_control_AWREADY,
    input  logic [11:0]  s_axi_control_AWADDR,
    input  logic         s_axi_control_WVALID,
    output logic         s_axi_control_WREADY,
    input  logic [31:0]  s_axi_control_WDATA,
    input  logic [3:0]   s_axi_control_WSTRB,
    input  logic         s_axi_control_ARVALID,
    output logic         s_axi_control_ARREADY,
    input  logic [11:0]  s_axi_control_ARADDR,
    output logic         s_axi_control_RVALID,
    input  logic         s_axi_control_RREADY,
    output logic [31:0]  s_axi_control_RDATA,
    output logic [1:0]   s_axi_control_RRESP,
    output logic         s_axi_control_BVALID,
    input  logic         s_axi_control_BREADY,
    output logic [1:0]   s_axi_control_BRESP,

    // m_axi_io: 512-bit AXI4 R/W master (HBM[1])
    output logic         m_axi_io_AWVALID,
    input  logic         m_axi_io_AWREADY,
    output logic [63:0]  m_axi_io_AWADDR,
    output logic [0:0]   m_axi_io_AWID,
    output logic [7:0]   m_axi_io_AWLEN,
    output logic [2:0]   m_axi_io_AWSIZE,
    output logic [1:0]   m_axi_io_AWBURST,
    output logic [1:0]   m_axi_io_AWLOCK,
    output logic [3:0]   m_axi_io_AWCACHE,
    output logic [2:0]   m_axi_io_AWPROT,
    output logic [3:0]   m_axi_io_AWQOS,
    output logic [3:0]   m_axi_io_AWREGION,
    output logic         m_axi_io_WVALID,
    input  logic         m_axi_io_WREADY,
    output logic [511:0] m_axi_io_WDATA,
    output logic [63:0]  m_axi_io_WSTRB,
    output logic         m_axi_io_WLAST,
    input  logic         m_axi_io_BVALID,
    output logic         m_axi_io_BREADY,
    input  logic [1:0]   m_axi_io_BRESP,
    input  logic [0:0]   m_axi_io_BID,
    output logic         m_axi_io_ARVALID,
    input  logic         m_axi_io_ARREADY,
    output logic [63:0]  m_axi_io_ARADDR,
    output logic [0:0]   m_axi_io_ARID,
    output logic [7:0]   m_axi_io_ARLEN,
    output logic [2:0]   m_axi_io_ARSIZE,
    output logic [1:0]   m_axi_io_ARBURST,
    output logic [1:0]   m_axi_io_ARLOCK,
    output logic [3:0]   m_axi_io_ARCACHE,
    output logic [2:0]   m_axi_io_ARPROT,
    output logic [3:0]   m_axi_io_ARQOS,
    output logic [3:0]   m_axi_io_ARREGION,
    input  logic         m_axi_io_RVALID,
    output logic         m_axi_io_RREADY,
    input  logic [511:0] m_axi_io_RDATA,
    input  logic         m_axi_io_RLAST,
    input  logic [0:0]   m_axi_io_RID,
    input  logic [1:0]   m_axi_io_RRESP,

    // m_axi_w: 512-bit AXI4 Read-Only master (HBM[0])
    output logic         m_axi_w_ARVALID,
    input  logic         m_axi_w_ARREADY,
    output logic [63:0]  m_axi_w_ARADDR,
    output logic [0:0]   m_axi_w_ARID,
    output logic [7:0]   m_axi_w_ARLEN,
    output logic [2:0]   m_axi_w_ARSIZE,
    output logic [1:0]   m_axi_w_ARBURST,
    output logic [1:0]   m_axi_w_ARLOCK,
    output logic [3:0]   m_axi_w_ARCACHE,
    output logic [2:0]   m_axi_w_ARPROT,
    output logic [3:0]   m_axi_w_ARQOS,
    output logic [3:0]   m_axi_w_ARREGION,
    input  logic         m_axi_w_RVALID,
    output logic         m_axi_w_RREADY,
    input  logic [511:0] m_axi_w_RDATA,
    input  logic         m_axi_w_RLAST,
    input  logic [0:0]   m_axi_w_RID,
    input  logic [1:0]   m_axi_w_RRESP
);
    assign m_axi_io_AWID     = 1'b0;
    assign m_axi_io_AWLOCK   = 2'b00;
    assign m_axi_io_AWCACHE  = 4'b0011;
    assign m_axi_io_AWPROT   = 3'b000;
    assign m_axi_io_AWQOS    = 4'b0000;
    assign m_axi_io_AWREGION = 4'b0000;
    assign m_axi_io_ARID     = 1'b0;
    assign m_axi_io_ARLOCK   = 2'b00;
    assign m_axi_io_ARCACHE  = 4'b0011;
    assign m_axi_io_ARPROT   = 3'b000;
    assign m_axi_io_ARQOS    = 4'b0000;
    assign m_axi_io_ARREGION = 4'b0000;

    assign m_axi_w_ARID     = 1'b0;
    assign m_axi_w_ARLOCK   = 2'b00;
    assign m_axi_w_ARCACHE  = 4'b0011;
    assign m_axi_w_ARPROT   = 3'b000;
    assign m_axi_w_ARQOS    = 4'b0000;
    assign m_axi_w_ARREGION = 4'b0000;

    wire _unused_axi = &{1'b0, m_axi_io_BRESP, m_axi_io_BID, m_axi_io_RLAST, m_axi_io_RID, m_axi_io_RRESP,
                         m_axi_w_RLAST, m_axi_w_RID, m_axi_w_RRESP};

    npu_vpu_core #(
        .N           (N),
        .SRAM_DEPTH  (SRAM_DEPTH),
        .GAMMA_DEPTH (GAMMA_DEPTH),
        .MAX_TOKENS  (MAX_TOKENS),
        .CMD_DEPTH   (CMD_DEPTH),
        .USE_DSP     (USE_DSP)
    ) u_core (
        .ap_clk           (ap_clk),
        .ap_rst_n         (ap_rst_n),
        .s_axi_awvalid    (s_axi_control_AWVALID),
        .s_axi_awready    (s_axi_control_AWREADY),
        .s_axi_awaddr     (s_axi_control_AWADDR),
        .s_axi_wvalid     (s_axi_control_WVALID),
        .s_axi_wready     (s_axi_control_WREADY),
        .s_axi_wdata      (s_axi_control_WDATA),
        .s_axi_wstrb      (s_axi_control_WSTRB),
        .s_axi_bvalid     (s_axi_control_BVALID),
        .s_axi_bready     (s_axi_control_BREADY),
        .s_axi_bresp      (s_axi_control_BRESP),
        .s_axi_arvalid    (s_axi_control_ARVALID),
        .s_axi_arready    (s_axi_control_ARREADY),
        .s_axi_araddr     (s_axi_control_ARADDR),
        .s_axi_rvalid     (s_axi_control_RVALID),
        .s_axi_rready     (s_axi_control_RREADY),
        .s_axi_rdata      (s_axi_control_RDATA),
        .s_axi_rresp      (s_axi_control_RRESP),
        .m_axi_io_arvalid (m_axi_io_ARVALID),
        .m_axi_io_arready (m_axi_io_ARREADY),
        .m_axi_io_araddr  (m_axi_io_ARADDR),
        .m_axi_io_arlen   (m_axi_io_ARLEN),
        .m_axi_io_arsize  (m_axi_io_ARSIZE),
        .m_axi_io_arburst (m_axi_io_ARBURST),
        .m_axi_io_rvalid  (m_axi_io_RVALID),
        .m_axi_io_rready  (m_axi_io_RREADY),
        .m_axi_io_rdata   (m_axi_io_RDATA),
        .m_axi_io_awvalid (m_axi_io_AWVALID),
        .m_axi_io_awready (m_axi_io_AWREADY),
        .m_axi_io_awaddr  (m_axi_io_AWADDR),
        .m_axi_io_awlen   (m_axi_io_AWLEN),
        .m_axi_io_awsize  (m_axi_io_AWSIZE),
        .m_axi_io_awburst (m_axi_io_AWBURST),
        .m_axi_io_wvalid  (m_axi_io_WVALID),
        .m_axi_io_wready  (m_axi_io_WREADY),
        .m_axi_io_wdata   (m_axi_io_WDATA),
        .m_axi_io_wstrb   (m_axi_io_WSTRB),
        .m_axi_io_wlast   (m_axi_io_WLAST),
        .m_axi_io_bvalid  (m_axi_io_BVALID),
        .m_axi_io_bready  (m_axi_io_BREADY),
        .m_axi_w_arvalid  (m_axi_w_ARVALID),
        .m_axi_w_arready  (m_axi_w_ARREADY),
        .m_axi_w_araddr   (m_axi_w_ARADDR),
        .m_axi_w_arlen    (m_axi_w_ARLEN),
        .m_axi_w_arsize   (m_axi_w_ARSIZE),
        .m_axi_w_arburst  (m_axi_w_ARBURST),
        .m_axi_w_rvalid   (m_axi_w_RVALID),
        .m_axi_w_rready   (m_axi_w_RREADY),
        .m_axi_w_rdata    (m_axi_w_RDATA)
    );
endmodule
