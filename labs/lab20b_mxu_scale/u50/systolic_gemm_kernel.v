// Verilog-2001 top wrapper for Vivado 2022.1 ipx::package_project (Vitis RTL Kernel).
// Build-time parameters are injected via systolic_build_cfg.vh during package_u50_xo.tcl.
`timescale 1ns/1ps
`include "systolic_build_cfg.vh"

`ifndef SYSTOLIC_KERNEL_NAME
  `define SYSTOLIC_KERNEL_NAME systolic_gemm_kernel
`endif
`ifndef SYSTOLIC_N
  `define SYSTOLIC_N 32
`endif
`ifndef SYSTOLIC_SRAM_DEPTH
  `define SYSTOLIC_SRAM_DEPTH 4096
`endif
`ifndef SYSTOLIC_USE_DSP
  `define SYSTOLIC_USE_DSP 1
`endif
`ifndef SYSTOLIC_PACK_W2
  `define SYSTOLIC_PACK_W2 `SYSTOLIC_USE_DSP
`endif
`ifndef SYSTOLIC_SUPPORT_W8
  `define SYSTOLIC_SUPPORT_W8 `SYSTOLIC_USE_DSP
`endif
`ifndef SYSTOLIC_PIPE_MREG
  `define SYSTOLIC_PIPE_MREG `SYSTOLIC_USE_DSP
`endif

module `SYSTOLIC_KERNEL_NAME #(
    parameter integer C_S_AXI_CONTROL_ADDR_WIDTH = 12,
    parameter integer C_S_AXI_CONTROL_DATA_WIDTH = 32,
    parameter integer C_M_AXI_IO_ADDR_WIDTH      = 64,
    parameter integer C_M_AXI_IO_DATA_WIDTH      = 512,
    parameter integer C_M_AXI_IO_ID_WIDTH        = 1,
    parameter integer C_M_AXI_W_ADDR_WIDTH       = 64,
    parameter integer C_M_AXI_W_DATA_WIDTH       = 512,
    parameter integer C_M_AXI_W_ID_WIDTH         = 1
) (
    input  wire                                      ap_clk,
    input  wire                                      ap_rst_n,

    input  wire                                      s_axi_control_AWVALID,
    output wire                                      s_axi_control_AWREADY,
    input  wire [C_S_AXI_CONTROL_ADDR_WIDTH-1:0]     s_axi_control_AWADDR,
    input  wire                                      s_axi_control_WVALID,
    output wire                                      s_axi_control_WREADY,
    input  wire [C_S_AXI_CONTROL_DATA_WIDTH-1:0]     s_axi_control_WDATA,
    input  wire [C_S_AXI_CONTROL_DATA_WIDTH/8-1:0]   s_axi_control_WSTRB,
    input  wire                                      s_axi_control_ARVALID,
    output wire                                      s_axi_control_ARREADY,
    input  wire [C_S_AXI_CONTROL_ADDR_WIDTH-1:0]     s_axi_control_ARADDR,
    output wire                                      s_axi_control_RVALID,
    input  wire                                      s_axi_control_RREADY,
    output wire [C_S_AXI_CONTROL_DATA_WIDTH-1:0]     s_axi_control_RDATA,
    output wire [1:0]                                s_axi_control_RRESP,
    output wire                                      s_axi_control_BVALID,
    input  wire                                      s_axi_control_BREADY,
    output wire [1:0]                                s_axi_control_BRESP,
    output wire                                      interrupt,

    output wire                                      m_axi_io_AWVALID,
    input  wire                                      m_axi_io_AWREADY,
    output wire [C_M_AXI_IO_ADDR_WIDTH-1:0]          m_axi_io_AWADDR,
    output wire [C_M_AXI_IO_ID_WIDTH-1:0]            m_axi_io_AWID,
    output wire [7:0]                                m_axi_io_AWLEN,
    output wire [2:0]                                m_axi_io_AWSIZE,
    output wire [1:0]                                m_axi_io_AWBURST,
    output wire [1:0]                                m_axi_io_AWLOCK,
    output wire [3:0]                                m_axi_io_AWCACHE,
    output wire [2:0]                                m_axi_io_AWPROT,
    output wire [3:0]                                m_axi_io_AWQOS,
    output wire [3:0]                                m_axi_io_AWREGION,
    output wire                                      m_axi_io_WVALID,
    input  wire                                      m_axi_io_WREADY,
    output wire [C_M_AXI_IO_DATA_WIDTH-1:0]          m_axi_io_WDATA,
    output wire [C_M_AXI_IO_DATA_WIDTH/8-1:0]        m_axi_io_WSTRB,
    output wire                                      m_axi_io_WLAST,
    input  wire                                      m_axi_io_BVALID,
    output wire                                      m_axi_io_BREADY,
    input  wire [1:0]                                m_axi_io_BRESP,
    input  wire [C_M_AXI_IO_ID_WIDTH-1:0]            m_axi_io_BID,
    output wire                                      m_axi_io_ARVALID,
    input  wire                                      m_axi_io_ARREADY,
    output wire [C_M_AXI_IO_ADDR_WIDTH-1:0]          m_axi_io_ARADDR,
    output wire [C_M_AXI_IO_ID_WIDTH-1:0]            m_axi_io_ARID,
    output wire [7:0]                                m_axi_io_ARLEN,
    output wire [2:0]                                m_axi_io_ARSIZE,
    output wire [1:0]                                m_axi_io_ARBURST,
    output wire [1:0]                                m_axi_io_ARLOCK,
    output wire [3:0]                                m_axi_io_ARCACHE,
    output wire [2:0]                                m_axi_io_ARPROT,
    output wire [3:0]                                m_axi_io_ARQOS,
    output wire [3:0]                                m_axi_io_ARREGION,
    input  wire                                      m_axi_io_RVALID,
    output wire                                      m_axi_io_RREADY,
    input  wire [C_M_AXI_IO_DATA_WIDTH-1:0]          m_axi_io_RDATA,
    input  wire                                      m_axi_io_RLAST,
    input  wire [C_M_AXI_IO_ID_WIDTH-1:0]            m_axi_io_RID,
    input  wire [1:0]                                m_axi_io_RRESP,

    output wire                                      m_axi_w_ARVALID,
    input  wire                                      m_axi_w_ARREADY,
    output wire [C_M_AXI_W_ADDR_WIDTH-1:0]           m_axi_w_ARADDR,
    output wire [C_M_AXI_W_ID_WIDTH-1:0]             m_axi_w_ARID,
    output wire [7:0]                                m_axi_w_ARLEN,
    output wire [2:0]                                m_axi_w_ARSIZE,
    output wire [1:0]                                m_axi_w_ARBURST,
    output wire [1:0]                                m_axi_w_ARLOCK,
    output wire [3:0]                                m_axi_w_ARCACHE,
    output wire [2:0]                                m_axi_w_ARPROT,
    output wire [3:0]                                m_axi_w_ARQOS,
    output wire [3:0]                                m_axi_w_ARREGION,
    input  wire                                      m_axi_w_RVALID,
    output wire                                      m_axi_w_RREADY,
    input  wire [C_M_AXI_W_DATA_WIDTH-1:0]           m_axi_w_RDATA,
    input  wire                                      m_axi_w_RLAST,
    input  wire [C_M_AXI_W_ID_WIDTH-1:0]             m_axi_w_RID,
    input  wire [1:0]                                m_axi_w_RRESP
);

    systolic_gemm_u50_top #(
        .N          (`SYSTOLIC_N),
        .SRAM_DEPTH (`SYSTOLIC_SRAM_DEPTH),
        .USE_DSP    (`SYSTOLIC_USE_DSP),
        .PACK_W2    (`SYSTOLIC_PACK_W2),
        .SUPPORT_W8 (`SYSTOLIC_SUPPORT_W8),
        .PIPE_MREG  (`SYSTOLIC_PIPE_MREG)
    ) u_top (
        .ap_clk               (ap_clk),
        .ap_rst_n             (ap_rst_n),
        .s_axi_control_AWVALID(s_axi_control_AWVALID),
        .s_axi_control_AWREADY(s_axi_control_AWREADY),
        .s_axi_control_AWADDR (s_axi_control_AWADDR[7:0]),
        .s_axi_control_WVALID (s_axi_control_WVALID),
        .s_axi_control_WREADY (s_axi_control_WREADY),
        .s_axi_control_WDATA  (s_axi_control_WDATA),
        .s_axi_control_WSTRB  (s_axi_control_WSTRB),
        .s_axi_control_ARVALID(s_axi_control_ARVALID),
        .s_axi_control_ARREADY(s_axi_control_ARREADY),
        .s_axi_control_ARADDR (s_axi_control_ARADDR[7:0]),
        .s_axi_control_RVALID (s_axi_control_RVALID),
        .s_axi_control_RREADY (s_axi_control_RREADY),
        .s_axi_control_RDATA  (s_axi_control_RDATA),
        .s_axi_control_RRESP  (s_axi_control_RRESP),
        .s_axi_control_BVALID (s_axi_control_BVALID),
        .s_axi_control_BREADY (s_axi_control_BREADY),
        .s_axi_control_BRESP  (s_axi_control_BRESP),
        .interrupt            (interrupt),

        .m_axi_io_AWVALID (m_axi_io_AWVALID),  .m_axi_io_AWREADY (m_axi_io_AWREADY),
        .m_axi_io_AWADDR  (m_axi_io_AWADDR),   .m_axi_io_AWID    (m_axi_io_AWID),
        .m_axi_io_AWLEN   (m_axi_io_AWLEN),    .m_axi_io_AWSIZE  (m_axi_io_AWSIZE),
        .m_axi_io_AWBURST (m_axi_io_AWBURST),  .m_axi_io_AWLOCK  (m_axi_io_AWLOCK),
        .m_axi_io_AWCACHE (m_axi_io_AWCACHE),  .m_axi_io_AWPROT  (m_axi_io_AWPROT),
        .m_axi_io_AWQOS   (m_axi_io_AWQOS),    .m_axi_io_AWREGION(m_axi_io_AWREGION),
        .m_axi_io_WVALID  (m_axi_io_WVALID),   .m_axi_io_WREADY  (m_axi_io_WREADY),
        .m_axi_io_WDATA   (m_axi_io_WDATA),    .m_axi_io_WSTRB   (m_axi_io_WSTRB),
        .m_axi_io_WLAST   (m_axi_io_WLAST),
        .m_axi_io_BVALID  (m_axi_io_BVALID),   .m_axi_io_BREADY  (m_axi_io_BREADY),
        .m_axi_io_BRESP   (m_axi_io_BRESP),    .m_axi_io_BID     (m_axi_io_BID),
        .m_axi_io_ARVALID (m_axi_io_ARVALID),  .m_axi_io_ARREADY (m_axi_io_ARREADY),
        .m_axi_io_ARADDR  (m_axi_io_ARADDR),   .m_axi_io_ARID    (m_axi_io_ARID),
        .m_axi_io_ARLEN   (m_axi_io_ARLEN),    .m_axi_io_ARSIZE  (m_axi_io_ARSIZE),
        .m_axi_io_ARBURST (m_axi_io_ARBURST),  .m_axi_io_ARLOCK  (m_axi_io_ARLOCK),
        .m_axi_io_ARCACHE (m_axi_io_ARCACHE),  .m_axi_io_ARPROT  (m_axi_io_ARPROT),
        .m_axi_io_ARQOS   (m_axi_io_ARQOS),    .m_axi_io_ARREGION(m_axi_io_ARREGION),
        .m_axi_io_RVALID  (m_axi_io_RVALID),   .m_axi_io_RREADY  (m_axi_io_RREADY),
        .m_axi_io_RDATA   (m_axi_io_RDATA),    .m_axi_io_RLAST   (m_axi_io_RLAST),
        .m_axi_io_RID     (m_axi_io_RID),      .m_axi_io_RRESP   (m_axi_io_RRESP),

        .m_axi_w_ARVALID  (m_axi_w_ARVALID),   .m_axi_w_ARREADY  (m_axi_w_ARREADY),
        .m_axi_w_ARADDR   (m_axi_w_ARADDR),    .m_axi_w_ARID     (m_axi_w_ARID),
        .m_axi_w_ARLEN    (m_axi_w_ARLEN),     .m_axi_w_ARSIZE   (m_axi_w_ARSIZE),
        .m_axi_w_ARBURST  (m_axi_w_ARBURST),   .m_axi_w_ARLOCK   (m_axi_w_ARLOCK),
        .m_axi_w_ARCACHE  (m_axi_w_ARCACHE),   .m_axi_w_ARPROT   (m_axi_w_ARPROT),
        .m_axi_w_ARQOS    (m_axi_w_ARQOS),     .m_axi_w_ARREGION (m_axi_w_ARREGION),
        .m_axi_w_RVALID   (m_axi_w_RVALID),    .m_axi_w_RREADY   (m_axi_w_RREADY),
        .m_axi_w_RDATA    (m_axi_w_RDATA),     .m_axi_w_RLAST    (m_axi_w_RLAST),
        .m_axi_w_RID      (m_axi_w_RID),       .m_axi_w_RRESP    (m_axi_w_RRESP)
    );
endmodule
