#!/usr/bin/env python3
"""Patch a fresh AWS F2 cl_dram_hbm_dma example CL into the Lab 9 4-PC 512-bit HBM2 GEMV CL.

Architecture on AWS F2 (VU47P, xdma_shell, 250 MHz clk_main_a0, 16 GiB HBM2 @ 450 MHz):
  * Port 0 of cl_hbm_wrapper (AXI_15 / PC15 @ 0x11_E000_0000): unchanged path from cl_axi_sc_2x2
    serving host XDMA (full 16 GiB HBM2 access via lateral switch) + kernel m_axi_io (act & y).
  * Ports 1..4 of cl_hbm_wrapper (AXI_14..AXI_11 / PC14..PC11 @ 0x11_C000_0000..0x11_6000_0000):
    4 dedicated 250 MHz 512b AXI4 -> 450 MHz 256b AXI3 converters (cl_axi_sc_1x1_wrapper +
    cl_axi3_256b_reg_slice) feeding Lab 9's 4 parallel weight masters m_axi_w0..w3 directly!
  * OCL BAR0 split on addr[12]: 0x0000..0x0FFF -> CL_OCL_SLV (HBM ready @ 0x0300);
    0x1000..0x1FFF -> gemv_hbm_f2_wrapper (ID "LLM9" @ 0x1100, s_axi_control @ 0x1000..0x1080).
"""
from __future__ import annotations

import os
import re
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
LAB9 = HERE.parent
RTL_FILES = [
    LAB9 / "rtl" / "gemv_row_bank.sv",
    LAB9 / "rtl" / "axi_rd_dma_512.sv",
    LAB9 / "rtl" / "gemv_hbm_core.sv",
    HERE / "gemv_hbm_f2_wrapper.sv",
]

OCL_SPLIT_SNIPPET = r"""  // ---- lab09_hbm_gemv: split OCL BAR0 between CL_OCL_SLV (0x0000) and gemv_hbm_f2_wrapper (0x1000)
  wire ocl_wr_to_hls = hls_aw_got ? hls_aw_sel : ocl_cl_awaddr[12];
  wire ocl_wr_allow  = !hls_wr_active;

  assign hls_s_awaddr   = ocl_cl_awaddr[11:0];
  assign hls_s_awvalid  = ocl_cl_awvalid && ocl_wr_allow && !hls_aw_got && ocl_cl_awaddr[12];
  assign hls_s_wdata    = ocl_cl_wdata;
  assign hls_s_wstrb    = ocl_cl_wstrb;
  assign hls_s_wvalid   = ocl_cl_wvalid && ocl_wr_allow && !hls_w_got && (hls_aw_got ? hls_aw_sel : ocl_cl_awaddr[12]);

  assign sh_ocl_bus.awaddr[31:0] = ocl_cl_awaddr;
  assign sh_ocl_bus.awvalid      = ocl_cl_awvalid && ocl_wr_allow && !hls_aw_got && !ocl_cl_awaddr[12];
  assign sh_ocl_bus.wdata[31:0]  = ocl_cl_wdata;
  assign sh_ocl_bus.wstrb[3:0]   = ocl_cl_wstrb;
  assign sh_ocl_bus.wvalid       = ocl_cl_wvalid && ocl_wr_allow && !hls_w_got && !(hls_aw_got ? hls_aw_sel : ocl_cl_awaddr[12]);

  assign cl_ocl_awready = ocl_wr_allow && !hls_aw_got && (ocl_cl_awaddr[12] ? hls_s_awready : sh_ocl_bus.awready);
  assign cl_ocl_wready  = ocl_wr_allow && !hls_w_got  && (ocl_wr_to_hls     ? hls_s_wready  : sh_ocl_bus.wready);

  assign hls_s_bready      = hls_wr_active &&  hls_aw_sel && ocl_cl_bready;
  assign sh_ocl_bus.bready = hls_wr_active && !hls_aw_sel && ocl_cl_bready;
  assign cl_ocl_bvalid     = hls_wr_active && (hls_aw_sel ? hls_s_bvalid : sh_ocl_bus.bvalid);
  assign cl_ocl_bresp      = hls_aw_sel ? hls_s_bresp : sh_ocl_bus.bresp;

  assign hls_s_araddr            = ocl_cl_araddr[11:0];
  assign hls_s_arvalid           = ocl_cl_arvalid && !hls_rd_active && ocl_cl_araddr[12];
  assign sh_ocl_bus.araddr[31:0] = ocl_cl_araddr;
  assign sh_ocl_bus.arvalid      = ocl_cl_arvalid && !hls_rd_active && !ocl_cl_araddr[12];
  assign cl_ocl_arready          = !hls_rd_active && (ocl_cl_araddr[12] ? hls_s_arready : sh_ocl_bus.arready);

  assign hls_s_rready      = hls_rd_active &&  hls_rd_sel && ocl_cl_rready;
  assign sh_ocl_bus.rready = hls_rd_active && !hls_rd_sel && ocl_cl_rready;
  assign cl_ocl_rvalid     = hls_rd_active && (hls_rd_sel ? hls_s_rvalid : sh_ocl_bus.rvalid);
  assign cl_ocl_rdata      = hls_rd_sel ? hls_s_rdata : sh_ocl_bus.rdata[31:0];
  assign cl_ocl_rresp      = hls_rd_sel ? hls_s_rresp : sh_ocl_bus.rresp;

  always_ff @(posedge clk_main_a0) begin
    if (!ocl_sync_rst_n) begin
      hls_aw_got    <= 1'b0;
      hls_w_got     <= 1'b0;
      hls_aw_sel    <= 1'b0;
      hls_wr_active <= 1'b0;
      hls_rd_active <= 1'b0;
      hls_rd_sel    <= 1'b0;
    end else begin
      if (ocl_cl_awvalid && cl_ocl_awready) begin
        hls_aw_got <= 1'b1;
        hls_aw_sel <= ocl_cl_awaddr[12];
      end
      if (ocl_cl_wvalid && cl_ocl_wready) begin
        hls_w_got <= 1'b1;
      end
      if ((hls_aw_got || (ocl_cl_awvalid && cl_ocl_awready)) &&
          (hls_w_got  || (ocl_cl_wvalid  && cl_ocl_wready))) begin
        hls_aw_got    <= 1'b0;
        hls_w_got     <= 1'b0;
        hls_wr_active <= 1'b1;
      end
      if (hls_wr_active && cl_ocl_bvalid && ocl_cl_bready) begin
        hls_wr_active <= 1'b0;
      end
      if (ocl_cl_arvalid && cl_ocl_arready) begin
        hls_rd_active <= 1'b1;
        hls_rd_sel    <= ocl_cl_araddr[12];
      end
      if (hls_rd_active && cl_ocl_rvalid && ocl_cl_rready) begin
        hls_rd_active <= 1'b0;
      end
    end
  end
"""

WRAPPER_INST_SNIPPET = r"""  // ---- lab09_hbm_gemv: replace cl_dram_dma_axi_mstr with 4-PC 512-bit HBM2 GEMV wrapper
  logic        hls_aw_got, hls_w_got, hls_aw_sel, hls_wr_active, hls_rd_active, hls_rd_sel;
  logic        hls_s_awvalid, hls_s_awready, hls_s_wvalid, hls_s_wready;
  logic [11:0] hls_s_awaddr, hls_s_araddr;
  logic [31:0] hls_s_wdata, hls_s_rdata;
  logic [3:0]  hls_s_wstrb;
  logic [1:0]  hls_s_bresp, hls_s_rresp;
  logic        hls_s_bvalid, hls_s_bready, hls_s_arvalid, hls_s_arready;
  logic        hls_s_rvalid, hls_s_rready;
  logic        ocl_sync_rst_n;

  logic [3:0]        lab9_w_arvalid, lab9_w_arready, lab9_w_rvalid, lab9_w_rready, lab9_w_rlast;
  logic [3:0][63:0]  lab9_w_araddr;
  logic [3:0][7:0]   lab9_w_arlen;
  logic [3:0][2:0]   lab9_w_arsize;
  logic [3:0][1:0]   lab9_w_arburst, lab9_w_rresp;
  logic [3:0][511:0] lab9_w_rdata;

  // Local SLR0 signals for m_axi_io -> U_LAB9_IO_SLR0_REG (SLR0) -> U_LAB9_IO_SLR_REG (SLR1) -> cl_axi_mstr_bus
  logic [15:0]  lab9_io_awid, lab9_io_bid, lab9_io_arid, lab9_io_rid;
  logic [63:0]  lab9_io_awaddr, lab9_io_araddr;
  logic [7:0]   lab9_io_awlen, lab9_io_arlen;
  logic [2:0]   lab9_io_awsize, lab9_io_arsize;
  logic [1:0]   lab9_io_awburst, lab9_io_arburst, lab9_io_bresp, lab9_io_rresp;
  logic         lab9_io_awvalid, lab9_io_awready, lab9_io_wlast, lab9_io_wvalid, lab9_io_wready;
  logic         lab9_io_bvalid, lab9_io_bready, lab9_io_arvalid, lab9_io_arready;
  logic         lab9_io_rlast, lab9_io_rvalid, lab9_io_rready;
  logic [511:0] lab9_io_wdata, lab9_io_rdata;
  logic [63:0]  lab9_io_wstrb;

  logic [15:0]  lab9_ioq_awid, lab9_ioq_bid, lab9_ioq_arid, lab9_ioq_rid;
  logic [63:0]  lab9_ioq_awaddr, lab9_ioq_araddr;
  logic [7:0]   lab9_ioq_awlen, lab9_ioq_arlen;
  logic [2:0]   lab9_ioq_awsize, lab9_ioq_arsize;
  logic [1:0]   lab9_ioq_awburst, lab9_ioq_arburst, lab9_ioq_bresp, lab9_ioq_rresp;
  logic         lab9_ioq_awvalid, lab9_ioq_awready, lab9_ioq_wlast, lab9_ioq_wvalid, lab9_ioq_wready;
  logic         lab9_ioq_bvalid, lab9_ioq_bready, lab9_ioq_arvalid, lab9_ioq_arready;
  logic         lab9_ioq_rlast, lab9_ioq_rvalid, lab9_ioq_rready;
  logic [511:0] lab9_ioq_wdata, lab9_ioq_rdata;
  logic [63:0]  lab9_ioq_wstrb;

  // SLR1 -> SLR0 registered OCL AXI-Lite link for U_LAB9_HBM_F2
  logic [31:0]  hls_q_awaddr, hls_q_araddr, hls_q_wdata, hls_q_rdata;
  logic [3:0]   hls_q_wstrb;
  logic [1:0]   hls_q_bresp, hls_q_rresp;
  logic         hls_q_awvalid, hls_q_awready, hls_q_wvalid, hls_q_wready;
  logic         hls_q_bvalid, hls_q_bready, hls_q_arvalid, hls_q_arready;
  logic         hls_q_rvalid, hls_q_rready;

  axi_register_slice_light U_LAB9_OCL_SLR0_REG
  (
    .aclk          (clk_main_a0             ),
    .aresetn       (mstr_sync_rst_n         ),
    .s_axi_awaddr  ({20'd0, hls_s_awaddr}   ),
    .s_axi_awvalid (hls_s_awvalid           ),
    .s_axi_awready (hls_s_awready           ),
    .s_axi_wdata   (hls_s_wdata             ),
    .s_axi_wstrb   (hls_s_wstrb             ),
    .s_axi_wvalid  (hls_s_wvalid            ),
    .s_axi_wready  (hls_s_wready            ),
    .s_axi_bresp   (hls_s_bresp             ),
    .s_axi_bvalid  (hls_s_bvalid            ),
    .s_axi_bready  (hls_s_bready            ),
    .s_axi_araddr  ({20'd0, hls_s_araddr}   ),
    .s_axi_arvalid (hls_s_arvalid           ),
    .s_axi_arready (hls_s_arready           ),
    .s_axi_rdata   (hls_s_rdata             ),
    .s_axi_rresp   (hls_s_rresp             ),
    .s_axi_rvalid  (hls_s_rvalid            ),
    .s_axi_rready  (hls_s_rready            ),
    .m_axi_awaddr  (hls_q_awaddr            ),
    .m_axi_awvalid (hls_q_awvalid           ),
    .m_axi_awready (hls_q_awready           ),
    .m_axi_wdata   (hls_q_wdata             ),
    .m_axi_wstrb   (hls_q_wstrb             ),
    .m_axi_wvalid  (hls_q_wvalid            ),
    .m_axi_wready  (hls_q_wready            ),
    .m_axi_bresp   (hls_q_bresp             ),
    .m_axi_bvalid  (hls_q_bvalid            ),
    .m_axi_bready  (hls_q_bready            ),
    .m_axi_araddr  (hls_q_araddr            ),
    .m_axi_arvalid (hls_q_arvalid           ),
    .m_axi_arready (hls_q_arready           ),
    .m_axi_rdata   (hls_q_rdata             ),
    .m_axi_rresp   (hls_q_rresp             ),
    .m_axi_rvalid  (hls_q_rvalid            ),
    .m_axi_rready  (hls_q_rready            )
  );

  assign axi_mstr_cfg_bus.ack   = axi_mstr_cfg_bus.wr || axi_mstr_cfg_bus.rd;
  assign axi_mstr_cfg_bus.rdata = 32'hDEAD_BEEF;

  gemv_hbm_f2_wrapper U_LAB9_HBM_F2
  (
    .clk             (clk_main_a0             ),
    .rst_n           (mstr_sync_rst_n         ),
    .s_axil_awaddr   (hls_q_awaddr[11:0]      ),
    .s_axil_awvalid  (hls_q_awvalid           ),
    .s_axil_awready  (hls_q_awready           ),
    .s_axil_wdata    (hls_q_wdata             ),
    .s_axil_wstrb    (hls_q_wstrb             ),
    .s_axil_wvalid   (hls_q_wvalid            ),
    .s_axil_wready   (hls_q_wready            ),
    .s_axil_bresp    (hls_q_bresp             ),
    .s_axil_bvalid   (hls_q_bvalid            ),
    .s_axil_bready   (hls_q_bready            ),
    .s_axil_araddr   (hls_q_araddr[11:0]      ),
    .s_axil_arvalid  (hls_q_arvalid           ),
    .s_axil_arready  (hls_q_arready           ),
    .s_axil_rdata    (hls_q_rdata             ),
    .s_axil_rresp    (hls_q_rresp             ),
    .s_axil_rvalid   (hls_q_rvalid            ),
    .s_axil_rready   (hls_q_rready            ),
    .m_axi_awid      (lab9_io_awid            ),
    .m_axi_awaddr    (lab9_io_awaddr          ),
    .m_axi_awlen     (lab9_io_awlen           ),
    .m_axi_awsize    (lab9_io_awsize          ),
    .m_axi_awburst   (lab9_io_awburst         ),
    .m_axi_awvalid   (lab9_io_awvalid         ),
    .m_axi_awready   (lab9_io_awready         ),
    .m_axi_wdata     (lab9_io_wdata           ),
    .m_axi_wstrb     (lab9_io_wstrb           ),
    .m_axi_wlast     (lab9_io_wlast           ),
    .m_axi_wvalid    (lab9_io_wvalid          ),
    .m_axi_wready    (lab9_io_wready          ),
    .m_axi_bid       (lab9_io_bid             ),
    .m_axi_bresp     (lab9_io_bresp           ),
    .m_axi_bvalid    (lab9_io_bvalid          ),
    .m_axi_bready    (lab9_io_bready          ),
    .m_axi_arid      (lab9_io_arid            ),
    .m_axi_araddr    (lab9_io_araddr          ),
    .m_axi_arlen     (lab9_io_arlen           ),
    .m_axi_arsize    (lab9_io_arsize          ),
    .m_axi_arburst   (lab9_io_arburst         ),
    .m_axi_arvalid   (lab9_io_arvalid         ),
    .m_axi_arready   (lab9_io_arready         ),
    .m_axi_rid       (lab9_io_rid             ),
    .m_axi_rdata     (lab9_io_rdata           ),
    .m_axi_rresp     (lab9_io_rresp           ),
    .m_axi_rlast     (lab9_io_rlast           ),
    .m_axi_rvalid    (lab9_io_rvalid          ),
    .m_axi_rready    (lab9_io_rready          ),
    .w_arvalid       (lab9_w_arvalid          ),
    .w_arready       (lab9_w_arready          ),
    .w_araddr        (lab9_w_araddr           ),
    .w_arlen         (lab9_w_arlen            ),
    .w_arsize        (lab9_w_arsize           ),
    .w_arburst       (lab9_w_arburst          ),
    .w_rvalid        (lab9_w_rvalid           ),
    .w_rready        (lab9_w_rready           ),
    .w_rdata         (lab9_w_rdata            ),
    .w_rlast         (lab9_w_rlast            ),
    .w_rresp         (lab9_w_rresp            )
  );

  // SLR0-side register slice so the SLR0->SLR1 crossing into U_LAB9_IO_SLR_REG is 0-LUT FF-to-FF
  axi_register_slice U_LAB9_IO_SLR0_REG
  (
    .aclk           (clk_main_a0             ),
    .aresetn        (mstr_sync_rst_n         ),
    .s_axi_awid     (lab9_io_awid            ),
    .s_axi_awaddr   (lab9_io_awaddr          ),
    .s_axi_awlen    (lab9_io_awlen           ),
    .s_axi_awsize   (lab9_io_awsize          ),
    .s_axi_awburst  (lab9_io_awburst         ),
    .s_axi_awlock   (`DEF_AXLOCK             ),
    .s_axi_awcache  (`DEF_AXCACHE            ),
    .s_axi_awprot   (`DEF_AXPROT             ),
    .s_axi_awregion (`DEF_AXREGION           ),
    .s_axi_awqos    (`DEF_AXQOS              ),
    .s_axi_awvalid  (lab9_io_awvalid         ),
    .s_axi_awready  (lab9_io_awready         ),
    .s_axi_wdata    (lab9_io_wdata           ),
    .s_axi_wstrb    (lab9_io_wstrb           ),
    .s_axi_wlast    (lab9_io_wlast           ),
    .s_axi_wvalid   (lab9_io_wvalid          ),
    .s_axi_wready   (lab9_io_wready          ),
    .s_axi_bid      (lab9_io_bid             ),
    .s_axi_bresp    (lab9_io_bresp           ),
    .s_axi_bvalid   (lab9_io_bvalid          ),
    .s_axi_bready   (lab9_io_bready          ),
    .s_axi_arid     (lab9_io_arid            ),
    .s_axi_araddr   (lab9_io_araddr          ),
    .s_axi_arlen    (lab9_io_arlen           ),
    .s_axi_arsize   (lab9_io_arsize          ),
    .s_axi_arburst  (lab9_io_arburst         ),
    .s_axi_arlock   (`DEF_AXLOCK             ),
    .s_axi_arcache  (`DEF_AXCACHE            ),
    .s_axi_arprot   (`DEF_AXPROT             ),
    .s_axi_arregion (`DEF_AXREGION           ),
    .s_axi_arqos    (`DEF_AXQOS              ),
    .s_axi_arvalid  (lab9_io_arvalid         ),
    .s_axi_arready  (lab9_io_arready         ),
    .s_axi_rid      (lab9_io_rid             ),
    .s_axi_rdata    (lab9_io_rdata           ),
    .s_axi_rresp    (lab9_io_rresp           ),
    .s_axi_rlast    (lab9_io_rlast           ),
    .s_axi_rvalid   (lab9_io_rvalid          ),
    .s_axi_rready   (lab9_io_rready          ),
    .m_axi_awid     (lab9_ioq_awid           ),
    .m_axi_awaddr   (lab9_ioq_awaddr         ),
    .m_axi_awlen    (lab9_ioq_awlen          ),
    .m_axi_awsize   (lab9_ioq_awsize         ),
    .m_axi_awburst  (lab9_ioq_awburst        ),
    .m_axi_awlock   (                        ),
    .m_axi_awcache  (                        ),
    .m_axi_awprot   (                        ),
    .m_axi_awregion (                        ),
    .m_axi_awqos    (                        ),
    .m_axi_awvalid  (lab9_ioq_awvalid        ),
    .m_axi_awready  (lab9_ioq_awready        ),
    .m_axi_wdata    (lab9_ioq_wdata          ),
    .m_axi_wstrb    (lab9_ioq_wstrb          ),
    .m_axi_wlast    (lab9_ioq_wlast          ),
    .m_axi_wvalid   (lab9_ioq_wvalid         ),
    .m_axi_wready   (lab9_ioq_wready         ),
    .m_axi_bid      (lab9_ioq_bid            ),
    .m_axi_bresp    (lab9_ioq_bresp          ),
    .m_axi_bvalid   (lab9_ioq_bvalid         ),
    .m_axi_bready   (lab9_ioq_bready         ),
    .m_axi_arid     (lab9_ioq_arid           ),
    .m_axi_araddr   (lab9_ioq_araddr         ),
    .m_axi_arlen    (lab9_ioq_arlen          ),
    .m_axi_arsize   (lab9_ioq_arsize         ),
    .m_axi_arburst  (lab9_ioq_arburst        ),
    .m_axi_arlock   (                        ),
    .m_axi_arcache  (                        ),
    .m_axi_arprot   (                        ),
    .m_axi_arregion (                        ),
    .m_axi_arqos    (                        ),
    .m_axi_arvalid  (lab9_ioq_arvalid        ),
    .m_axi_arready  (lab9_ioq_arready        ),
    .m_axi_rid      (lab9_ioq_rid            ),
    .m_axi_rdata    (lab9_ioq_rdata          ),
    .m_axi_rresp    (lab9_ioq_rresp          ),
    .m_axi_rlast    (lab9_ioq_rlast          ),
    .m_axi_rvalid   (lab9_ioq_rvalid         ),
    .m_axi_rready   (lab9_ioq_rready         )
  );

  // SLR1-side register slice receiving pure FF-to-FF SLR0->SLR1 bus -> cl_axi_mstr_bus
  axi_register_slice U_LAB9_IO_SLR_REG
  (
    .aclk           (clk_main_a0             ),
    .aresetn        (mstr_sync_rst_n         ),
    .s_axi_awid     (lab9_ioq_awid           ),
    .s_axi_awaddr   (lab9_ioq_awaddr         ),
    .s_axi_awlen    (lab9_ioq_awlen          ),
    .s_axi_awsize   (lab9_ioq_awsize         ),
    .s_axi_awburst  (lab9_ioq_awburst        ),
    .s_axi_awlock   (`DEF_AXLOCK             ),
    .s_axi_awcache  (`DEF_AXCACHE            ),
    .s_axi_awprot   (`DEF_AXPROT             ),
    .s_axi_awregion (`DEF_AXREGION           ),
    .s_axi_awqos    (`DEF_AXQOS              ),
    .s_axi_awvalid  (lab9_ioq_awvalid        ),
    .s_axi_awready  (lab9_ioq_awready        ),
    .s_axi_wdata    (lab9_ioq_wdata          ),
    .s_axi_wstrb    (lab9_ioq_wstrb          ),
    .s_axi_wlast    (lab9_ioq_wlast          ),
    .s_axi_wvalid   (lab9_ioq_wvalid         ),
    .s_axi_wready   (lab9_ioq_wready         ),
    .s_axi_bid      (lab9_ioq_bid            ),
    .s_axi_bresp    (lab9_ioq_bresp          ),
    .s_axi_bvalid   (lab9_ioq_bvalid         ),
    .s_axi_bready   (lab9_ioq_bready         ),
    .s_axi_arid     (lab9_ioq_arid           ),
    .s_axi_araddr   (lab9_ioq_araddr         ),
    .s_axi_arlen    (lab9_ioq_arlen          ),
    .s_axi_arsize   (lab9_ioq_arsize         ),
    .s_axi_arburst  (lab9_ioq_arburst        ),
    .s_axi_arlock   (`DEF_AXLOCK             ),
    .s_axi_arcache  (`DEF_AXCACHE            ),
    .s_axi_arprot   (`DEF_AXPROT             ),
    .s_axi_arregion (`DEF_AXREGION           ),
    .s_axi_arqos    (`DEF_AXQOS              ),
    .s_axi_arvalid  (lab9_ioq_arvalid        ),
    .s_axi_arready  (lab9_ioq_arready        ),
    .s_axi_rid      (lab9_ioq_rid            ),
    .s_axi_rdata    (lab9_ioq_rdata          ),
    .s_axi_rresp    (lab9_ioq_rresp          ),
    .s_axi_rlast    (lab9_ioq_rlast          ),
    .s_axi_rvalid   (lab9_ioq_rvalid         ),
    .s_axi_rready   (lab9_ioq_rready         ),
    .m_axi_awid     (cl_axi_mstr_bus.awid    ),
    .m_axi_awaddr   (cl_axi_mstr_bus.awaddr  ),
    .m_axi_awlen    (cl_axi_mstr_bus.awlen   ),
    .m_axi_awsize   (cl_axi_mstr_bus.awsize  ),
    .m_axi_awburst  (cl_axi_mstr_bus.awburst ),
    .m_axi_awlock   (                        ),
    .m_axi_awcache  (                        ),
    .m_axi_awprot   (                        ),
    .m_axi_awregion (                        ),
    .m_axi_awqos    (                        ),
    .m_axi_awvalid  (cl_axi_mstr_bus.awvalid ),
    .m_axi_awready  (cl_axi_mstr_bus.awready ),
    .m_axi_wdata    (cl_axi_mstr_bus.wdata   ),
    .m_axi_wstrb    (cl_axi_mstr_bus.wstrb   ),
    .m_axi_wlast    (cl_axi_mstr_bus.wlast   ),
    .m_axi_wvalid   (cl_axi_mstr_bus.wvalid  ),
    .m_axi_wready   (cl_axi_mstr_bus.wready  ),
    .m_axi_bid      (cl_axi_mstr_bus.bid     ),
    .m_axi_bresp    (cl_axi_mstr_bus.bresp   ),
    .m_axi_bvalid   (cl_axi_mstr_bus.bvalid  ),
    .m_axi_bready   (cl_axi_mstr_bus.bready  ),
    .m_axi_arid     (cl_axi_mstr_bus.arid    ),
    .m_axi_araddr   (cl_axi_mstr_bus.araddr  ),
    .m_axi_arlen    (cl_axi_mstr_bus.arlen   ),
    .m_axi_arsize   (cl_axi_mstr_bus.arsize  ),
    .m_axi_arburst  (cl_axi_mstr_bus.arburst ),
    .m_axi_arlock   (                        ),
    .m_axi_arcache  (                        ),
    .m_axi_arprot   (                        ),
    .m_axi_arregion (                        ),
    .m_axi_arqos    (                        ),
    .m_axi_arvalid  (cl_axi_mstr_bus.arvalid ),
    .m_axi_arready  (cl_axi_mstr_bus.arready ),
    .m_axi_rid      (cl_axi_mstr_bus.rid     ),
    .m_axi_rdata    (cl_axi_mstr_bus.rdata   ),
    .m_axi_rresp    (cl_axi_mstr_bus.rresp   ),
    .m_axi_rlast    (cl_axi_mstr_bus.rlast   ),
    .m_axi_rvalid   (cl_axi_mstr_bus.rvalid  ),
    .m_axi_rready   (cl_axi_mstr_bus.rready  )
  );
"""

HBM_EXTRA_PORTS_DECL = r""",
  // ---- lab09_hbm_gemv: 4 dedicated 512-bit read-only weight masters -> HBM Ports 1..4 (AXI_14..AXI_11)
  input  logic [3:0]        w_arvalid,
  output logic [3:0]        w_arready,
  input  logic [3:0][63:0]  w_araddr,
  input  logic [3:0][7:0]   w_arlen,
  input  logic [3:0][2:0]   w_arsize,
  input  logic [3:0][1:0]   w_arburst,
  output logic [3:0]        w_rvalid,
  input  logic [3:0]        w_rready,
  output logic [3:0][511:0] w_rdata,
  output logic [3:0]        w_rlast,
  output logic [3:0][1:0]   w_rresp
"""

HBM_EXTRA_CONV_GEN = r"""
  // ---- lab09_hbm_gemv: 4 parallel 250MHz 512b AXI4 -> 450MHz 256b AXI3 converters into HBM ports 1..4
  for (genvar wp = 0; wp < 4; wp++) begin : g_lab9_w_hbm
    logic [63:0]  w_q_araddr;
    logic [7:0]   w_q_arlen;
    logic [2:0]   w_q_arsize;
    logic [1:0]   w_q_arburst;
    logic         w_q_arvalid, w_q_arready;
    logic [511:0] w_q_rdata;
    logic [1:0]   w_q_rresp;
    logic         w_q_rlast, w_q_rvalid, w_q_rready;

    axi_register_slice u_w_reg_250 (
      .aclk           (clk),
      .aresetn        (rst_n),
      .s_axi_awid     (16'd0),
      .s_axi_awaddr   (64'd0),
      .s_axi_awlen    (8'd0),
      .s_axi_awsize   (3'd6),
      .s_axi_awburst  (2'b01),
      .s_axi_awlock   (`DEF_AXLOCK),
      .s_axi_awcache  (`DEF_AXCACHE),
      .s_axi_awprot   (`DEF_AXPROT),
      .s_axi_awregion (`DEF_AXREGION),
      .s_axi_awqos    (`DEF_AXQOS),
      .s_axi_awvalid  (1'b0),
      .s_axi_awready  (),
      .s_axi_wdata    (512'd0),
      .s_axi_wstrb    (64'd0),
      .s_axi_wlast    (1'b0),
      .s_axi_wvalid   (1'b0),
      .s_axi_wready   (),
      .s_axi_bid      (),
      .s_axi_bresp    (),
      .s_axi_bvalid   (),
      .s_axi_bready   (1'b1),
      .s_axi_arid     (16'd0),
      .s_axi_araddr   (w_araddr[wp]),
      .s_axi_arlen    (w_arlen[wp]),
      .s_axi_arsize   (w_arsize[wp]),
      .s_axi_arburst  (w_arburst[wp]),
      .s_axi_arlock   (`DEF_AXLOCK),
      .s_axi_arcache  (`DEF_AXCACHE),
      .s_axi_arprot   (`DEF_AXPROT),
      .s_axi_arregion (`DEF_AXREGION),
      .s_axi_arqos    (`DEF_AXQOS),
      .s_axi_arvalid  (w_arvalid[wp]),
      .s_axi_arready  (w_arready[wp]),
      .s_axi_rid      (),
      .s_axi_rdata    (w_rdata[wp]),
      .s_axi_rresp    (w_rresp[wp]),
      .s_axi_rlast    (w_rlast[wp]),
      .s_axi_rvalid   (w_rvalid[wp]),
      .s_axi_rready   (w_rready[wp]),

      .m_axi_awid     (),
      .m_axi_awaddr   (),
      .m_axi_awlen    (),
      .m_axi_awsize   (),
      .m_axi_awburst  (),
      .m_axi_awlock   (),
      .m_axi_awcache  (),
      .m_axi_awprot   (),
      .m_axi_awregion (),
      .m_axi_awqos    (),
      .m_axi_awvalid  (),
      .m_axi_awready  (1'b1),
      .m_axi_wdata    (),
      .m_axi_wstrb    (),
      .m_axi_wlast    (),
      .m_axi_wvalid   (),
      .m_axi_wready   (1'b1),
      .m_axi_bid      (16'd0),
      .m_axi_bresp    (2'b00),
      .m_axi_bvalid   (1'b0),
      .m_axi_bready   (),
      .m_axi_arid     (),
      .m_axi_araddr   (w_q_araddr),
      .m_axi_arlen    (w_q_arlen),
      .m_axi_arsize   (w_q_arsize),
      .m_axi_arburst  (w_q_arburst),
      .m_axi_arlock   (),
      .m_axi_arcache  (),
      .m_axi_arprot   (),
      .m_axi_arregion (),
      .m_axi_arqos    (),
      .m_axi_arvalid  (w_q_arvalid),
      .m_axi_arready  (w_q_arready),
      .m_axi_rid      (16'd0),
      .m_axi_rdata    (w_q_rdata),
      .m_axi_rresp    (w_q_rresp),
      .m_axi_rlast    (w_q_rlast),
      .m_axi_rvalid   (w_q_rvalid),
      .m_axi_rready   (w_q_rready)
    );

    logic [29:0]  w_dummy_ar, w_dummy_aw;
    logic [33:0]  a3_araddr, a3_awaddr;
    logic [1:0]   a3_arburst, a3_awburst, a3_rresp, a3_bresp;
    logic [3:0]   a3_arlen, a3_awlen;
    logic [2:0]   a3_arsize, a3_awsize;
    logic         a3_arvalid, a3_arready, a3_awvalid, a3_awready;
    logic [255:0] a3_rdata, a3_wdata;
    logic [31:0]  a3_wstrb;
    logic         a3_rlast, a3_rvalid, a3_rready, a3_wlast, a3_wvalid, a3_wready, a3_bvalid, a3_bready;

    cl_axi_sc_1x1_wrapper u_w_conv_1x1 (
      .aclk_250       (clk),
      .aresetn_250    (rst_n),
      .aclk_450       (axi_clk),
      .AXI4_araddr    (w_q_araddr),
      .AXI4_arburst   (w_q_arburst),
      .AXI4_arcache   (`DEF_AXCACHE),
      .AXI4_arid      (16'd0),
      .AXI4_arlen     (w_q_arlen),
      .AXI4_arlock    (`DEF_AXLOCK),
      .AXI4_arprot    (`DEF_AXPROT),
      .AXI4_arqos     (`DEF_AXQOS),
      .AXI4_arready   (w_q_arready),
      .AXI4_arsize    (w_q_arsize),
      .AXI4_arvalid   (w_q_arvalid),
      .AXI4_awaddr    (64'd0),
      .AXI4_awburst   (2'b01),
      .AXI4_awcache   (`DEF_AXCACHE),
      .AXI4_awid      (16'd0),
      .AXI4_awlen     (8'd0),
      .AXI4_awlock    (`DEF_AXLOCK),
      .AXI4_awprot    (`DEF_AXPROT),
      .AXI4_awqos     (`DEF_AXQOS),
      .AXI4_awready   (),
      .AXI4_awsize    (3'd6),
      .AXI4_awvalid   (1'b0),
      .AXI4_bid       (),
      .AXI4_bready    (1'b1),
      .AXI4_bresp     (),
      .AXI4_bvalid    (),
      .AXI4_rdata     (w_q_rdata),
      .AXI4_rid       (),
      .AXI4_rlast     (w_q_rlast),
      .AXI4_rready    (w_q_rready),
      .AXI4_rresp     (w_q_rresp),
      .AXI4_rvalid    (w_q_rvalid),
      .AXI4_wdata     (512'd0),
      .AXI4_wlast     (1'b0),
      .AXI4_wready    (),
      .AXI4_wstrb     (64'd0),
      .AXI4_wvalid    (1'b0),

      .AXI3_araddr    ({w_dummy_ar, a3_araddr}),
      .AXI3_arburst   (a3_arburst),
      .AXI3_arcache   (),
      .AXI3_arlen     (a3_arlen),
      .AXI3_arlock    (),
      .AXI3_arprot    (),
      .AXI3_arqos     (),
      .AXI3_arready   (a3_arready),
      .AXI3_arsize    (a3_arsize),
      .AXI3_arvalid   (a3_arvalid),
      .AXI3_awaddr    ({w_dummy_aw, a3_awaddr}),
      .AXI3_awburst   (a3_awburst),
      .AXI3_awcache   (),
      .AXI3_awlen     (a3_awlen),
      .AXI3_awlock    (),
      .AXI3_awprot    (),
      .AXI3_awqos     (),
      .AXI3_awready   (a3_awready),
      .AXI3_awsize    (a3_awsize),
      .AXI3_awvalid   (a3_awvalid),
      .AXI3_bready    (a3_bready),
      .AXI3_bresp     (a3_bresp),
      .AXI3_bvalid    (a3_bvalid),
      .AXI3_rdata     (a3_rdata),
      .AXI3_rlast     (a3_rlast),
      .AXI3_rready    (a3_rready),
      .AXI3_rresp     (a3_rresp),
      .AXI3_rvalid    (a3_rvalid),
      .AXI3_wdata     (a3_wdata),
      .AXI3_wlast     (a3_wlast),
      .AXI3_wready    (a3_wready),
      .AXI3_wstrb     (a3_wstrb),
      .AXI3_wvalid    (a3_wvalid)
    );

    cl_axi3_256b_reg_slice u_w_reg_450 (
      .aclk           (axi_clk),
      .aresetn        (axi_rst_n),
      .s_axi_awid     (6'd0),
      .s_axi_awaddr   (a3_awaddr),
      .s_axi_awlen    (a3_awlen),
      .s_axi_awsize   (a3_awsize),
      .s_axi_awburst  (a3_awburst),
      .s_axi_awlock   ({2{`DEF_AXLOCK}}),
      .s_axi_awcache  (`DEF_AXCACHE),
      .s_axi_awprot   (`DEF_AXPROT),
      .s_axi_awqos    (`DEF_AXQOS),
      .s_axi_awvalid  (a3_awvalid),
      .s_axi_awready  (a3_awready),
      .s_axi_wid      (6'd0),
      .s_axi_wdata    (a3_wdata),
      .s_axi_wstrb    (a3_wstrb),
      .s_axi_wlast    (a3_wlast),
      .s_axi_wvalid   (a3_wvalid),
      .s_axi_wready   (a3_wready),
      .s_axi_bid      (),
      .s_axi_bresp    (a3_bresp),
      .s_axi_bvalid   (a3_bvalid),
      .s_axi_bready   (a3_bready),
      .s_axi_arid     (6'd0),
      .s_axi_araddr   (a3_araddr),
      .s_axi_arlen    (a3_arlen),
      .s_axi_arsize   (a3_arsize),
      .s_axi_arburst  (a3_arburst),
      .s_axi_arlock   ({2{`DEF_AXLOCK}}),
      .s_axi_arcache  (`DEF_AXCACHE),
      .s_axi_arprot   (`DEF_AXPROT),
      .s_axi_arqos    (`DEF_AXQOS),
      .s_axi_arvalid  (a3_arvalid),
      .s_axi_arready  (a3_arready),
      .s_axi_rid      (),
      .s_axi_rdata    (a3_rdata),
      .s_axi_rresp    (a3_rresp),
      .s_axi_rlast    (a3_rlast),
      .s_axi_rvalid   (a3_rvalid),
      .s_axi_rready   (a3_rready),

      .m_axi_awid     (hbm_awid[wp + 1]),
      .m_axi_awaddr   (hbm_awaddr[wp + 1]),
      .m_axi_awlen    (hbm_awlen[wp + 1]),
      .m_axi_awsize   (hbm_awsize[wp + 1]),
      .m_axi_awburst  (hbm_awburst[wp + 1]),
      .m_axi_awlock   (),
      .m_axi_awcache  (),
      .m_axi_awprot   (),
      .m_axi_awqos    (),
      .m_axi_awvalid  (hbm_awvalid[wp + 1]),
      .m_axi_awready  (hbm_awready[wp + 1]),
      .m_axi_wid      (),
      .m_axi_wdata    (hbm_wdata[wp + 1]),
      .m_axi_wstrb    (hbm_wstrb[wp + 1]),
      .m_axi_wlast    (hbm_wlast[wp + 1]),
      .m_axi_wvalid   (hbm_wvalid[wp + 1]),
      .m_axi_wready   (hbm_wready[wp + 1]),
      .m_axi_bid      (hbm_bid[wp + 1]),
      .m_axi_bresp    (hbm_bresp[wp + 1]),
      .m_axi_bvalid   (hbm_bvalid[wp + 1]),
      .m_axi_bready   (hbm_bready[wp + 1]),
      .m_axi_arid     (hbm_arid[wp + 1]),
      .m_axi_araddr   (hbm_araddr[wp + 1]),
      .m_axi_arlen    (hbm_arlen[wp + 1]),
      .m_axi_arsize   (hbm_arsize[wp + 1]),
      .m_axi_arburst  (hbm_arburst[wp + 1]),
      .m_axi_arlock   (),
      .m_axi_arcache  (),
      .m_axi_arprot   (),
      .m_axi_arqos    (),
      .m_axi_arvalid  (hbm_arvalid[wp + 1]),
      .m_axi_arready  (hbm_arready[wp + 1]),
      .m_axi_rid      (hbm_rid[wp + 1]),
      .m_axi_rdata    (hbm_rdata[wp + 1]),
      .m_axi_rresp    (hbm_rresp[wp + 1]),
      .m_axi_rlast    (hbm_rlast[wp + 1]),
      .m_axi_rvalid   (hbm_rvalid[wp + 1]),
      .m_axi_rready   (hbm_rready[wp + 1])
    );
  end
"""


def main() -> None:
    cl_dir = Path(sys.argv[1] if len(sys.argv) > 1 else os.environ.get("CL_DIR", "")).resolve()
    top = cl_dir / "design" / "cl_dram_hbm_dma.sv"
    hbm = cl_dir / "design" / "cl_hbm_axi4.sv"
    defs = cl_dir / "design" / "cl_dram_dma_defines.vh"
    if not top.exists() or not hbm.exists():
        sys.exit(f"ERROR: {top} or {hbm} not found. Point CL_DIR at a clean cl_dram_hbm_dma copy.")

    # 1. Copy Lab 9 RTL files into design/
    design_dir = cl_dir / "design"
    for f in RTL_FILES:
        shutil.copy(f, design_dir / f.name)
    print(f"copied {len(RTL_FILES)} Lab 9 RTL files -> design/")

    # 2. Disable virtual JTAG debug ILAs/VIOs
    dsrc = defs.read_text()
    if "//`define DISABLE_VJTAG_DEBUG" in dsrc:
        defs.write_text(dsrc.replace("//`define DISABLE_VJTAG_DEBUG", "`define DISABLE_VJTAG_DEBUG", 1))
        print("cl_dram_dma_defines.vh: enabled DISABLE_VJTAG_DEBUG")

    # 3. Patch cl_hbm_axi4.sv to expose 4 extra 512b read ports (NUM_OF_HBM_PORTS = 5)
    hsrc = hbm.read_text()
    if "g_lab9_w_hbm" in hsrc:
        print("cl_hbm_axi4.sv: already patched")
    else:
        hsrc = hsrc.replace(
            "  output logic          o_hbm_ready           // output HBM Init Ready\n);",
            "  output logic          o_hbm_ready" + HBM_EXTRA_PORTS_DECL + ");",
            1,
        )
        hsrc = hsrc.replace("localparam NUM_OF_HBM_PORTS = 1;", "localparam NUM_OF_HBM_PORTS = 5;", 1)
        anchor = "  cl_hbm_wrapper\n  #("
        if anchor not in hsrc:
            sys.exit("ERROR: could not find cl_hbm_wrapper anchor in cl_hbm_axi4.sv")
        hsrc = hsrc.replace(anchor, HBM_EXTRA_CONV_GEN + "\n" + anchor, 1)
        hbm.write_text(hsrc)
        print("cl_hbm_axi4.sv: expanded NUM_OF_HBM_PORTS=5 with 4x 512b->256b HBM converters")

    # 4. Patch cl_dram_hbm_dma.sv
    src = top.read_text()
    if "U_LAB9_HBM_F2" in src:
        print("cl_dram_hbm_dma.sv: already patched")
    else:
        mstr_pat = re.compile(r"[ \t]*cl_dram_dma_axi_mstr\s+CL_DRAM_DMA_AXI_MSTR\s*\(.*?\);\s*", re.S)
        src, n1 = mstr_pat.subn(WRAPPER_INST_SNIPPET + "\n", src, count=1)
        if n1 != 1:
            sys.exit("ERROR: could not find CL_DRAM_DMA_AXI_MSTR instantiation (start from a clean cl_dram_hbm_dma!)")

        ocl_pat = re.compile(
            r"[ \t]*assign\s+sh_ocl_bus\.awvalid\s*=.*?assign\s+sh_ocl_bus\.rready\s*=\s*ocl_cl_rready\s*;\s*",
            re.S,
        )
        src, n2 = ocl_pat.subn(OCL_SPLIT_SNIPPET + "\n", src, count=1)
        if n2 != 1:
            sys.exit("ERROR: could not find sh_ocl_bus assignments")

        src = re.sub(r"^[ \t]*logic[ \t]+ocl_sync_rst_n;[ \t]*\n", "", src, count=1, flags=re.M)

        hbm_port_anchor = "    .o_hbm_ready            (hbm_ready                )\n  );"
        hbm_port_repl = (
            "    .o_hbm_ready            (hbm_ready                ),\n"
            "    .w_arvalid              (lab9_w_arvalid           ),\n"
            "    .w_arready              (lab9_w_arready           ),\n"
            "    .w_araddr               (lab9_w_araddr            ),\n"
            "    .w_arlen                (lab9_w_arlen             ),\n"
            "    .w_arsize               (lab9_w_arsize            ),\n"
            "    .w_arburst              (lab9_w_arburst           ),\n"
            "    .w_rvalid               (lab9_w_rvalid            ),\n"
            "    .w_rready               (lab9_w_rready            ),\n"
            "    .w_rdata                (lab9_w_rdata             ),\n"
            "    .w_rlast                (lab9_w_rlast             ),\n"
            "    .w_rresp                (lab9_w_rresp             )\n"
            "  );"
        )
        if hbm_port_anchor not in src:
            sys.exit("ERROR: could not find CL_HBM o_hbm_ready port in cl_dram_hbm_dma.sv")
        src = src.replace(hbm_port_anchor, hbm_port_repl, 1)
        top.write_text(src)
        print("cl_dram_hbm_dma.sv: patched OCL splitter, U_LAB9_HBM_F2, and 4x HBM ports")

    # 5. Register Lab 9 RTL files in verif/scripts/top.*.f
    extra_lines = [f"${{CL_DIR}}/design/{f.name}" for f in RTL_FILES]
    block = "\n".join(extra_lines) + "\n"
    for flist_name in ("top.xsim.f", "top.vcs.f", "top.questa.f"):
        flist = cl_dir / "verif" / "scripts" / flist_name
        if flist.exists() and "gemv_hbm_f2_wrapper.sv" not in flist.read_text():
            ftxt = flist.read_text()
            anchor = "${CL_DIR}/design/cl_dram_hbm_dma.sv"
            if anchor in ftxt:
                flist.write_text(ftxt.replace(anchor, block + anchor, 1))
                print(f"{flist_name}: added {len(extra_lines)} Lab 9 entries")

    # 6. Patch build/scripts/encrypt.tcl
    enc = cl_dir / "build" / "scripts" / "encrypt.tcl"
    if enc.exists():
        esrc = enc.read_text()
        marker = "# ---- lab09_hbm_gemv: copy Lab 9 RTL"
        if marker not in esrc:
            anchor = "# Make sure files have write permissions for the encryption"
            fnames = " ".join(f.name for f in RTL_FILES)
            snippet = (
                f"{marker}\n"
                f"foreach f [list {fnames}] {{\n"
                "  file copy -force $CL_DIR/design/$f $src_post_enc_dir\n"
                "}\n\n"
            )
            if anchor in esrc:
                enc.write_text(esrc.replace(anchor, snippet + anchor, 1))
                print("encrypt.tcl: added Lab 9 RTL copies -> $src_post_enc_dir")

    # 7. Patch build/constraints/xdma_shell_cl_pnr_user.xdc:
    #    - Give Lab 9 compute + SLR0 slices a child pblock in upper SLR0 (Y1..Y3), keeping
    #      Y0 (CLOCKREGION_X0Y0:CLOCKREGION_X7Y0) 100% dedicated to CL_HBM's 450 MHz converters!
    #    - Place U_LAB9_IO_SLR_REG in SLR1 (0-LUT FF-to-FF crossing from U_LAB9_IO_SLR0_REG).
    #    - Fix AWS's CL_TST_DDR_B typo -> CL_TST_DDRB so DDRB tester stays in SLR0.
    xdc = cl_dir / "build" / "constraints" / "xdma_shell_cl_pnr_user.xdc"
    if xdc.exists():
        xsrc = xdc.read_text()
        if "pblock_CL_LAB9_SLR0" not in xsrc:
            xsrc = xsrc.replace(
                "WRAPPER/CL/CL_DRAM_DMA_AXI_MSTR",
                "WRAPPER/CL/U_LAB9_IO_SLR_REG",
                1,
            )
            xsrc = xsrc.replace(
                "WRAPPER/CL/CL_DMA_PCIS_SLV/CL_TST_DDR_B",
                "WRAPPER/CL/CL_DMA_PCIS_SLV/CL_TST_DDRB",
                1,
            )
            xsrc += (
                "\n# Lab 9 HBM2 GEMV: upper SLR0 (Y1..Y3), keeping Y0 exclusive to 450 MHz CL_HBM\n"
                "create_pblock pblock_CL_LAB9_SLR0\n"
                "resize_pblock pblock_CL_LAB9_SLR0 -add {CLOCKREGION_X0Y1:CLOCKREGION_X3Y3}\n"
                "resize_pblock pblock_CL_LAB9_SLR0 -add {CLOCKREGION_X4Y3:CLOCKREGION_X4Y3}\n"
                "resize_pblock pblock_CL_LAB9_SLR0 -add {CLOCKREGION_X5Y1:CLOCKREGION_X5Y3}\n"
                "set_property parent pblock_CL_SLR0 [get_pblocks pblock_CL_LAB9_SLR0]\n"
                "add_cells_to_pblock pblock_CL_LAB9_SLR0 [get_cells [list WRAPPER/CL/U_LAB9_HBM_F2 \\\n"
                "                                                         WRAPPER/CL/U_LAB9_IO_SLR0_REG \\\n"
                "                                                         WRAPPER/CL/U_LAB9_OCL_SLR0_REG ]]\n"
            )
            xdc.write_text(xsrc)
            print("xdma_shell_cl_pnr_user.xdc: pinned Lab 9 to upper SLR0 (Y1..Y3), Y0 exclusive to 450 MHz CL_HBM")

    # 8. Copy smoke test and register in Makefile.tests
    tests = cl_dir / "verif" / "tests"
    if tests.exists():
        shutil.copy(HERE / "cl_lab9_hbm_smoke_test.sv", tests / "cl_lab9_hbm_smoke_test.sv")
        mk = cl_dir / "verif" / "scripts" / "Makefile.tests"
        if mk.exists() and "cl_lab9_hbm_smoke_test" not in mk.read_text():
            with open(mk, "a") as f:
                f.write("\ncl_lab9_hbm_smoke_test: TEST=cl_lab9_hbm_smoke_test\ncl_lab9_hbm_smoke_test: all\n")
        print("added verif/tests/cl_lab9_hbm_smoke_test.sv")


if __name__ == "__main__":
    main()
