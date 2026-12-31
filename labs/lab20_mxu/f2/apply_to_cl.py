#!/usr/bin/env python3
"""Patch a fresh AWS F2 cl_dram_hbm_dma example CL into the Lab 10 W4A8 Systolic GEMM CL.

Default build configuration: N = 64 (4,096 DSP48E2 PEs + 64 scale DSP48E2s = 4,160 DSPs,
2.048 TOPS peak @ 250 MHz), SRAM_DEPTH = 4096 (51 URAM288s), USE_DSP = 1.

Architecture on AWS F2 (VU47P, xdma_shell, 250 MHz clk_main_a0, 16 GiB HBM2 @ 450 MHz):
  * Port 0 of cl_hbm_wrapper (AXI_15 / PC15 @ 0x11_E000_0000): unchanged path from cl_axi_sc_2x2
    serving host XDMA (full 16 GiB HBM2 access) + kernel m_axi_io (act & y staging).
  * Port 1 of cl_hbm_wrapper (AXI_14 / PC14 @ 0x11_C000_0000, 512 MiB): 1 dedicated
    250 MHz 512b AXI4 -> 450 MHz 256b AXI3 converter feeding kernel m_axi_w (weights + scales).
  * OCL BAR0 split on addr[12]: 0x0000..0x0FFF -> CL_OCL_SLV (HBM ready @ 0x0300);
    0x1000..0x1FFF -> systolic_gemm_f2_wrapper (ID "LLMA" @ 0x1100, s_axi_control @ 0x1000..0x106C).
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
LAB10 = HERE.parent
ROOT = HERE.parents[2]
RTL_FILES = [
    ROOT / "labs" / "lab09_hbm_gemv" / "rtl" / "axi_rd_dma_512.sv",
    LAB10 / "rtl" / "pe_ws.sv",
    LAB10 / "rtl" / "systolic_gemm.sv",
    LAB10 / "rtl" / "systolic_gemm_core.sv",
    HERE / "systolic_gemm_f2_wrapper.sv",
]

OCL_SPLIT_SNIPPET = r"""  // ---- lab10_systolic_gemm: split OCL BAR0 between CL_OCL_SLV (0x0000) and systolic_gemm_f2_wrapper (0x1000)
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


def make_wrapper_inst_snippet(n: int, sram_depth: int, use_dsp: int) -> str:
    return f"""  // ---- lab10_systolic_gemm: replace cl_dram_dma_axi_mstr with N={n} USE_DSP={use_dsp} systolic GEMM
  logic        hls_aw_got, hls_w_got, hls_aw_sel, hls_wr_active, hls_rd_active, hls_rd_sel;
  logic        hls_s_awvalid, hls_s_awready, hls_s_wvalid, hls_s_wready;
  logic [11:0] hls_s_awaddr, hls_s_araddr;
  logic [31:0] hls_s_wdata, hls_s_rdata;
  logic [3:0]  hls_s_wstrb;
  logic [1:0]  hls_s_bresp, hls_s_rresp;
  logic        hls_s_bvalid, hls_s_bready, hls_s_arvalid, hls_s_arready;
  logic        hls_s_rvalid, hls_s_rready;
  logic        ocl_sync_rst_n;

  // Weight read channel: U_LAB10_SYS_F2 -> U_LAB10_W_SLR_REG (SLR1) -> CL_HBM/u_w_reg_250 (SLR0)
  logic         lab10_w_arvalid, lab10_w_arready, lab10_w_rvalid, lab10_w_rready, lab10_w_rlast;
  logic [63:0]  lab10_w_araddr;
  logic [7:0]   lab10_w_arlen;
  logic [2:0]   lab10_w_arsize;
  logic [1:0]   lab10_w_arburst, lab10_w_rresp;
  logic [511:0] lab10_w_rdata;

  logic         lab10_wq_arvalid, lab10_wq_arready, lab10_wq_rvalid, lab10_wq_rready, lab10_wq_rlast;
  logic [63:0]  lab10_wq_araddr;
  logic [7:0]   lab10_wq_arlen;
  logic [2:0]   lab10_wq_arsize;
  logic [1:0]   lab10_wq_arburst, lab10_wq_rresp;
  logic [511:0] lab10_wq_rdata;

  // I/O staging channel: U_LAB10_SYS_F2 -> U_LAB10_IO_SLR_REG (SLR1) -> cl_axi_mstr_bus
  logic [15:0]  lab10_io_awid, lab10_io_bid, lab10_io_arid, lab10_io_rid;
  logic [63:0]  lab10_io_awaddr, lab10_io_araddr;
  logic [7:0]   lab10_io_awlen, lab10_io_arlen;
  logic [2:0]   lab10_io_awsize, lab10_io_arsize;
  logic [1:0]   lab10_io_awburst, lab10_io_arburst, lab10_io_bresp, lab10_io_rresp;
  logic         lab10_io_awvalid, lab10_io_awready, lab10_io_wlast, lab10_io_wvalid, lab10_io_wready;
  logic         lab10_io_bvalid, lab10_io_bready, lab10_io_arvalid, lab10_io_arready;
  logic         lab10_io_rlast, lab10_io_rvalid, lab10_io_rready;
  logic [511:0] lab10_io_wdata, lab10_io_rdata;
  logic [63:0]  lab10_io_wstrb;

  // Registered OCL AXI4-Lite link for U_LAB10_SYS_F2
  logic [31:0]  hls_q_awaddr, hls_q_araddr, hls_q_wdata, hls_q_rdata;
  logic [3:0]   hls_q_wstrb;
  logic [1:0]   hls_q_bresp, hls_q_rresp;
  logic         hls_q_awvalid, hls_q_awready, hls_q_wvalid, hls_q_wready;
  logic         hls_q_bvalid, hls_q_bready, hls_q_arvalid, hls_q_arready;
  logic         hls_q_rvalid, hls_q_rready;

  axi_register_slice_light U_LAB10_OCL_SLR_REG
  (
    .aclk          (clk_main_a0             ),
    .aresetn       (mstr_sync_rst_n         ),
    .s_axi_awaddr  ({{20'd0, hls_s_awaddr}} ),
    .s_axi_awvalid (hls_s_awvalid           ),
    .s_axi_awready (hls_s_awready           ),
    .s_axi_wdata   (hls_s_wdata             ),
    .s_axi_wstrb   (hls_s_wstrb             ),
    .s_axi_wvalid  (hls_s_wvalid            ),
    .s_axi_wready  (hls_s_wready            ),
    .s_axi_bresp   (hls_s_bresp             ),
    .s_axi_bvalid  (hls_s_bvalid            ),
    .s_axi_bready  (hls_s_bready            ),
    .s_axi_araddr  ({{20'd0, hls_s_araddr}} ),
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

  systolic_gemm_f2_wrapper #(
    .N          ({n}),
    .SRAM_DEPTH ({sram_depth}),
    .USE_DSP    (1'b{use_dsp})
  ) U_LAB10_SYS_F2 (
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
    .m_axi_awid      (lab10_io_awid           ),
    .m_axi_awaddr    (lab10_io_awaddr         ),
    .m_axi_awlen     (lab10_io_awlen          ),
    .m_axi_awsize    (lab10_io_awsize         ),
    .m_axi_awburst   (lab10_io_awburst        ),
    .m_axi_awvalid   (lab10_io_awvalid        ),
    .m_axi_awready   (lab10_io_awready        ),
    .m_axi_wdata     (lab10_io_wdata          ),
    .m_axi_wstrb     (lab10_io_wstrb          ),
    .m_axi_wlast     (lab10_io_wlast          ),
    .m_axi_wvalid    (lab10_io_wvalid         ),
    .m_axi_wready    (lab10_io_wready         ),
    .m_axi_bid       (lab10_io_bid            ),
    .m_axi_bresp     (lab10_io_bresp          ),
    .m_axi_bvalid    (lab10_io_bvalid         ),
    .m_axi_bready    (lab10_io_bready         ),
    .m_axi_arid      (lab10_io_arid           ),
    .m_axi_araddr    (lab10_io_araddr         ),
    .m_axi_arlen     (lab10_io_arlen          ),
    .m_axi_arsize    (lab10_io_arsize         ),
    .m_axi_arburst   (lab10_io_arburst        ),
    .m_axi_arvalid   (lab10_io_arvalid        ),
    .m_axi_arready   (lab10_io_arready        ),
    .m_axi_rid       (lab10_io_rid            ),
    .m_axi_rdata     (lab10_io_rdata          ),
    .m_axi_rresp     (lab10_io_rresp          ),
    .m_axi_rlast     (lab10_io_rlast          ),
    .m_axi_rvalid    (lab10_io_rvalid         ),
    .m_axi_rready    (lab10_io_rready         ),
    .w_arvalid       (lab10_w_arvalid         ),
    .w_arready       (lab10_w_arready         ),
    .w_araddr        (lab10_w_araddr          ),
    .w_arlen         (lab10_w_arlen           ),
    .w_arsize        (lab10_w_arsize          ),
    .w_arburst       (lab10_w_arburst         ),
    .w_rvalid        (lab10_w_rvalid          ),
    .w_rready        (lab10_w_rready          ),
    .w_rdata         (lab10_w_rdata           ),
    .w_rlast         (lab10_w_rlast           ),
    .w_rresp         (lab10_w_rresp           )
  );

  // Register slice isolating m_axi_io onto cl_axi_mstr_bus (SLR1)
  axi_register_slice U_LAB10_IO_SLR_REG
  (
    .aclk           (clk_main_a0             ),
    .aresetn        (mstr_sync_rst_n         ),
    .s_axi_awid     (lab10_io_awid           ),
    .s_axi_awaddr   (lab10_io_awaddr         ),
    .s_axi_awlen    (lab10_io_awlen          ),
    .s_axi_awsize   (lab10_io_awsize         ),
    .s_axi_awburst  (lab10_io_awburst        ),
    .s_axi_awlock   (`DEF_AXLOCK             ),
    .s_axi_awcache  (`DEF_AXCACHE            ),
    .s_axi_awprot   (`DEF_AXPROT             ),
    .s_axi_awregion (`DEF_AXREGION           ),
    .s_axi_awqos    (`DEF_AXQOS              ),
    .s_axi_awvalid  (lab10_io_awvalid        ),
    .s_axi_awready  (lab10_io_awready        ),
    .s_axi_wdata    (lab10_io_wdata          ),
    .s_axi_wstrb    (lab10_io_wstrb          ),
    .s_axi_wlast    (lab10_io_wlast          ),
    .s_axi_wvalid   (lab10_io_wvalid         ),
    .s_axi_wready   (lab10_io_wready         ),
    .s_axi_bid      (lab10_io_bid            ),
    .s_axi_bresp    (lab10_io_bresp          ),
    .s_axi_bvalid   (lab10_io_bvalid         ),
    .s_axi_bready   (lab10_io_bready         ),
    .s_axi_arid     (lab10_io_arid           ),
    .s_axi_araddr   (lab10_io_araddr         ),
    .s_axi_arlen    (lab10_io_arlen          ),
    .s_axi_arsize   (lab10_io_arsize         ),
    .s_axi_arburst  (lab10_io_arburst        ),
    .s_axi_arlock   (`DEF_AXLOCK             ),
    .s_axi_arcache  (`DEF_AXCACHE            ),
    .s_axi_arprot   (`DEF_AXPROT             ),
    .s_axi_arregion (`DEF_AXREGION           ),
    .s_axi_arqos    (`DEF_AXQOS              ),
    .s_axi_arvalid  (lab10_io_arvalid        ),
    .s_axi_arready  (lab10_io_arready        ),
    .s_axi_rid      (lab10_io_rid            ),
    .s_axi_rdata    (lab10_io_rdata          ),
    .s_axi_rresp    (lab10_io_rresp          ),
    .s_axi_rlast    (lab10_io_rlast          ),
    .s_axi_rvalid   (lab10_io_rvalid         ),
    .s_axi_rready   (lab10_io_rready         ),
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

  // Register slice isolating m_axi_w (SLR1) -> CL_HBM/u_w_reg_250 (SLR0)
  axi_register_slice U_LAB10_W_SLR_REG
  (
    .aclk           (clk_main_a0             ),
    .aresetn        (mstr_sync_rst_n         ),
    .s_axi_awid     (16'd0                   ),
    .s_axi_awaddr   (64'd0                   ),
    .s_axi_awlen    (8'd0                    ),
    .s_axi_awsize   (3'd6                    ),
    .s_axi_awburst  (2'b01                   ),
    .s_axi_awlock   (`DEF_AXLOCK             ),
    .s_axi_awcache  (`DEF_AXCACHE            ),
    .s_axi_awprot   (`DEF_AXPROT             ),
    .s_axi_awregion (`DEF_AXREGION           ),
    .s_axi_awqos    (`DEF_AXQOS              ),
    .s_axi_awvalid  (1'b0                    ),
    .s_axi_awready  (                        ),
    .s_axi_wdata    (512'd0                  ),
    .s_axi_wstrb    (64'd0                   ),
    .s_axi_wlast    (1'b0                    ),
    .s_axi_wvalid   (1'b0                    ),
    .s_axi_wready   (                        ),
    .s_axi_bid      (                        ),
    .s_axi_bresp    (                        ),
    .s_axi_bvalid   (                        ),
    .s_axi_bready   (1'b1                    ),
    .s_axi_arid     (16'd0                   ),
    .s_axi_araddr   (lab10_w_araddr          ),
    .s_axi_arlen    (lab10_w_arlen           ),
    .s_axi_arsize   (lab10_w_arsize          ),
    .s_axi_arburst  (lab10_w_arburst         ),
    .s_axi_arlock   (`DEF_AXLOCK             ),
    .s_axi_arcache  (`DEF_AXCACHE            ),
    .s_axi_arprot   (`DEF_AXPROT             ),
    .s_axi_arregion (`DEF_AXREGION           ),
    .s_axi_arqos    (`DEF_AXQOS              ),
    .s_axi_arvalid  (lab10_w_arvalid         ),
    .s_axi_arready  (lab10_w_arready         ),
    .s_axi_rid      (                        ),
    .s_axi_rdata    (lab10_w_rdata           ),
    .s_axi_rresp    (lab10_w_rresp           ),
    .s_axi_rlast    (lab10_w_rlast           ),
    .s_axi_rvalid   (lab10_w_rvalid          ),
    .s_axi_rready   (lab10_w_rready          ),
    .m_axi_awid     (                        ),
    .m_axi_awaddr   (                        ),
    .m_axi_awlen    (                        ),
    .m_axi_awsize   (                        ),
    .m_axi_awburst  (                        ),
    .m_axi_awlock   (                        ),
    .m_axi_awcache  (                        ),
    .m_axi_awprot   (                        ),
    .m_axi_awregion (                        ),
    .m_axi_awqos    (                        ),
    .m_axi_awvalid  (                        ),
    .m_axi_awready  (1'b1                    ),
    .m_axi_wdata    (                        ),
    .m_axi_wstrb    (                        ),
    .m_axi_wlast    (                        ),
    .m_axi_wvalid   (                        ),
    .m_axi_wready   (1'b1                    ),
    .m_axi_bid      (16'd0                   ),
    .m_axi_bresp    (2'b00                   ),
    .m_axi_bvalid   (1'b0                    ),
    .m_axi_bready   (                        ),
    .m_axi_arid     (                        ),
    .m_axi_araddr   (lab10_wq_araddr         ),
    .m_axi_arlen    (lab10_wq_arlen          ),
    .m_axi_arsize   (lab10_wq_arsize         ),
    .m_axi_arburst  (lab10_wq_arburst        ),
    .m_axi_arlock   (                        ),
    .m_axi_arcache  (                        ),
    .m_axi_arprot   (                        ),
    .m_axi_arregion (                        ),
    .m_axi_arqos    (                        ),
    .m_axi_arvalid  (lab10_wq_arvalid        ),
    .m_axi_arready  (lab10_wq_arready        ),
    .m_axi_rid      (16'd0                   ),
    .m_axi_rdata    (lab10_wq_rdata          ),
    .m_axi_rresp    (lab10_wq_rresp          ),
    .m_axi_rlast    (lab10_wq_rlast          ),
    .m_axi_rvalid   (lab10_wq_rvalid         ),
    .m_axi_rready   (lab10_wq_rready         )
  );
"""


HBM_EXTRA_PORTS_DECL = r""",
  // ---- lab10_systolic_gemm: 1 dedicated 512-bit read-only weight master -> HBM Port 1 (AXI_14 / PC14)
  input  logic         w_arvalid,
  output logic         w_arready,
  input  logic [63:0]  w_araddr,
  input  logic [7:0]   w_arlen,
  input  logic [2:0]   w_arsize,
  input  logic [1:0]   w_arburst,
  output logic         w_rvalid,
  input  logic         w_rready,
  output logic [511:0] w_rdata,
  output logic         w_rlast,
  output logic [1:0]   w_rresp
"""

HBM_EXTRA_CONV_GEN = r"""
  // ---- lab10_systolic_gemm: dedicated 250MHz 512b AXI4 -> 450MHz 256b AXI3 converter into HBM port 1
  begin : g_lab10_w_hbm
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
      .s_axi_araddr   (w_araddr),
      .s_axi_arlen    (w_arlen),
      .s_axi_arsize   (w_arsize),
      .s_axi_arburst  (w_arburst),
      .s_axi_arlock   (`DEF_AXLOCK),
      .s_axi_arcache  (`DEF_AXCACHE),
      .s_axi_arprot   (`DEF_AXPROT),
      .s_axi_arregion (`DEF_AXREGION),
      .s_axi_arqos    (`DEF_AXQOS),
      .s_axi_arvalid  (w_arvalid),
      .s_axi_arready  (w_arready),
      .s_axi_rid      (),
      .s_axi_rdata    (w_rdata),
      .s_axi_rresp    (w_rresp),
      .s_axi_rlast    (w_rlast),
      .s_axi_rvalid   (w_rvalid),
      .s_axi_rready   (w_rready),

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

      .m_axi_awid     (hbm_awid[1]),
      .m_axi_awaddr   (hbm_awaddr[1]),
      .m_axi_awlen    (hbm_awlen[1]),
      .m_axi_awsize   (hbm_awsize[1]),
      .m_axi_awburst  (hbm_awburst[1]),
      .m_axi_awlock   (),
      .m_axi_awcache  (),
      .m_axi_awprot   (),
      .m_axi_awqos    (),
      .m_axi_awvalid  (hbm_awvalid[1]),
      .m_axi_awready  (hbm_awready[1]),
      .m_axi_wid      (),
      .m_axi_wdata    (hbm_wdata[1]),
      .m_axi_wstrb    (hbm_wstrb[1]),
      .m_axi_wlast    (hbm_wlast[1]),
      .m_axi_wvalid   (hbm_wvalid[1]),
      .m_axi_wready   (hbm_wready[1]),
      .m_axi_bid      (hbm_bid[1]),
      .m_axi_bresp    (hbm_bresp[1]),
      .m_axi_bvalid   (hbm_bvalid[1]),
      .m_axi_bready   (hbm_bready[1]),
      .m_axi_arid     (hbm_arid[1]),
      .m_axi_araddr   (hbm_araddr[1]),
      .m_axi_arlen    (hbm_arlen[1]),
      .m_axi_arsize   (hbm_arsize[1]),
      .m_axi_arburst  (hbm_arburst[1]),
      .m_axi_arlock   (),
      .m_axi_arcache  (),
      .m_axi_arprot   (),
      .m_axi_arqos    (),
      .m_axi_arvalid  (hbm_arvalid[1]),
      .m_axi_arready  (hbm_arready[1]),
      .m_axi_rid      (hbm_rid[1]),
      .m_axi_rdata    (hbm_rdata[1]),
      .m_axi_rresp    (hbm_rresp[1]),
      .m_axi_rlast    (hbm_rlast[1]),
      .m_axi_rvalid   (hbm_rvalid[1]),
      .m_axi_rready   (hbm_rready[1])
    );
  end
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cl_dir", nargs="?", default=os.environ.get("CL_DIR", ""))
    ap.add_argument("--N", type=int, default=64)
    ap.add_argument("--sram-depth", type=int, default=4096)
    ap.add_argument("--use-dsp", type=int, default=1, choices=(0, 1))
    args = ap.parse_args()

    cl_dir = Path(args.cl_dir).resolve()
    top = cl_dir / "design" / "cl_dram_hbm_dma.sv"
    hbm = cl_dir / "design" / "cl_hbm_axi4.sv"
    defs = cl_dir / "design" / "cl_dram_dma_defines.vh"
    if not top.exists() or not hbm.exists():
        sys.exit(f"ERROR: {top} or {hbm} not found. Point CL_DIR at a clean cl_dram_hbm_dma copy.")

    # 1. Copy Lab 10 RTL files into design/
    design_dir = cl_dir / "design"
    for f in RTL_FILES:
        shutil.copy(f, design_dir / f.name)
    print(f"copied {len(RTL_FILES)} Lab 10 RTL files -> design/")

    # 2. Disable virtual JTAG debug ILAs/VIOs
    dsrc = defs.read_text()
    if "//`define DISABLE_VJTAG_DEBUG" in dsrc:
        defs.write_text(dsrc.replace("//`define DISABLE_VJTAG_DEBUG", "`define DISABLE_VJTAG_DEBUG", 1))
        print("cl_dram_dma_defines.vh: enabled DISABLE_VJTAG_DEBUG")

    # 3. Patch cl_hbm_axi4.sv to expose 1 extra 512b read port (NUM_OF_HBM_PORTS = 2)
    hsrc = hbm.read_text()
    if "g_lab10_w_hbm" in hsrc:
        print("cl_hbm_axi4.sv: already patched")
    else:
        hsrc = hsrc.replace(
            "  output logic          o_hbm_ready           // output HBM Init Ready\n);",
            "  output logic          o_hbm_ready" + HBM_EXTRA_PORTS_DECL + ");",
            1,
        )
        hsrc = hsrc.replace("localparam NUM_OF_HBM_PORTS = 1;", "localparam NUM_OF_HBM_PORTS = 2;", 1)
        anchor = "  cl_hbm_wrapper\n  #("
        if anchor not in hsrc:
            sys.exit("ERROR: could not find cl_hbm_wrapper anchor in cl_hbm_axi4.sv")
        hsrc = hsrc.replace(anchor, HBM_EXTRA_CONV_GEN + "\n" + anchor, 1)
        hbm.write_text(hsrc)
        print("cl_hbm_axi4.sv: expanded NUM_OF_HBM_PORTS=2 with 1x 512b->256b HBM converter")

    # 4. Patch cl_dram_hbm_dma.sv
    src = top.read_text()
    if "U_LAB10_SYS_F2" in src:
        print("cl_dram_hbm_dma.sv: already patched")
    else:
        mstr_pat = re.compile(r"[ \t]*cl_dram_dma_axi_mstr\s+CL_DRAM_DMA_AXI_MSTR\s*\(.*?\);\s*", re.S)
        src, n1 = mstr_pat.subn(
            make_wrapper_inst_snippet(args.N, args.sram_depth, args.use_dsp) + "\n", src, count=1
        )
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
            "    .w_arvalid              (lab10_wq_arvalid         ),\n"
            "    .w_arready              (lab10_wq_arready         ),\n"
            "    .w_araddr               (lab10_wq_araddr          ),\n"
            "    .w_arlen                (lab10_wq_arlen           ),\n"
            "    .w_arsize               (lab10_wq_arsize          ),\n"
            "    .w_arburst              (lab10_wq_arburst         ),\n"
            "    .w_rvalid               (lab10_wq_rvalid          ),\n"
            "    .w_rready               (lab10_wq_rready          ),\n"
            "    .w_rdata                (lab10_wq_rdata           ),\n"
            "    .w_rlast                (lab10_wq_rlast           ),\n"
            "    .w_rresp                (lab10_wq_rresp           )\n"
            "  );"
        )
        if hbm_port_anchor not in src:
            sys.exit("ERROR: could not find CL_HBM o_hbm_ready port in cl_dram_hbm_dma.sv")
        src = src.replace(hbm_port_anchor, hbm_port_repl, 1)
        top.write_text(src)
        print(f"cl_dram_hbm_dma.sv: patched OCL splitter, U_LAB10_SYS_F2 (N={args.N}, DSP={args.use_dsp}), HBM port 1")

    # 5. Register Lab 10 RTL files in verif/scripts/top.*.f
    extra_lines = [f"${{CL_DIR}}/design/{f.name}" for f in RTL_FILES]
    block = "\n".join(extra_lines) + "\n"
    for flist_name in ("top.xsim.f", "top.vcs.f", "top.questa.f"):
        flist = cl_dir / "verif" / "scripts" / flist_name
        if flist.exists() and "systolic_gemm_f2_wrapper.sv" not in flist.read_text():
            ftxt = flist.read_text()
            anchor = "${CL_DIR}/design/cl_dram_hbm_dma.sv"
            if anchor in ftxt:
                flist.write_text(ftxt.replace(anchor, block + anchor, 1))
                print(f"{flist_name}: added {len(extra_lines)} Lab 10 entries")

    # 6. Patch build/scripts/encrypt.tcl
    enc = cl_dir / "build" / "scripts" / "encrypt.tcl"
    if enc.exists():
        esrc = enc.read_text()
        marker = "# ---- lab10_systolic_gemm: copy Lab 10 RTL"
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
                print("encrypt.tcl: added Lab 10 RTL copies -> $src_post_enc_dir")

    # 7. Patch build/constraints/xdma_shell_cl_pnr_user.xdc:
    #    - Replace CL_DRAM_DMA_AXI_MSTR with SLR1 bridge slices (U_LAB10_IO_SLR_REG,
    #      U_LAB10_W_SLR_REG, U_LAB10_OCL_SLR_REG).
    #    - Keep U_LAB10_SYS_F2 unpinned inside pblock_CL so Vivado has all ~80+ full vertical
    #      DSP columns across SLR0+SLR1+SLR2 (zero inter-SLR breaks inside 64-PE DSP cascades).
    #    - Pin CL_HBM tightly to SLR0 Y0 (CLOCKREGION_X0Y0:CLOCKREGION_X7Y0) so its 450 MHz
    #      AXI3 register slices stay right next to the physical HBM2 interface pins.
    #    - Fix AWS's CL_TST_DDR_B typo -> CL_TST_DDRB so DDRB tester stays in SLR0.
    xdc = cl_dir / "build" / "constraints" / "xdma_shell_cl_pnr_user.xdc"
    if xdc.exists():
        xsrc = xdc.read_text()
        if "pblock_CL_HBM_Y0" not in xsrc:
            xsrc = xsrc.replace(
                "WRAPPER/CL/CL_DRAM_DMA_AXI_MSTR",
                "WRAPPER/CL/U_LAB10_IO_SLR_REG WRAPPER/CL/U_LAB10_W_SLR_REG WRAPPER/CL/U_LAB10_OCL_SLR_REG",
                1,
            )
            xsrc = xsrc.replace(
                "WRAPPER/CL/CL_DMA_PCIS_SLV/CL_TST_DDR_B",
                "WRAPPER/CL/CL_DMA_PCIS_SLV/CL_TST_DDRB",
                1,
            )
            xsrc += (
                "\n# Pin CL_HBM tightly to SLR0 Y0 so 450 MHz AXI3 reg slices stay next to HBM pins,\n"
                "# while leaving U_LAB10_SYS_F2 free to place intact 64-DSP columns across all 3 SLRs.\n"
                "create_pblock pblock_CL_HBM_Y0\n"
                "resize_pblock pblock_CL_HBM_Y0 -add {CLOCKREGION_X0Y0:CLOCKREGION_X7Y0}\n"
                "set_property parent pblock_CL_SLR0 [get_pblocks pblock_CL_HBM_Y0]\n"
                "add_cells_to_pblock pblock_CL_HBM_Y0 [get_cells [list WRAPPER/CL/CL_HBM]]\n"
            )
            xdc.write_text(xsrc)
            print("xdma_shell_cl_pnr_user.xdc: pinned CL_HBM to SLR0 Y0; U_LAB10_SYS_F2 free across all 3 SLRs")

    # 8. Copy smoke test and register in Makefile.tests
    tests = cl_dir / "verif" / "tests"
    if tests.exists():
        shutil.copy(HERE / "cl_lab10_systolic_smoke_test.sv", tests / "cl_lab10_systolic_smoke_test.sv")
        mk = cl_dir / "verif" / "scripts" / "Makefile.tests"
        if mk.exists() and "cl_lab10_systolic_smoke_test" not in mk.read_text():
            with open(mk, "a") as f:
                f.write(
                    "\ncl_lab10_systolic_smoke_test: TEST=cl_lab10_systolic_smoke_test\n"
                    "cl_lab10_systolic_smoke_test: all\n"
                )
        print("added verif/tests/cl_lab10_systolic_smoke_test.sv")


if __name__ == "__main__":
    main()
