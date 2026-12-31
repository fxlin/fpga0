"""Patch AWS's cl_dram_hbm_dma example CL into the Lab 8 HBM2 + XDMA CL.

Copies Lab 7's AXI4 GEMV kernel — either the 33 generated Vitis HLS Verilog files in hls_rtl/
(default) or Lab 7's hand-written SystemVerilog RTL track (--rtl) — plus llm_hls_f2_wrapper.sv
into $CL_DIR/design/, disables Virtual JTAG ILAs/VIOs, splits OCL BAR0 between CL_OCL_SLV
(0x0000..0x0FFF, keeping HBM status at 0x0300) and llm_hls_f2_wrapper (0x1000..0x1FFF), and
replaces cl_dram_dma_axi_mstr with llm_hls_f2_wrapper on cl_axi_mstr_bus (512-bit AXI4 ->
cl_axi_sc_2x2_wrapper -> HBM2 at 0x10_0000_0000).
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PKG = HERE.parent
REPO = PKG.parents[1]
HLS_DIR = PKG / "hls_rtl"
WRAPPER = PKG / "rtl" / "llm_hls_f2_wrapper.sv"
WRAPPER_512 = PKG / "rtl" / "llm_f2_512_wrapper.sv"
RTL_FILES = [
    REPO / "labs" / "lab03_gemv" / "rtl" / "gemv_w4a8.sv",
    REPO / "labs" / "lab07_axi_kernel" / "rtl" / "gemv_w4a8_kernel_rtl.sv",
    PKG / "rtl" / "gemv_w4a8_kernel_rtl_shim.sv",
]
RTL_4X_FILES = [
    REPO / "labs" / "lab03_gemv" / "rtl" / "gemv_w4a8.sv",
    REPO / "labs" / "lab07_axi_kernel" / "rtl" / "gemv_w4a8_kernel_4x_rtl.sv",
]

OCL_SPLIT_SNIPPET = r"""  // ---- f2_hls_hbm_llm: split OCL BAR0 between CL_OCL_SLV (0x0000) and llm_hls_f2_wrapper (0x1000)
  wire ocl_wr_to_hls = hls_aw_got ? hls_aw_sel : ocl_cl_awaddr[12];
  wire ocl_wr_allow  = !hls_wr_active;

  // AW/W fanout: latch destination on AW, route W to same destination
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

  // AR/R fanout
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

WRAPPER_INST_SNIPPET = r"""  // ---- f2_hls_hbm_llm: replace cl_dram_dma_axi_mstr with Lab 8 HLS kernel wrapper on HBM2
  logic        hls_aw_got, hls_w_got, hls_aw_sel, hls_wr_active, hls_rd_active, hls_rd_sel;
  logic        hls_s_awvalid, hls_s_awready, hls_s_wvalid, hls_s_wready;
  logic [11:0] hls_s_awaddr, hls_s_araddr;
  logic [31:0] hls_s_wdata, hls_s_rdata;
  logic [3:0]  hls_s_wstrb;
  logic [1:0]  hls_s_bresp, hls_s_rresp;
  logic        hls_s_bvalid, hls_s_bready, hls_s_arvalid, hls_s_arready;
  logic        hls_s_rvalid, hls_s_rready;
  logic        ocl_sync_rst_n;

  assign axi_mstr_cfg_bus.ack   = axi_mstr_cfg_bus.wr || axi_mstr_cfg_bus.rd;
  assign axi_mstr_cfg_bus.rdata = 32'hDEAD_BEEF;

  llm_hls_f2_wrapper U_LLM_HLS_F2
  (
    .clk             (clk_main_a0             ),
    .rst_n           (mstr_sync_rst_n         ),
    .s_axil_awaddr   (hls_s_awaddr            ),
    .s_axil_awvalid  (hls_s_awvalid           ),
    .s_axil_awready  (hls_s_awready           ),
    .s_axil_wdata    (hls_s_wdata             ),
    .s_axil_wstrb    (hls_s_wstrb             ),
    .s_axil_wvalid   (hls_s_wvalid            ),
    .s_axil_wready   (hls_s_wready            ),
    .s_axil_bresp    (hls_s_bresp             ),
    .s_axil_bvalid   (hls_s_bvalid            ),
    .s_axil_bready   (hls_s_bready            ),
    .s_axil_araddr   (hls_s_araddr            ),
    .s_axil_arvalid  (hls_s_arvalid           ),
    .s_axil_arready  (hls_s_arready           ),
    .s_axil_rdata    (hls_s_rdata             ),
    .s_axil_rresp    (hls_s_rresp             ),
    .s_axil_rvalid   (hls_s_rvalid            ),
    .s_axil_rready   (hls_s_rready            ),
    .m_axi_awid      (cl_axi_mstr_bus.awid    ),
    .m_axi_awaddr    (cl_axi_mstr_bus.awaddr  ),
    .m_axi_awlen     (cl_axi_mstr_bus.awlen   ),
    .m_axi_awsize    (cl_axi_mstr_bus.awsize  ),
    .m_axi_awburst   (cl_axi_mstr_bus.awburst ),
    .m_axi_awvalid   (cl_axi_mstr_bus.awvalid ),
    .m_axi_awready   (cl_axi_mstr_bus.awready ),
    .m_axi_wdata     (cl_axi_mstr_bus.wdata   ),
    .m_axi_wstrb     (cl_axi_mstr_bus.wstrb   ),
    .m_axi_wlast     (cl_axi_mstr_bus.wlast   ),
    .m_axi_wvalid    (cl_axi_mstr_bus.wvalid  ),
    .m_axi_wready    (cl_axi_mstr_bus.wready  ),
    .m_axi_bid       (cl_axi_mstr_bus.bid     ),
    .m_axi_bresp     (cl_axi_mstr_bus.bresp   ),
    .m_axi_bvalid    (cl_axi_mstr_bus.bvalid  ),
    .m_axi_bready    (cl_axi_mstr_bus.bready  ),
    .m_axi_arid      (cl_axi_mstr_bus.arid    ),
    .m_axi_araddr    (cl_axi_mstr_bus.araddr  ),
    .m_axi_arlen     (cl_axi_mstr_bus.arlen   ),
    .m_axi_arsize    (cl_axi_mstr_bus.arsize  ),
    .m_axi_arburst   (cl_axi_mstr_bus.arburst ),
    .m_axi_arvalid   (cl_axi_mstr_bus.arvalid ),
    .m_axi_arready   (cl_axi_mstr_bus.arready ),
    .m_axi_rid       (cl_axi_mstr_bus.rid     ),
    .m_axi_rdata     (cl_axi_mstr_bus.rdata   ),
    .m_axi_rresp     (cl_axi_mstr_bus.rresp   ),
    .m_axi_rlast     (cl_axi_mstr_bus.rlast   ),
    .m_axi_rvalid    (cl_axi_mstr_bus.rvalid  ),
    .m_axi_rready    (cl_axi_mstr_bus.rready  )
  );
"""


def main() -> None:
    ap = argparse.ArgumentParser(description="Patch AWS cl_dram_hbm_dma for Lab 8 HBM2 + XDMA.")
    ap.add_argument("cl_dir", nargs="?", default=os.environ.get("CL_DIR", ""),
                    help="Path to cl_dram_hbm_dma directory (defaults to $CL_DIR)")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--rtl", action="store_true",
                      help="Use Lab 7 1x hand-written SV RTL kernel instead of Vitis HLS hls_rtl/")
    mode.add_argument("--4x", dest="four_x", action="store_true",
                      help="Use Lab 7 4x row-parallel native 512-bit RTL kernel (no AXI width bridge)")
    args = ap.parse_args()

    cl_dir = Path(args.cl_dir).resolve()
    top = cl_dir / "design" / "cl_dram_hbm_dma.sv"
    defs = cl_dir / "design" / "cl_dram_dma_defines.vh"
    if not top.exists():
        sys.exit(f"ERROR: {top} not found. Point CL_DIR at cl_dram_hbm_dma.")

    # 1. Copy kernel RTL files + wrapper
    design_dir = cl_dir / "design"
    wrapper_path = WRAPPER_512 if args.four_x else WRAPPER
    wrapper_mod  = "llm_f2_512_wrapper" if args.four_x else "llm_hls_f2_wrapper"
    if args.four_x:
        kernel_sim_files = [f.name for f in RTL_4X_FILES]
        for f in RTL_4X_FILES:
            shutil.copy(f, design_dir / f.name)
        enc_glob = "gemv_w4a8*.sv llm_f2_512_wrapper.sv"
        print(f"copied {len(RTL_4X_FILES)} 4x 512b RTL files + {wrapper_path.name} -> design/")
    elif args.rtl:
        kernel_sim_files = [f.name for f in RTL_FILES]
        for f in RTL_FILES:
            shutil.copy(f, design_dir / f.name)
        enc_glob = "gemv_w4a8*.sv llm_hls_f2_wrapper.sv"
        print(f"copied {len(RTL_FILES)} SV RTL kernel files + {wrapper_path.name} -> design/")
    else:
        kernel_sim_files = []
        n_hls = 0
        for f in sorted(HLS_DIR.iterdir()):
            if f.suffix in (".v", ".vh"):
                shutil.copy(f, design_dir / f.name)
                n_hls += 1
                if f.suffix == ".v":
                    kernel_sim_files.append(f.name)
        enc_glob = "gemv_w4a8_kernel*.{v,vh} llm_hls_f2_wrapper.sv"
        print(f"copied {n_hls} HLS RTL files + {wrapper_path.name} -> design/")
    shutil.copy(wrapper_path, design_dir / wrapper_path.name)

    # 2. Disable virtual JTAG ILAs/VIOs for faster build
    dsrc = defs.read_text()
    if "//`define DISABLE_VJTAG_DEBUG" in dsrc:
        defs.write_text(dsrc.replace("//`define DISABLE_VJTAG_DEBUG", "`define DISABLE_VJTAG_DEBUG", 1))
        print("cl_dram_dma_defines.vh: enabled DISABLE_VJTAG_DEBUG")

    # 3. Patch cl_dram_hbm_dma.sv
    src = top.read_text()
    if "U_LLM_HLS_F2" in src:
        print("cl_dram_hbm_dma.sv: already patched")
    else:
        inst_snippet = WRAPPER_INST_SNIPPET.replace("llm_hls_f2_wrapper", wrapper_mod, 1)
        mstr_pat = re.compile(r"[ \t]*cl_dram_dma_axi_mstr\s+CL_DRAM_DMA_AXI_MSTR\s*\(.*?\);\s*", re.S)
        src, n1 = mstr_pat.subn(inst_snippet + "\n", src, count=1)
        if n1 != 1:
            sys.exit("ERROR: could not find CL_DRAM_DMA_AXI_MSTR instantiation")

        ocl_pat = re.compile(
            r"[ \t]*assign\s+sh_ocl_bus\.awvalid\s*=.*?assign\s+sh_ocl_bus\.rready\s*=\s*ocl_cl_rready\s*;\s*",
            re.S,
        )
        src, n2 = ocl_pat.subn(OCL_SPLIT_SNIPPET + "\n", src, count=1)
        if n2 != 1:
            sys.exit("ERROR: could not find sh_ocl_bus assignments")

        # Remove original `logic ocl_sync_rst_n;` since we declare it earlier
        src = re.sub(r"^[ \t]*logic[ \t]+ocl_sync_rst_n;[ \t]*\n", "", src, count=1, flags=re.M)

        top.write_text(src)
        print(f"cl_dram_hbm_dma.sv: patched OCL splitter and replaced CL_DRAM_DMA_AXI_MSTR with {wrapper_mod}")

    # 3b. Register kernel files + wrapper in verif/scripts/top.*.f
    extra_lines = [f"${{CL_DIR}}/design/{name}" for name in kernel_sim_files]
    extra_lines.append(f"${{CL_DIR}}/design/{wrapper_path.name}")
    block = "\n".join(extra_lines) + "\n"
    for flist_name in ("top.xsim.f", "top.vcs.f", "top.questa.f"):
        flist = cl_dir / "verif" / "scripts" / flist_name
        if flist.exists() and wrapper_path.name not in flist.read_text():
            ftxt = flist.read_text()
            anchor = "${CL_DIR}/design/cl_dram_hbm_dma.sv"
            if anchor in ftxt:
                flist.write_text(ftxt.replace(anchor, block + anchor, 1))
                print(f"{flist_name}: added {len(extra_lines)} kernel + wrapper entries")

    # 3c. Patch build/scripts/encrypt.tcl (cl_dram_hbm_dma uses an explicit copy list)
    enc = cl_dir / "build" / "scripts" / "encrypt.tcl"
    if enc.exists():
        esrc = enc.read_text()
        marker = "# ---- f2_hls_hbm_llm: copy kernel RTL + wrapper"
        if marker not in esrc:
            anchor = "# Make sure files have write permissions for the encryption"
            snippet = (
                f"{marker}\n"
                f"foreach f [glob -directory $CL_DIR/design {enc_glob}] {{\n"
                "  file copy -force $f $src_post_enc_dir\n"
                "}\n\n"
            )
            if anchor in esrc:
                enc.write_text(esrc.replace(anchor, snippet + anchor, 1))
                print(f"encrypt.tcl: added {enc_glob} copies -> $src_post_enc_dir")
            else:
                print("WARNING: anchor not found in encrypt.tcl; inspect manually!")

    # 4. Copy smoke test and register in Makefile.tests
    tests = cl_dir / "verif" / "tests"
    if tests.exists():
        test_name = "cl_llm_hbm_4x_smoke_test" if args.four_x else "cl_llm_hbm_smoke_test"
        shutil.copy(HERE / f"{test_name}.sv", tests / f"{test_name}.sv")
        mk = cl_dir / "verif" / "scripts" / "Makefile.tests"
        if mk.exists() and test_name not in mk.read_text():
            with open(mk, "a") as f:
                f.write(f"\n{test_name}: TEST={test_name}\n{test_name}: all\n")
        print(f"added verif/tests/{test_name}.sv")


if __name__ == "__main__":
    main()
