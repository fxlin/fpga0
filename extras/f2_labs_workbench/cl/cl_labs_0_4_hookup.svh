// Multi-lab F2 workbench: connect labs_workbench_axil to the AWS F2 shell's OCL interface.
// apply_to_cl.py pastes an `include of this file into your CL top (made from CL_TEMPLATE),
// replacing the template's OCL tie-offs. OCL = AXI4-Lite, mapped to PCIe AppPF BAR0 on the host.

  logic wb_rst_q1, wb_rst_q2;
  always_ff @(posedge clk_main_a0) begin
    wb_rst_q1 <= !rst_main_n;
    wb_rst_q2 <= wb_rst_q1;
  end

  labs_workbench_axil #(.ROM_FILE("silu_rom.hex")) u_labs_wb (
    .clk            (clk_main_a0),
    .rst            (wb_rst_q2),
    .s_axil_awaddr  (ocl_cl_awaddr),
    .s_axil_awvalid (ocl_cl_awvalid),
    .s_axil_awready (cl_ocl_awready),
    .s_axil_wdata   (ocl_cl_wdata),
    .s_axil_wstrb   (ocl_cl_wstrb),
    .s_axil_wvalid  (ocl_cl_wvalid),
    .s_axil_wready  (cl_ocl_wready),
    .s_axil_bresp   (cl_ocl_bresp),
    .s_axil_bvalid  (cl_ocl_bvalid),
    .s_axil_bready  (ocl_cl_bready),
    .s_axil_araddr  (ocl_cl_araddr),
    .s_axil_arvalid (ocl_cl_arvalid),
    .s_axil_arready (cl_ocl_arready),
    .s_axil_rdata   (cl_ocl_rdata),
    .s_axil_rresp   (cl_ocl_rresp),
    .s_axil_rvalid  (cl_ocl_rvalid),
    .s_axil_rready  (ocl_cl_rready)
  );
