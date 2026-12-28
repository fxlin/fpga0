// AWS HDK smoke test for Lab 8 Vitis HLS gemv_w4a8_kernel on F2 HBM2 + XDMA.
// Copied into cl_dram_hbm_dma/verif/tests/ by apply_to_cl.py; run with:
//   cd $CL_DIR/verif/scripts && make cl_llm_hbm_smoke_test
//
// Runs 1-row GEMV (K=32, G=32, weights=+1, scale=1, acts=+2 => y[0]=64) using real XDMA H2C
// DMA -> HBM2 (0x10_0000_0000) -> gemv_w4a8_kernel -> HBM2 -> XDMA C2H DMA.
`include "common_base_test.svh"

module cl_llm_hbm_smoke_test();
   import tb_type_defines_pkg::*;
   `include "base_test_utils.svh";

   localparam logic [63:0] HBM_WMEM = 64'h0000_0010_0000_0000;
   localparam logic [63:0] HBM_ACT  = 64'h0000_0010_0010_0000;
   localparam logic [63:0] HBM_Y    = 64'h0000_0010_0020_0000;
   localparam logic [63:0] HOST_W   = 64'h0000_0000_0000_0000;
   localparam logic [63:0] HOST_A   = 64'h0000_0000_0000_1000;
   localparam logic [63:0] HOST_Y   = 64'h0000_0000_0000_2000;
   localparam logic [63:0] HLS_BASE = 64'h0000_0000_0000_1000;

   logic [31:0] rd;
   logic [63:0] y0;

   initial begin
      tb.power_up(.clk_recipe_a(ClockRecipe::A1));
      `ifdef AWS_CLKGEN_BASE_REG
         aws_clkgen_dsrt_rst();
      `endif
      initialize_hbm();
      deselect_cl_tst_hw();

      // Check ID register
      tb.peek_ocl(.addr(HLS_BASE + 64'h100), .data(rd));
      if (rd !== 32'h4C4C_4D38) begin
         $error("ID mismatch: got 0x%08h, want 0x4c4c4d38", rd);
         error_count++;
      end else $display("[%t] ID = 0x%08h OK", $realtime, rd);

      // Prepare 2 weight beats (32 bytes = 2x128b) in host buffer:
      //   beat 0: 16x int4 (+1 = 0x1111_1111_1111_1111), scale=0
      //   beat 1: 16x int4 (+1 = 0x1111_1111_1111_1111), scale=1
      for (int i = 0; i < 64; i++) tb.hm_put_byte(.addr(HOST_W + i), .d(8'h00));
      for (int i = 0; i < 8; i++) begin
         tb.hm_put_byte(.addr(HOST_W + i),      .d(8'h11));
         tb.hm_put_byte(.addr(HOST_W + 16 + i), .d(8'h11));
      end
      tb.hm_put_byte(.addr(HOST_W + 16 + 8), .d(8'h01)); // scale[7:0] = 1

      // Prepare 2 activation words (32 bytes): all int8 +2
      for (int i = 0; i < 64; i++) tb.hm_put_byte(.addr(HOST_A + i), .d(8'h00));
      for (int i = 0; i < 32; i++) tb.hm_put_byte(.addr(HOST_A + i), .d(8'h02));

      // Clear output host buffer
      for (int i = 0; i < 64; i++) tb.hm_put_byte(.addr(HOST_Y + i), .d(8'hAA));

      // DMA H2C: weights and activations into HBM2
      tb.que_buffer_to_cl(.chan(0), .src_addr(HOST_W), .cl_addr(HBM_WMEM), .len(64));
      tb.que_buffer_to_cl(.chan(0), .src_addr(HOST_A), .cl_addr(HBM_ACT),  .len(64));
      tb.start_que_to_cl(.chan(0));
      wait_for_dma_transfer_from_buffer_to_cl(.chan(0));

      // Program gemv_w4a8_kernel via OCL BAR0
      tb.poke_ocl(.addr(HLS_BASE + 64'h004), .data(32'h1));              // GIE
      tb.poke_ocl(.addr(HLS_BASE + 64'h008), .data(32'h1));              // IER
      tb.poke_ocl(.addr(HLS_BASE + 64'h010), .data(HBM_WMEM[31:0]));
      tb.poke_ocl(.addr(HLS_BASE + 64'h014), .data(HBM_WMEM[63:32]));
      tb.poke_ocl(.addr(HLS_BASE + 64'h01C), .data(HBM_ACT[31:0]));
      tb.poke_ocl(.addr(HLS_BASE + 64'h020), .data(HBM_ACT[63:32]));
      tb.poke_ocl(.addr(HLS_BASE + 64'h028), .data(HBM_Y[31:0]));
      tb.poke_ocl(.addr(HLS_BASE + 64'h02C), .data(HBM_Y[63:32]));
      tb.poke_ocl(.addr(HLS_BASE + 64'h034), .data(32'd0));              // base
      tb.poke_ocl(.addr(HLS_BASE + 64'h03C), .data(32'd2));              // beats
      tb.poke_ocl(.addr(HLS_BASE + 64'h044), .data(32'd1));              // rows
      tb.poke_ocl(.addr(HLS_BASE + 64'h04C), .data(32'd2));              // kb
      tb.poke_ocl(.addr(HLS_BASE + 64'h054), .data(32'd2));              // gb
      tb.poke_ocl(.addr(HLS_BASE + 64'h000), .data(32'h1));              // ap_start

      do tb.peek_ocl(.addr(HLS_BASE + 64'h000), .data(rd)); while (!rd[1]); // ap_done
      tb.poke_ocl(.addr(HLS_BASE + 64'h000), .data(32'h10));                // ap_continue
      tb.peek_ocl(.addr(HLS_BASE + 64'h00C), .data(rd));                    // COR ISR
      tb.peek_ocl(.addr(HLS_BASE + 64'h104), .data(rd));                    // PERF
      $display("[%t] PERF cycles = %0d", $realtime, rd);

      // DMA C2H: read result back from HBM2
      tb.que_cl_to_buffer(.chan(0), .dst_addr(HOST_Y), .cl_addr(HBM_Y), .len(64));
      tb.start_que_to_buffer(.chan(0));
      wait_for_dma_transfer_from_cl_to_buffer(.chan(0));

      for (int i = 0; i < 8; i++) y0[8*i +: 8] = tb.hm_get_byte(.addr(HOST_Y + i));
      if (y0 !== 64'd64) begin
         $error("result y[0] = 0x%016h, expected 64", y0);
         error_count++;
      end else $display("[%t] result y[0] = %0d OK", $realtime, y0);

      #500ns;
      tb.power_down();
      report_pass_fail_status();
      $finish;
   end
endmodule
