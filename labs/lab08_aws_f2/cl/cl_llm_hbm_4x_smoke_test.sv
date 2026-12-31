// AWS HDK smoke test for Lab 8's 4x row-parallel bridgeless 512-bit kernel on F2 HBM2 + XDMA.
// Copied into cl_dram_hbm_dma/verif/tests/ by `apply_to_cl.py --4x`; run with:
//   cd $CL_DIR/verif/scripts && make cl_llm_hbm_4x_smoke_test
//
// Runs 4-row GEMV in parallel (K=32, G=32, weights=+1, acts=+2, row scales=1,2,3,4
// => y[0..3] = 64, 128, 192, 256) using real XDMA H2C -> HBM2 -> llm_f2_512_wrapper
// (NO 128->512b bridge!) -> HBM2 -> XDMA C2H.
`include "common_base_test.svh"

module cl_llm_hbm_4x_smoke_test();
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
   logic [63:0] y_val;

   initial begin
      tb.power_up(.clk_recipe_a(ClockRecipe::A1));
      `ifdef AWS_CLKGEN_BASE_REG
         aws_clkgen_dsrt_rst();
      `endif
      initialize_hbm();
      deselect_cl_tst_hw();

      // Check 4x bridgeless ID register ("LLM4")
      tb.peek_ocl(.addr(HLS_BASE + 64'h100), .data(rd));
      if (rd !== 32'h4C4C_4D34) begin
         $error("ID mismatch: got 0x%08h, want 0x4c4c4d34", rd);
         error_count++;
      end else $display("[%t] ID = 0x%08h OK", $realtime, rd);

      // Prepare 2 x 512-bit (128 B) weight words packing 4 interleaved rows:
      //   beat 0 (offset 0..63):  4 engines x 16 int4 (+1 = 0x11), scale=0
      //   beat 1 (offset 64..127): 4 engines x 16 int4 (+1 = 0x11), scales = 1, 2, 3, 4
      for (int i = 0; i < 128; i++) tb.hm_put_byte(.addr(HOST_W + i), .d(8'h00));
      for (int e = 0; e < 4; e++) begin
         for (int i = 0; i < 8; i++) begin
            tb.hm_put_byte(.addr(HOST_W + 16*e + i),      .d(8'h11));
            tb.hm_put_byte(.addr(HOST_W + 64 + 16*e + i), .d(8'h11));
         end
         tb.hm_put_byte(.addr(HOST_W + 64 + 16*e + 8), .d(8'(e + 1))); // scale = e + 1
      end

      // Prepare 2 x 128-bit activation words (32 B inside 64 B): all int8 +2
      for (int i = 0; i < 64; i++) tb.hm_put_byte(.addr(HOST_A + i), .d(8'h00));
      for (int i = 0; i < 32; i++) tb.hm_put_byte(.addr(HOST_A + i), .d(8'h02));

      // Clear output host buffer
      for (int i = 0; i < 64; i++) tb.hm_put_byte(.addr(HOST_Y + i), .d(8'hAA));

      // DMA H2C: weights (128 B) and activations (64 B) into HBM2
      tb.que_buffer_to_cl(.chan(0), .src_addr(HOST_W), .cl_addr(HBM_WMEM), .len(128));
      tb.que_buffer_to_cl(.chan(0), .src_addr(HOST_A), .cl_addr(HBM_ACT),  .len(64));
      tb.start_que_to_cl(.chan(0));
      wait_for_dma_transfer_from_buffer_to_cl(.chan(0));

      // Program 4x kernel via OCL BAR0
      tb.poke_ocl(.addr(HLS_BASE + 64'h004), .data(32'h1));              // GIE
      tb.poke_ocl(.addr(HLS_BASE + 64'h008), .data(32'h1));              // IER
      tb.poke_ocl(.addr(HLS_BASE + 64'h010), .data(HBM_WMEM[31:0]));
      tb.poke_ocl(.addr(HLS_BASE + 64'h014), .data(HBM_WMEM[63:32]));
      tb.poke_ocl(.addr(HLS_BASE + 64'h01C), .data(HBM_ACT[31:0]));
      tb.poke_ocl(.addr(HLS_BASE + 64'h020), .data(HBM_ACT[63:32]));
      tb.poke_ocl(.addr(HLS_BASE + 64'h028), .data(HBM_Y[31:0]));
      tb.poke_ocl(.addr(HLS_BASE + 64'h02C), .data(HBM_Y[63:32]));
      tb.poke_ocl(.addr(HLS_BASE + 64'h034), .data(32'd0));              // base512
      tb.poke_ocl(.addr(HLS_BASE + 64'h03C), .data(32'd2));              // beats512
      tb.poke_ocl(.addr(HLS_BASE + 64'h044), .data(32'd4));              // rows
      tb.poke_ocl(.addr(HLS_BASE + 64'h04C), .data(32'd2));              // kb
      tb.poke_ocl(.addr(HLS_BASE + 64'h054), .data(32'd2));              // gb
      tb.poke_ocl(.addr(HLS_BASE + 64'h000), .data(32'h1));              // ap_start

      do tb.peek_ocl(.addr(HLS_BASE + 64'h000), .data(rd)); while (!rd[1]); // ap_done
      tb.poke_ocl(.addr(HLS_BASE + 64'h000), .data(32'h10));                // ap_continue
      tb.peek_ocl(.addr(HLS_BASE + 64'h00C), .data(rd));                    // COR ISR
      tb.peek_ocl(.addr(HLS_BASE + 64'h104), .data(rd));                    // PERF
      $display("[%t] PERF cycles = %0d", $realtime, rd);

      // DMA C2H: read 4 x int64 results back from HBM2
      tb.que_cl_to_buffer(.chan(0), .dst_addr(HOST_Y), .cl_addr(HBM_Y), .len(64));
      tb.start_que_to_buffer(.chan(0));
      wait_for_dma_transfer_from_cl_to_buffer(.chan(0));

      for (int e = 0; e < 4; e++) begin
         for (int i = 0; i < 8; i++) y_val[8*i +: 8] = tb.hm_get_byte(.addr(HOST_Y + 8*e + i));
         if (y_val !== 64'((e + 1) * 64)) begin
            $error("result y[%0d] = 0x%016h, expected %0d", e, y_val, (e + 1) * 64);
            error_count++;
         end else $display("[%t] result y[%0d] = %0d OK", $realtime, e, y_val);
      end

      #500ns;
      tb.power_down();
      report_pass_fail_status();
      $finish;
   end
endmodule
