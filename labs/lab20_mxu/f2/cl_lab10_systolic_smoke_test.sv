// AWS HDK smoke test for Lab 10 N=64 USE_DSP=1 W4A8 systolic GEMM on F2 (cl_dram_hbm_dma).
// Exercises BOTH HBM2 pseudo-channels + XDMA + OCL BAR0:
//   * PC15 (0x11_E000_0000): act (H2C) & y (C2H) via cl_axi_sc_2x2 -> AXI_15
//   * PC14 (0x11_C000_0000): w + scales via dedicated AXI_14 (Port 1)
//
// Test case: N=64, SRAM_DEPTH=4096, USE_DSP=1; T=8, K=128 (k_tiles=2), N_out=64 (m_tiles=1), G=128 (g_tiles=2).
//   * Scales: 2 beats (64 x uint16): m[c] = c + 1 (c = 0..63)
//   * Weights: 64 beats (2 tiles x 32 beats/tile), all int4 = +1 (0x11 per byte) -> w_beats = 66 (4,224 B)
//   * Activations: X[t, k] = t + 1 (t = 0..7), tile-major (2, 8, 64) = 16 beats (1,024 B)
//   * Expected: Y[t, c] = 128 * (t + 1) * (c + 1) across all 8 x 64 = 512 int64 outputs (4,096 B).
//   * Tests BOTH end-to-end (op_flags=0x7) AND split pure-SRAM (0x1 -> 0x2 -> 0x4).
`include "common_base_test.svh"

module cl_lab10_systolic_smoke_test();
   import tb_type_defines_pkg::*;
   `include "base_test_utils.svh";

   localparam logic [63:0] HBM_ACT  = 64'h0000_0011_E000_0000; // PC15
   localparam logic [63:0] HBM_Y    = 64'h0000_0011_E010_0000; // PC15 + 1 MiB
   localparam logic [63:0] HBM_W    = 64'h0000_0011_C000_0000; // PC14 (AXI_14)

   localparam logic [63:0] HOST_ACT = 64'h0000_0000_0000_0000; // 1,024 B
   localparam logic [63:0] HOST_Y   = 64'h0000_0000_0000_2000; // 4,096 B
   localparam logic [63:0] HOST_W   = 64'h0000_0000_0000_4000; // 4,224 B
   localparam logic [63:0] REG_BASE = 64'h0000_0000_0000_1000;

   logic [31:0] rd, perf_tot, perf_comp;
   logic [63:0] got, want;

   task automatic check_y(input string tag);
      int local_errs;
      local_errs = 0;
      for (int t = 0; t < 8; t++) begin
         for (int c = 0; c < 64; c++) begin
            int idx;
            idx = t * 64 + c; // m_tiles = 1, so tile-major (0, t, c) == row-major
            for (int b = 0; b < 8; b++)
               got[8*b +: 8] = tb.hm_get_byte(.addr(HOST_Y + 8*idx + b));
            want = 64'd128 * (t + 1) * (c + 1);
            if (got !== want) begin
               if (local_errs < 8)
                  $error("[%s] Y[%0d,%0d] = %0d, expected %0d", tag, t, c, got, want);
               local_errs++;
               error_count++;
            end
         end
      end
      if (local_errs == 0)
         $display("[%t] %s: ALL 512 OUTPUTS BIT-EXACT (Y[0,0]=128 .. Y[7,63]=65536)!", $realtime, tag);
   endtask

   initial begin
      tb.power_up(.clk_recipe_a(ClockRecipe::A1));
      `ifdef AWS_CLKGEN_BASE_REG
         aws_clkgen_dsrt_rst();
      `endif
      initialize_hbm();
      deselect_cl_tst_hw();

      // Check ID ("LLMA") and INFO (N=64=0x40, W_BITS=4=0x04, USE_DSP=1=0x01, log2(4096)=12=0x0C)
      tb.peek_ocl(.addr(REG_BASE + 64'h100), .data(rd));
      if (rd !== 32'h4C4C_4D41) begin
         $error("ID mismatch: got 0x%08h, want 0x4c4c4d41", rd);
         error_count++;
      end else $display("[%t] ID = 0x%08h OK", $realtime, rd);

      tb.peek_ocl(.addr(REG_BASE + 64'h06C), .data(rd));
      if (rd !== 32'h4004_010C) begin
         $error("INFO mismatch: got 0x%08h, want 0x4004010c", rd);
         error_count++;
      end else $display("[%t] INFO = 0x%08h OK (N=64 W=4 DSP=1 SRAM_DEPTH=4096)", $realtime, rd);

      // Prepare activations: tile-major (kt=0..1, t=0..7, k=0..63), value = t + 1
      for (int kt = 0; kt < 2; kt++) begin
         for (int t = 0; t < 8; t++) begin
            for (int k = 0; k < 64; k++) begin
               tb.hm_put_byte(.addr(HOST_ACT + (kt * 8 + t) * 64 + k), .d(8'(t + 1)));
            end
         end
      end

      // Prepare weights + scales (66 beats = 4,224 B):
      //   Beats 0..1 (bytes 0..127): 64 x uint16 scales m[c] = c + 1
      //   Beats 2..65 (bytes 128..4223): all int4 = +1 (0x11 per byte)
      for (int c = 0; c < 64; c++) begin
         logic [15:0] sc;
         sc = 16'(c + 1);
         tb.hm_put_byte(.addr(HOST_W + 2*c),     .d(sc[7:0]));
         tb.hm_put_byte(.addr(HOST_W + 2*c + 1), .d(sc[15:8]));
      end
      for (int i = 128; i < 4224; i++)
         tb.hm_put_byte(.addr(HOST_W + i), .d(8'h11));

      // Clear host Y buffer (4,096 B)
      for (int i = 0; i < 4096; i++) tb.hm_put_byte(.addr(HOST_Y + i), .d(8'hAA));

      // XDMA H2C: upload act to PC15 and weights to PC14
      tb.que_buffer_to_cl(.chan(0), .src_addr(HOST_ACT), .cl_addr(HBM_ACT), .len(1024));
      tb.que_buffer_to_cl(.chan(0), .src_addr(HOST_W),   .cl_addr(HBM_W),   .len(4224));
      tb.start_que_to_cl(.chan(0));
      wait_for_dma_transfer_from_buffer_to_cl(.chan(0));

      // Program systolic_gemm_core CSRs via OCL BAR0
      tb.poke_ocl(.addr(REG_BASE + 64'h010), .data(HBM_ACT[31:0]));
      tb.poke_ocl(.addr(REG_BASE + 64'h014), .data(HBM_ACT[63:32]));
      tb.poke_ocl(.addr(REG_BASE + 64'h01C), .data(HBM_Y[31:0]));
      tb.poke_ocl(.addr(REG_BASE + 64'h020), .data(HBM_Y[63:32]));
      tb.poke_ocl(.addr(REG_BASE + 64'h028), .data(HBM_W[31:0]));
      tb.poke_ocl(.addr(REG_BASE + 64'h02C), .data(HBM_W[63:32]));
      tb.poke_ocl(.addr(REG_BASE + 64'h034), .data(32'd8));   // num_tokens (T)
      tb.poke_ocl(.addr(REG_BASE + 64'h03C), .data(32'd2));   // k_tiles
      tb.poke_ocl(.addr(REG_BASE + 64'h044), .data(32'd1));   // m_tiles
      tb.poke_ocl(.addr(REG_BASE + 64'h04C), .data(32'd2));   // g_tiles
      tb.poke_ocl(.addr(REG_BASE + 64'h054), .data(32'd66));  // w_beats

      // 1) End-to-end run (op_flags = 0x7)
      tb.poke_ocl(.addr(REG_BASE + 64'h05C), .data(32'h7));
      tb.poke_ocl(.addr(REG_BASE + 64'h000), .data(32'h1));
      do tb.peek_ocl(.addr(REG_BASE + 64'h000), .data(rd)); while (!rd[1]);
      tb.peek_ocl(.addr(REG_BASE + 64'h064), .data(perf_tot));
      tb.peek_ocl(.addr(REG_BASE + 64'h068), .data(perf_comp));
      $display("[%t] E2E (0x7) PERF_TOTAL=%0d  PERF_COMPUTE=%0d", $realtime, perf_tot, perf_comp);

      tb.que_cl_to_buffer(.chan(0), .dst_addr(HOST_Y), .cl_addr(HBM_Y), .len(4096));
      tb.start_que_to_buffer(.chan(0));
      wait_for_dma_transfer_from_cl_to_buffer(.chan(0));
      check_y("E2E_0x7");

      // 2) Split pure-SRAM run (0x1 LOAD_ACT -> 0x2 COMPUTE -> 0x4 STORE_OUT)
      for (int i = 0; i < 4096; i++) tb.hm_put_byte(.addr(HOST_Y + i), .d(8'h55));
      tb.que_buffer_to_cl(.chan(0), .src_addr(HOST_Y), .cl_addr(HBM_Y), .len(4096));
      tb.start_que_to_cl(.chan(0));
      wait_for_dma_transfer_from_buffer_to_cl(.chan(0));

      tb.poke_ocl(.addr(REG_BASE + 64'h05C), .data(32'h1));
      tb.poke_ocl(.addr(REG_BASE + 64'h000), .data(32'h1));
      do tb.peek_ocl(.addr(REG_BASE + 64'h000), .data(rd)); while (!rd[1]);

      tb.poke_ocl(.addr(REG_BASE + 64'h05C), .data(32'h2));
      tb.poke_ocl(.addr(REG_BASE + 64'h000), .data(32'h1));
      do tb.peek_ocl(.addr(REG_BASE + 64'h000), .data(rd)); while (!rd[1]);
      tb.peek_ocl(.addr(REG_BASE + 64'h068), .data(perf_comp));

      tb.poke_ocl(.addr(REG_BASE + 64'h05C), .data(32'h4));
      tb.poke_ocl(.addr(REG_BASE + 64'h000), .data(32'h1));
      do tb.peek_ocl(.addr(REG_BASE + 64'h000), .data(rd)); while (!rd[1]);
      $display("[%t] SPLIT (0x1->0x2->0x4) PERF_COMPUTE=%0d", $realtime, perf_comp);

      tb.que_cl_to_buffer(.chan(0), .dst_addr(HOST_Y), .cl_addr(HBM_Y), .len(4096));
      tb.start_que_to_buffer(.chan(0));
      wait_for_dma_transfer_from_cl_to_buffer(.chan(0));
      check_y("SPLIT_0x2");

      #500ns;
      tb.power_down();
      report_pass_fail_status();
      $finish;
   end
endmodule
