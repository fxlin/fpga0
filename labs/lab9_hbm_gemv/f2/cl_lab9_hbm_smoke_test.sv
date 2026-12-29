// AWS HDK smoke test for Lab 9 4-PC 512-bit dense-packed HBM2 GEMV on F2 (cl_dram_hbm_dma).
// Exercises ALL 5 HBM2 pseudo-channels simultaneously:
//   * PC15 (0x11_E000_0000): act (H2C) & y (C2H) via cl_axi_sc_2x2 -> AXI_15
//   * PC14 (0x11_C000_0000): w0 via dedicated AXI_14
//   * PC13 (0x11_A000_0000): w1 via dedicated AXI_13
//   * PC12 (0x11_8000_0000): w2 via dedicated AXI_12
//   * PC11 (0x11_6000_0000): w3 via dedicated AXI_11
//
// Test case: N=32 (8 rows/PC, 1 tile/PC), K=32 (kb=2), G=32 (gb=2, 1 scale beat + 2 weight beats = 3 beats/PC).
//   * Activations: all int8 = +2
//   * Channel c (0..3), row r (0..7): all int4 weights = +1, scale m[c,r] = (c*8 + r + 1)
//   * Expected y[c*8 + r] = (32 * 1 * 2) * (c*8 + r + 1) = 64 * (c*8 + r + 1)
`include "common_base_test.svh"

module cl_lab9_hbm_smoke_test();
   import tb_type_defines_pkg::*;
   `include "base_test_utils.svh";

   localparam logic [63:0] HBM_ACT = 64'h0000_0011_E000_0000; // PC15
   localparam logic [63:0] HBM_Y   = 64'h0000_0011_E010_0000; // PC15 + 1 MiB
   localparam logic [63:0] HBM_W0  = 64'h0000_0011_C000_0000; // PC14 (AXI_14)
   localparam logic [63:0] HBM_W1  = 64'h0000_0011_A000_0000; // PC13 (AXI_13)
   localparam logic [63:0] HBM_W2  = 64'h0000_0011_8000_0000; // PC12 (AXI_12)
   localparam logic [63:0] HBM_W3  = 64'h0000_0011_6000_0000; // PC11 (AXI_11)

   localparam logic [63:0] HOST_ACT = 64'h0000_0000_0000_0000;
   localparam logic [63:0] HOST_Y   = 64'h0000_0000_0000_1000;
   localparam logic [63:0] HOST_W0  = 64'h0000_0000_0000_2000;
   localparam logic [63:0] HOST_W1  = 64'h0000_0000_0000_3000;
   localparam logic [63:0] HOST_W2  = 64'h0000_0000_0000_4000;
   localparam logic [63:0] HOST_W3  = 64'h0000_0000_0000_5000;
   localparam logic [63:0] REG_BASE = 64'h0000_0000_0000_1000;

   logic [31:0] rd;
   logic [63:0] got, want;
   logic [63:0] host_w [4];
   logic [63:0] hbm_w  [4];

   initial begin
      host_w[0] = HOST_W0; host_w[1] = HOST_W1; host_w[2] = HOST_W2; host_w[3] = HOST_W3;
      hbm_w[0]  = HBM_W0;  hbm_w[1]  = HBM_W1;  hbm_w[2]  = HBM_W2;  hbm_w[3]  = HBM_W3;

      tb.power_up(.clk_recipe_a(ClockRecipe::A1));
      `ifdef AWS_CLKGEN_BASE_REG
         aws_clkgen_dsrt_rst();
      `endif
      initialize_hbm();
      deselect_cl_tst_hw();

      // Check ID ("LLM9") and INFO (C=4, R=8, P=16, MAX_K=8192)
      tb.peek_ocl(.addr(REG_BASE + 64'h100), .data(rd));
      if (rd !== 32'h4C4C_4D39) begin
         $error("ID mismatch: got 0x%08h, want 0x4c4c4d39", rd);
         error_count++;
      end else $display("[%t] ID = 0x%08h OK", $realtime, rd);

      tb.peek_ocl(.addr(REG_BASE + 64'h080), .data(rd));
      if (rd !== 32'h0408_1020) begin
         $error("INFO mismatch: got 0x%08h, want 0x04081020", rd);
         error_count++;
      end else $display("[%t] INFO = 0x%08h OK", $realtime, rd);

      // Prepare activations (32 x int8 = +2, padded to 64 B)
      for (int i = 0; i < 64; i++) tb.hm_put_byte(.addr(HOST_ACT + i), .d(i < 32 ? 8'h02 : 8'h00));

      // Prepare 3 beats (192 B) per channel:
      //   Beat 0 (bytes 0..63): scale_buf[0][r] = (c*8 + r + 1) (uint16 LE at byte 2*r)
      //   Beats 1..2 (bytes 64..191): all int4 weights = +1 (0x11 per byte)
      for (int c = 0; c < 4; c++) begin
         for (int i = 0; i < 64; i++) tb.hm_put_byte(.addr(host_w[c] + i), .d(8'h00));
         for (int r = 0; r < 8; r++) begin
            logic [15:0] sc;
            sc = 16'(c * 8 + r + 1);
            tb.hm_put_byte(.addr(host_w[c] + 2*r),     .d(sc[7:0]));
            tb.hm_put_byte(.addr(host_w[c] + 2*r + 1), .d(sc[15:8]));
         end
         for (int i = 64; i < 192; i++) tb.hm_put_byte(.addr(host_w[c] + i), .d(8'h11));
      end

      // Clear host Y buffer (32 x 8 B = 256 B)
      for (int i = 0; i < 256; i++) tb.hm_put_byte(.addr(HOST_Y + i), .d(8'hAA));

      // XDMA H2C: load act into PC15 and w0..w3 into PC14..PC11
      tb.que_buffer_to_cl(.chan(0), .src_addr(HOST_ACT), .cl_addr(HBM_ACT), .len(64));
      for (int c = 0; c < 4; c++)
         tb.que_buffer_to_cl(.chan(0), .src_addr(host_w[c]), .cl_addr(hbm_w[c]), .len(192));
      tb.start_que_to_cl(.chan(0));
      wait_for_dma_transfer_from_buffer_to_cl(.chan(0));

      // Program gemv_hbm_core via OCL BAR0
      tb.poke_ocl(.addr(REG_BASE + 64'h010), .data(HBM_ACT[31:0]));
      tb.poke_ocl(.addr(REG_BASE + 64'h014), .data(HBM_ACT[63:32]));
      tb.poke_ocl(.addr(REG_BASE + 64'h01C), .data(HBM_Y[31:0]));
      tb.poke_ocl(.addr(REG_BASE + 64'h020), .data(HBM_Y[63:32]));
      for (int c = 0; c < 4; c++) begin
         tb.poke_ocl(.addr(REG_BASE + 64'h028 + 12*c), .data(hbm_w[c][31:0]));
         tb.poke_ocl(.addr(REG_BASE + 64'h02C + 12*c), .data(hbm_w[c][63:32]));
      end
      tb.poke_ocl(.addr(REG_BASE + 64'h058), .data(32'd8));   // rows_per_ch
      tb.poke_ocl(.addr(REG_BASE + 64'h060), .data(32'd2));   // kb
      tb.poke_ocl(.addr(REG_BASE + 64'h068), .data(32'd2));   // gb
      tb.poke_ocl(.addr(REG_BASE + 64'h070), .data(32'd3));   // w_beats_per_ch
      tb.poke_ocl(.addr(REG_BASE + 64'h000), .data(32'h1));   // ap_start

      do tb.peek_ocl(.addr(REG_BASE + 64'h000), .data(rd)); while (!rd[1]);
      tb.peek_ocl(.addr(REG_BASE + 64'h078), .data(rd));
      $display("[%t] PERF cycles = %0d", $realtime, rd);

      // XDMA C2H: read 32 x int64 (256 B) results back from PC15
      tb.que_cl_to_buffer(.chan(0), .dst_addr(HOST_Y), .cl_addr(HBM_Y), .len(256));
      tb.start_que_to_buffer(.chan(0));
      wait_for_dma_transfer_from_cl_to_buffer(.chan(0));

      for (int idx = 0; idx < 32; idx++) begin
         for (int b = 0; b < 8; b++) got[8*b +: 8] = tb.hm_get_byte(.addr(HOST_Y + 8*idx + b));
         want = 64'd64 * (idx + 1);
         if (got !== want) begin
            $error("y[%0d] = %0d, expected %0d", idx, got, want);
            error_count++;
         end
      end
      if (error_count == 0)
         $display("[%t] ALL 32 ROWS BIT-EXACT (y[0]=64 .. y[31]=2048) ACROSS 5 HBM2 PCs!", $realtime);

      #500ns;
      tb.power_down();
      report_pass_fail_status();
      $finish;
   end
endmodule
