// AWS HDK smoke test for cl_labs_0_4 (Labs 0, 1, 2, and 4 via OCL AXI-Lite).
// Copied into $CL_DIR/verif/tests/ by apply_to_cl.py; run with:
//     cd $CL_DIR/verif/scripts && make cl_labs_0_4_smoke_test
`include "common_base_test.svh"

module cl_labs_0_4_smoke_test();
   import tb_type_defines_pkg::*;

   logic [63:0] rd;

   task automatic expect_reg(input logic [63:0] addr, input logic [31:0] want, input string what);
      tb.peek_ocl(.addr(addr), .data(rd));
      if (rd[31:0] !== want) begin
         $error("%s: read 0x%08h, expected 0x%08h", what, rd[31:0], want);
         error_count++;
      end else
         $display("[%t] %s = 0x%08h OK", $realtime, what, rd[31:0]);
   endtask

   initial begin
      tb.power_up(.clk_recipe_a(ClockRecipe::A0));
      #1us;

      expect_reg(64'h000, 32'h4C41_4253, "ID");
      expect_reg(64'h004, 32'h0010_0820, "CAPS");

      // Lab 0: clear, step 5 times, check count32 and count8
      tb.poke_ocl(.addr(64'h100), .data(32'h4));
      for (int i = 0; i < 5; i++)
         tb.poke_ocl(.addr(64'h100), .data(32'h2));
      expect_reg(64'h104, 32'd5, "Lab 0 count32");
      expect_reg(64'h108, 32'd5, "Lab 0 count8");

      // Lab 1: -7 * 13 + 5 * -3 = -106
      tb.poke_ocl(.addr(64'h208), .data(32'h1));
      tb.poke_ocl(.addr(64'h200), .data((32'h1 << 16) | (32'h0D << 8) | 32'hF9));
      tb.poke_ocl(.addr(64'h200), .data((32'h0 << 16) | (32'hFD << 8) | 32'h05));
      expect_reg(64'h204, 32'hFFFF_FF96, "Lab 1 acc (-106)");

      // Lab 2: 2-beat dot product -> 36
      tb.poke_ocl(.addr(64'h310), .data(32'h2));
      tb.poke_ocl(.addr(64'h300), .data(32'h0403_0201));
      tb.poke_ocl(.addr(64'h304), .data(32'h0807_0605));
      tb.poke_ocl(.addr(64'h308), .data(32'h0101_0101));
      tb.poke_ocl(.addr(64'h30C), .data(32'h0101_0101));
      tb.poke_ocl(.addr(64'h310), .data(32'h0));
      tb.poke_ocl(.addr(64'h300), .data(32'hFFFF_FFFF));
      tb.poke_ocl(.addr(64'h304), .data(32'h0202_0202));
      tb.poke_ocl(.addr(64'h308), .data(32'h0A0A_0A0A));
      tb.poke_ocl(.addr(64'h30C), .data(32'h0505_0505));
      tb.poke_ocl(.addr(64'h310), .data(32'h1));
      expect_reg(64'h314, 32'h2,  "Lab 2 backpressure status");
      expect_reg(64'h318, 32'd36, "Lab 2 dot product (36)");

      // Lab 4: silu_lut(+1.0) = +187 (0x000000bb), silu_lut(-1.0) = -69 (0xffffffbb)
      tb.poke_ocl(.addr(64'h400), .data(32'd16));
      do tb.peek_ocl(.addr(64'h408), .data(rd)); while (!rd[0]);
      expect_reg(64'h404, 32'h0000_00BB, "Lab 4 silu_lut(+1.0)");

      tb.poke_ocl(.addr(64'h400), .data(32'h0000_00F0)); // -16 in Q3.4 = -1.0
      do tb.peek_ocl(.addr(64'h408), .data(rd)); while (!rd[0]);
      expect_reg(64'h404, 32'hFFFF_FFBB, "Lab 4 silu_lut(-1.0)");

      #1us;
      tb.power_down();
      report_pass_fail_status();
      $finish;
   end
endmodule
