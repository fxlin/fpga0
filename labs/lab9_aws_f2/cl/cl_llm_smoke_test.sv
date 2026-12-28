// Lab 9: a smoke test for the AWS HDK simulation environment (shell BFM + your CL).
// Copied into $CL_DIR/verif/tests/ by apply_to_cl.py; run with
//     cd $CL_DIR/verif/scripts && make TEST=cl_llm_smoke_test
// It talks to the accelerator only through tb.poke_ocl / tb.peek_ocl, the same OCL path the
// host uses over PCIe, and runs one tiny GEMV whose answer is easy to compute by hand:
//   1 row, K = 32 (2 beats), G = 32, every weight = +1, scale = 1, every activation = +2
//   => y = 32 * (1 * 2) * 1 = 64
`include "common_base_test.svh"

module cl_llm_smoke_test();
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

      expect_reg(64'h00, 32'h4C4C_4D31, "ID");
      expect_reg(64'h24, 32'h090D_1010, "CFG");             // {log2 512, log2 8192, MAX_K_BEATS 16, P 16}

      // weights: 2 beats of sixteen int4 +1's; the group scale (1) rides on the 2nd beat
      tb.poke_ocl(.addr(64'h30), .data(32'h0));            // W_ADDR = 0
      for (int b = 0; b < 2; b++) begin
         tb.poke_ocl(.addr(64'h34), .data(32'h1111_1111));
         tb.poke_ocl(.addr(64'h38), .data(32'h1111_1111));
         tb.poke_ocl(.addr(64'h3C), .data(b == 1 ? 32'h1 : 32'h0));   // commit
      end
      // activations: 2 words of sixteen int8 +2's
      tb.poke_ocl(.addr(64'h40), .data(32'h0));            // A_ADDR = 0
      for (int w = 0; w < 2; w++)
         for (int i = 0; i < 4; i++)
            tb.poke_ocl(.addr(64'h44 + 4 * i), .data(32'h0202_0202));   // A_D3 (0x50) commits
      // command: base 0, 2 beats, 1 row, K/P = 2, G/P = 2, start
      tb.poke_ocl(.addr(64'h10), .data(32'd0));
      tb.poke_ocl(.addr(64'h14), .data(32'd2));
      tb.poke_ocl(.addr(64'h18), .data(32'd1));
      tb.poke_ocl(.addr(64'h1C), .data(32'd2));
      tb.poke_ocl(.addr(64'h20), .data(32'd2));
      tb.poke_ocl(.addr(64'h04), .data(32'd1));
      do tb.peek_ocl(.addr(64'h08), .data(rd)); while (!rd[1]);
      tb.poke_ocl(.addr(64'h60), .data(32'h0));            // R_ADDR = 0
      expect_reg(64'h64, 32'd64, "result row 0 (low)");
      expect_reg(64'h68, 32'd0,  "result row 0 (high)");

      #1us;
      tb.power_down();
      report_pass_fail_status();
      $finish;
   end
endmodule
