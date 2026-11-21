// Lab 1 testbench: random int8 dot products through the MAC, checked against an integer model.
`timescale 1ns/1ps

module tb;
    logic               clk = 1'b0, rst = 1'b1;
    logic               in_valid = 1'b0, clear = 1'b0;
    logic signed [7:0]  a = '0, b = '0;
    logic signed [31:0] acc;

    always #5 clk = ~clk;
    mac_int8 dut (.*);

    int errors = 0;

    // Stream one dot product of length n; ~20% of cycles are idle (in_valid = 0).
    // Returns the expected value computed with plain SystemVerilog integers.
    task automatic run_dot(input int n, input bit worst_case, output longint want);
        int i = 0;
        want = 0;
        while (i < n) begin
            @(negedge clk);
            if (!worst_case && $urandom_range(0, 99) < 20) begin
                in_valid = 1'b0;                       // idle cycle: acc must hold
                continue;
            end
            in_valid = 1'b1;
            clear    = (i == 0);
            a        = worst_case ? -8'sd128 : 8'($urandom_range(0, 255));
            b        = worst_case ? -8'sd128 : 8'($urandom_range(0, 255));
            want    += longint'(a) * longint'(b);
            i++;
        end
        @(negedge clk);                                // last product was registered at the edge
        in_valid = 1'b0;
    endtask

    initial begin
        longint want;
        repeat (3) @(negedge clk);
        rst = 1'b0;
        for (int t = 0; t < 50; t++) begin
            run_dot($urandom_range(1, 300), 1'b0, want);
            if (acc !== 32'(want)) begin
                $display("ERROR dot %0d: acc=%0d want=%0d", t, acc, want);
                errors++;
            end
        end
        run_dot(1000, 1'b1, want);                     // -128 * -128 = +16384, 1000 times
        if (acc !== 32'(want)) begin $display("ERROR worst case: %0d", acc); errors++; end

        if (errors == 0) $display("50 random dot products + worst case match\nTEST PASSED");
        else             $fatal(1, "TEST FAILED with %0d errors", errors);
        $finish;
    end
endmodule
