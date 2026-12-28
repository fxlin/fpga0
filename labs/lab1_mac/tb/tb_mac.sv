// Lab 1 testbench: random int8 dot products through the MAC, checked against an integer model.
`timescale 1ns/1ps

module tb;
    // Testbench signals, one per DUT port, with the same names and widths as the ports.
    // The testbench drives the six inputs; acc is driven by the DUT and only read here.
    logic               clk = 1'b0, rst = 1'b1;
    logic               in_valid = 1'b0, clear = 1'b0;
    logic signed [7:0]  a = '0, b = '0;
    logic signed [31:0] acc;

    always #5 clk = ~clk;

    // Instantiate the DUT. `.*` connects every port to the signal of the same name in this
    // module, so it is shorthand for
    //   mac_int8 dut (.clk(clk), .rst(rst), .in_valid(in_valid), .clear(clear),
    //                 .a(a), .b(b), .acc(acc));
    mac_int8 dut (.*);

    int errors = 0;

    // Stream one dot product of length n; ~20% of cycles are idle (in_valid = 0).
    // Returns the expected value computed with plain SystemVerilog integers.
    // The task is declared inside module tb, so it reads and writes tb's signals directly:
    // assigning a, b, in_valid or clear below drives the DUT's inputs through the `.*` wiring.
    // They are not task arguments.
    // worst_case = 1: a = b = -128 on every cycle with no idle cycles. +16384 is the largest int8
    // product and the only one that needs all 16 signed product bits.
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
        for (int t = 0; t < 50; t++) begin      // fxl: 50 trials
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
