// Lab 4 testbench: all 256 inputs back to back; outputs must arrive exactly one cycle later.
// Expected values come from gen_silu_rom.py (written to build/vectors/silu_expected.hex).
`timescale 1ns/1ps

module tb;
    logic               clk = 1'b0, rst = 1'b1, in_valid = 1'b0, out_valid;
    logic signed [7:0]  x_q = '0;
    logic signed [15:0] y_q;
    logic [15:0]        expected [256];

    always #5 clk = ~clk;
    silu_lut dut (.*);                          // ROM_FILE defaults to "silu_rom.hex" (cwd = lab dir)

    // The 16-lane bank rides the same sweep: lane i gets x_q + i, so every lane sees all
    // 256 inputs over the run and no two lanes agree on a cycle.
    localparam int P = 16;
    logic [8*P-1:0]  x_bus;
    logic [16*P-1:0] y_bus;
    logic            bank_valid;
    always_comb for (int i = 0; i < P; i++) x_bus[8*i +: 8] = 8'(x_q + i);
    silu_bank #(.P(P)) bank (.clk(clk), .rst(rst), .in_valid(in_valid),
                             .x_bus(x_bus), .out_valid(bank_valid), .y_bus(y_bus));

    int errors = 0, n_out = 0;
    int sent [$];                               // inputs in flight, to know what each output is for

    initial $readmemh("build/vectors/silu_expected.hex", expected);

    initial begin                               // driver: one new input every cycle
        repeat (2) @(negedge clk);
        rst = 1'b0;
        for (int x = -128; x < 128; x++) begin
            @(negedge clk);
            in_valid = 1'b1;
            x_q      = 8'(x);
        end
        @(negedge clk);
        in_valid = 1'b0;
    end

    initial forever begin                       // checker, evaluated at every rising edge
        @(posedge clk);
        if (out_valid) begin
            automatic int x = sent.pop_front();
            if (y_q !== expected[x & 255]) begin
                $display("ERROR x_q=%0d: got %0d want %0d", x, y_q, $signed(expected[x & 255]));
                errors++;
            end
            if (bank_valid !== 1'b1) begin
                $display("ERROR: bank_valid=%b while out_valid=1", bank_valid);
                errors++;
            end
            for (int i = 0; i < P; i++)
                if (y_bus[16*i +: 16] !== expected[(x + i) & 255]) begin
                    $display("ERROR bank lane %0d x_q=%0d: got %0d want %0d", i, (x + i),
                             $signed(y_bus[16*i +: 16]), $signed(expected[(x + i) & 255]));
                    errors++;
                end
            n_out++;
        end
        if (in_valid) sent.push_back(int'(x_q));   // pushed after the pop: models 1-cycle latency
    end

    initial begin
        wait (n_out == 256);
        @(negedge clk);
        if (out_valid) begin $display("ERROR: extra output"); errors++; end
        if (errors == 0) $display("256/256 inputs correct on silu_lut and all 16 bank lanes, latency 1 cycle\nTEST PASSED");
        else             $fatal(1, "TEST FAILED with %0d errors", errors);
        $finish;
    end
endmodule
