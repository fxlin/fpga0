// Lab 0 testbench: a self-checking SystemVerilog testbench (runs in Vivado xsim or Verilator).
//
// DUT - device under test
// The timing discipline used in every testbench in this course:
//   * drive DUT inputs on the FALLING edge  (mid-cycle, far from the sampling edge)
//   * check DUT outputs just before the RISING edge, i.e. at the falling edge too,
//     and model what the flip-flops will do when the rising edge arrives
// Because inputs never change near a rising edge, there are no simulator race conditions.
`timescale 1ns/1ps


// So the testbench's `model`, `errors` and `wraps` are plain variables inside the simulator process;
// no flip-flop holds them. 

// fxl: 
// Think of the module as several independent processes that all start at time 0 and run concurrently, 
// coordinated by one simulated clock. 
// It is not a program that runs top to bottom: the order of always and initial in the file doesn't matter

module tb;
    localparam int WIDTH = 8;

    logic             clk = 1'b0;
    logic             rst = 1'b1;
    logic             en  = 1'b0;
    logic [WIDTH-1:0] count;
    logic             wrap;

    // fxl: starts at time 0, runs forever
    always #5 clk = ~clk;                      // 100 MHz   (fxl: wait 5 time units (defined by timescale), then invert clock)
    // fxl: waveform has rising edges at 5, 15, 25 ns and so on, and falling edges at 10, 20, 30 ns.
    //      The 100 MHz here says nothing about how fast the design can run

    counter #(.WIDTH(WIDTH)) dut (.*);         // .* connects ports to same-named signals

    int model  = 0;     // the testbench's own software copy of what the counter's value should be,
    int errors = 0;
    int wraps  = 0;

    // fxl: starts at time 0, runs once
    //     @(negedge clk) sleeps until that event happens
    initial begin
        repeat (3) @(negedge clk);
        rst = 1'b0;
        for (int cycle = 0; cycle < 1000; cycle++) begin      // fxl: each iteration is one clock cycle
            @(negedge clk);
            // 1. outputs now reflect the state after the previous rising edge
            if (count !== WIDTH'(model)) begin      // fxl: WIDTH' casts model to the same width as the counter
                $display("ERROR cycle %0d: count=%0d model=%0d", cycle, count, model);
                errors++;
            end
            // 2. drive this cycle's input; wrap is combinational, so check it right after
            en = ($urandom_range(0, 99) < 80);
            #1;     // fxl: wait 1 time unit... to check wrap
            if (wrap !== (en && model == (1 << WIDTH) - 1)) begin
                $display("ERROR cycle %0d: wrap=%0b", cycle, wrap);
                errors++;
            end
            wraps += int'(wrap);
            // 3. what the flip-flops will do at the next rising edge
            if (en) model = (model + 1) % (1 << WIDTH);
        end
        // reset has priority over enable
        @(negedge clk); rst = 1'b1; en = 1'b1;
        @(negedge clk);
        if (count !== '0) begin $display("ERROR: reset did not win"); errors++; end

        if (errors == 0) $display("1000 cycles checked, counter wrapped %0d times\nTEST PASSED", wraps);
        else             $fatal(1, "TEST FAILED with %0d errors", errors);
        $finish;
    end
endmodule
