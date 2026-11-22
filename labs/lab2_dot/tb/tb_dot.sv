// Lab 2 testbench: valid/ready driver + monitor with random stalls on both sides.
//
// Two initial blocks run in parallel, like two independent pieces of hardware:
//   producer : sends beats, randomly inserting idle cycles, never dropping valid once raised
//   consumer : randomly applies backpressure (out_ready = 0), checks results in order
// A handshake happens at a rising edge where valid && ready. We drive at the falling edge
// and sample at the rising edge, so the values we see are the ones the DUT sampled.
`timescale 1ns/1ps

module tb #(
    parameter int P          = 8,
    parameter int N_VEC      = 200,
    parameter int VALID_PCT  = 70,     // producer offers a new beat with this probability
    parameter int READY_PCT  = 60      // consumer is ready with this probability
);
    logic               clk = 1'b0, rst = 1'b1;
    // fxl: below - wired to DUT
    logic               in_valid = 1'b0, in_ready, in_last = 1'b0;
    logic [8*P-1:0]     in_a = '0, in_b = '0;
    logic               out_valid, out_ready = 1'b0;
    logic signed [31:0] out_data;

    always #5 clk = ~clk;
    dot_stream #(.P(P)) dut (.*);

    longint expected [$];                      // queue: results in the order they must appear
    int     errors = 0, n_got = 0, n_beats = 0;
    longint t_first = -1, t_last = 0, cycle = 0;

    always @(posedge clk) cycle <= cycle + 1;

    // ---------------------------------------------------------------- producer
    initial begin
        repeat (3) @(negedge clk);
        rst = 1'b0;
        for (int v = 0; v < N_VEC; v++) begin
            // NOTE: variables declared inside an initial block are STATIC by default: an
            // initializer like `longint sum = 0;` would run once at time 0, not every loop
            // iteration. Declare them `automatic`, or assign them explicitly as here.
            int     nb;
            longint sum;
            nb  = $urandom_range(1, 6);              // beats in this vector
            sum = 0;
            for (int j = 0; j < nb; j++) begin
                // build one beat of P random int8 pairs
                for (int p = 0; p < P; p++) begin
                    logic signed [7:0] a8, b8;           // assigned before use, so static is fine
                    a8 = 8'($urandom_range(0, 255));
                    b8 = 8'($urandom_range(0, 255));
                    in_a[8*p +: 8] = a8;
                    in_b[8*p +: 8] = b8;
                    sum += longint'(a8) * longint'(b8);
                end
                in_last = (j == nb - 1);
                // optional idle cycles BEFORE raising valid (allowed by the protocol)
                while ($urandom_range(0, 99) >= VALID_PCT) begin
                    in_valid = 1'b0;
                    @(negedge clk);
                end
                in_valid = 1'b1;
                // hold the beat until it is accepted at a rising edge
                do @(posedge clk); while (!(in_valid && in_ready));
                if (t_first < 0) t_first = cycle;
                n_beats++;
                @(negedge clk);
            end
            expected.push_back(sum);
        end
        in_valid = 1'b0;
    end

    // ---------------------------------------------------------------- consumer
    initial begin
        while (n_got < N_VEC) begin
            @(negedge clk);
            out_ready = ($urandom_range(0, 99) < READY_PCT);
            @(posedge clk);
            if (out_valid && out_ready) begin
                longint want;
                if (expected.size() == 0) begin
                    $display("ERROR: output %0d arrived before its input finished", n_got);
                    errors++;
                end else begin
                    want = expected.pop_front();
                    if (out_data !== 32'(want)) begin
                        $display("ERROR vector %0d: got %0d want %0d", n_got, out_data, want);
                        errors++;
                    end
                end
                n_got++;
                t_last = cycle;
            end
        end
        $display("P=%0d: %0d dot products, %0d beats in %0d cycles (%.3f beats/cycle) with VALID_PCT=%0d READY_PCT=%0d",
                 P, n_got, n_beats, t_last - t_first + 1, real'(n_beats) / real'(t_last - t_first + 1),
                 VALID_PCT, READY_PCT);
        if (errors == 0) $display("TEST PASSED");
        else             $fatal(1, "TEST FAILED with %0d errors", errors);
        $finish;
    end

    initial begin                                    // watchdog
        #10ms $fatal(1, "TEST FAILED: timeout");
    end
endmodule
