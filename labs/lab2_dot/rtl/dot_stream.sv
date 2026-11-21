// Lab 2: a P-lane streaming dot-product engine with valid/ready handshakes.
//
//  in stream  : each beat carries P pairs (a_p, b_p) of int8; in_last marks a vector's final beat
//  out stream : one int32 dot product per vector
//
//  Pipeline (1 beat per cycle throughput, 3-cycle latency):
//
//      in ──► [S1: P multipliers] ──► [S2: adder tree] ──► [S3: accumulator] ──► out
//
//  Handshake rule (AXI-Stream style): a beat moves when valid && ready are both 1 at a clock edge.
//  Backpressure: if the consumer holds out_ready low while out_valid is high, the whole pipeline
//  freezes ("global stall") and in_ready drops so the producer waits. Simple and correct; the cost
//  is that in_ready depends combinationally on out_ready (see the README exercise on skid buffers).
module dot_stream #(
    parameter int P = 8                         // lanes per beat; must be a power of two
) (
    input  logic                clk,
    input  logic                rst,
    // input stream
    input  logic                in_valid,
    output logic                in_ready,
    input  logic [8*P-1:0]      in_a,           // lane p = in_a[8p +: 8], signed int8
    input  logic [8*P-1:0]      in_b,
    input  logic                in_last,
    // output stream
    output logic                out_valid,
    input  logic                out_ready,
    output logic signed [31:0]  out_data
);
    localparam int LOGP = $clog2(P);
    localparam int PW   = 16;                   // product width: int8 * int8
    localparam int TW   = PW + LOGP;            // adder-tree output width: grows log2(P) bits

    // ------------------------------------------------------------------ flow control
    logic advance;                              // 1 = every pipeline stage may move this cycle
    assign advance  = !(out_valid && !out_ready);
    assign in_ready = advance;

    // ------------------------------------------------------------------ S1: multiply
    logic                 s1_valid, s1_last;
    logic [P-1:0][PW-1:0] s1_prod;              // packed array: P products of PW bits each

    always_ff @(posedge clk) begin
        if (rst) begin
            s1_valid <= 1'b0;
        end else if (advance) begin
            s1_valid <= in_valid;               // a bubble (in_valid=0) flows down the pipe too
            s1_last  <= in_last;
            for (int p = 0; p < P; p++) begin
                s1_prod[p] <= PW'($signed(in_a[8*p +: 8]) * $signed(in_b[8*p +: 8]));
            end
        end
    end

    // ------------------------------------------------------------------ S2: balanced adder tree
    // Level by level: P values -> P/2 pair sums -> P/4 -> ... -> 1. Depth = log2(P) adders,
    // versus P-1 adders in a row for a simple running sum. Shorter depth = faster clock.
    // The loops below are unrolled at elaboration time; they describe P-1 adders, not a program.
    logic signed [TW-1:0] t [P];               // scratch, written and read in this block only
    logic signed [TW-1:0] tree_sum;
    always_comb begin
        for (int p = 0; p < P; p++) t[p] = TW'($signed(s1_prod[p]));        // sign-extend PW -> TW
        for (int l = 0; l < LOGP; l++)
            for (int i = 0; i < (P >> (l + 1)); i++)
                t[i] = t[2*i] + t[2*i+1];       // in place: slot i is reused once its value is consumed
        tree_sum = t[0];
    end

    logic                  s2_valid, s2_last;
    logic signed [TW-1:0]  s2_sum;
    always_ff @(posedge clk) begin
        if (rst) begin
            s2_valid <= 1'b0;
        end else if (advance) begin
            s2_valid <= s1_valid;
            s2_last  <= s1_last;
            s2_sum   <= tree_sum;
        end
    end

    // ------------------------------------------------------------------ S3: accumulate, emit on last
    logic signed [31:0] acc, acc_next;
    assign acc_next = acc + 32'(s2_sum);       // size cast of a signed value sign-extends

    always_ff @(posedge clk) begin
        if (rst) begin
            acc       <= '0;
            out_valid <= 1'b0;
        end else if (advance) begin
            out_valid <= 1'b0;                  // the previous result (if any) was accepted
            if (s2_valid) begin
                if (s2_last) begin
                    out_data  <= acc_next;
                    out_valid <= 1'b1;
                    acc       <= '0;
                end else begin
                    acc <= acc_next;
                end
            end
        end
    end
endmodule
