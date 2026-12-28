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
    // in_last marks the last BEAT of a vector. The
    // stream is just an endless sequence of beats; a K-element dot product spans ceil(K/P)
    // of them, and in_last=1 on the final one is the only framing. The flag rides down the
    // pipeline with its beat (s1_last, s2_last) so S3 knows when to emit and clear the
    // accumulator -- even when stalls and bubbles shift beats in time (README exercise 4).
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
    // A multiplier is just combinational logic, so LUTs can build one: partial products
    // (small AND/sign functions, one LUT6 each) summed on the CARRY8 carry chains. An 8x8
    // signed multiply is ~40-60 LUTs and meets 300+ MHz; cost grows ~quadratically with
    // operand width, which is why wide multiplies belong in DSP48E2s (27x18 hard multiplier)
    // instead -- see Lab 3's 24x16 scale multiply, the one DSP in that engine. Here even
    // without the attribute Vivado judges 8x8 too small for a DSP and uses LUTs anyway.
    //
    // use_dsp = "no" is therefore not about avoiding DSPs: it stops Vivado's DSP inference
    // from rebuilding "products into an adder tree" as a multiply-accumulate chain of P-1
    // adders (see Concepts in the README); with it the tree below stays a tree.
    (* use_dsp = "no" *)
    logic [P-1:0][PW-1:0] s1_prod;              // packed array: P products of PW bits each

    always_ff @(posedge clk) begin
        if (rst) begin
            s1_valid <= 1'b0;
        end else if (advance) begin
            s1_valid <= in_valid;               // a bubble (in_valid=0) flows down the pipe too
            s1_last  <= in_last;
            for (int p = 0; p < P; p++) begin       // fxl: multiply each lane; <=: nonblocking means happen in parallel
                // fxl: will be unrolled into parallel multipliers by the synthesizer
                // fxl: below, the logic and its output register in one statement 
                //  righthand-side is a combinational signed 8×8→16 multiplier.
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
    // fxl: always_comb - a fixed web of wires and adders. loop unrolled into physical adders
    //     b/c it's comb no ff, so the whole tree finishes within the same clock cycle.
    always_comb begin
        for (int p = 0; p < P; p++) t[p] = TW'($signed(s1_prod[p]));        // widen bits: sign-extend PW -> TW
        for (int l = 0; l < LOGP; l++)  // fxl: 3 levels of pairwise adds...
        // fxl: Blocking assignments (=). Each read sees the value most recently assigned within this same evaluation, 
        //      so level 1's t[0]+t[1] really takes level 0's pair sums. That's how the levels chain.
            for (int i = 0; i < (P >> (l + 1)); i++)
                t[i] = t[2*i] + t[2*i+1];       // in place: slot i is reused once its value is consumed
        tree_sum = t[0];     // fxl: root of tree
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
