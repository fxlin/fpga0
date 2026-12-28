// Lab 3: a W4A8 GEMV engine: the core of LLM decode.
//
//   y[n] = sum_g  m[n,g] * ( sum_{k in group g}  q[n,k] * x[k] )
//
//   q : int4 weights, streamed from memory row by row, P per beat (this is the "HBM stream")
//   m : uint16 per-group scale mantissa, carried on the last beat of each group
//   x : int8 activation vector, written once into an on-chip buffer, reused by every row
//   y : int48 per row (software multiplies by the float scales; see common/quant.py)
//
// Why GEMV? At batch 1, every decode step multiplies each weight matrix by ONE vector.
// Each weight is used exactly once, so the engine is sized by memory bandwidth:
// it must consume one full beat (P weights) every cycle, and nothing else matters as much.
//
// Pipeline (one beat per cycle; 5 stages, 6 with REG_PROD=1):
//
//   w beat ─► S1 fetch x[kb] ─► [M: register products] ─► S2 P int4*int8 products + adder tree
//          ─► S3 group partial sum ─► S4 psum * scale (a DSP multiply) ─► S5 row accumulator ─► y
//
// Execution model (no central FSM): every always_ff block below is an independent bank of
// flip-flops firing in parallel on every rising clock edge. Stages stay coordinated via two
// mechanisms: (1) a shared `advance` enable that freezes or shifts all stages in lockstep on
// downstream stalls, and (2) traveling local flags (`*_valid`, `*_glast`, `*_rlast`) that ride
// alongside each beat so each stage reacts only to the beat arriving at its input.
//
// Constraints (checked by the host): G % P == 0, K % G == 0, K <= P * MAX_K_BEATS.
module gemv_w4a8 #(
    parameter int P           = 16,             // int4 weights per beat (power of two)
    parameter int MAX_K_BEATS = 16,             // activation buffer depth in beats (>= 2)
    parameter int ACC_W       = 48,             // row accumulator width (a DSP48 accumulator is 48)
    parameter bit REG_PROD    = 1               // register products before the adder tree (Lab 6)
) (
    input  logic                            clk,
    input  logic                            rst,
    input  logic                            clear,       // reset counters/accumulators before a new GEMV
    // configuration: hold stable while a GEMV runs
    input  logic [7:0]                      cfg_k_beats, // K / P  : beats per row
    input  logic [7:0]                      cfg_g_beats, // G / P  : beats per scale group
    // activation buffer write port (simple memory-mapped write, no handshake)
    //    fxl: below used to load from SRAM
    input  logic                            act_we,      // fxl: host controlled, so it decides when writes happen
    input  logic [$clog2(MAX_K_BEATS)-1:0]  act_addr,    // fxl: a 4bit number
    input  logic [8*P-1:0]             act_wdata,   // lane p = act_wdata[8p +: 8]
    // weight stream
    input  logic                       w_valid,
    output logic                       w_ready,
    input  logic [4*P-1:0]             w_data,      // lane p = w_data[4p +: 4], signed int4
    input  logic [15:0]                w_scale,     // only used on the last beat of a group
    // result stream: one value per matrix row, in row order
    output logic                       y_valid,
    input  logic                       y_ready,
    output logic signed [ACC_W-1:0]    y_data
);
    localparam int AW   = $clog2(MAX_K_BEATS);
    localparam int LOGP = $clog2(P);
    localparam int PW   = 12;                   // int4 * int8 product: |-8 * -128| = 1024 needs 12 bits
    localparam int TW   = PW + LOGP;            // adder-tree output
    localparam int SW   = 24;                   // group partial sum (plenty for G <= 2048)

    // ------------------------------------------------------------------ flow control
    logic advance, fire;
    assign advance = !(y_valid && !y_ready);   // global stall when the result can't be delivered
    assign w_ready = advance;
    assign fire    = w_valid && w_ready;

    // ------------------------------------------------------------------ activation buffer
    // Small (K * 8 bits), read every cycle, so it lives in on-chip RAM next to the datapath. (distributed RAM in LUT)
    logic [8*P-1:0] act_mem [MAX_K_BEATS];   // fxl: 16 words of 128 bits each. 
    always_ff @(posedge clk) begin
        if (act_we) act_mem[act_addr] <= act_wdata;  // fxl: host controls act_we
    end

    // ------------------------------------------------------------------ position counters
    // Where in the matrix is the beat being accepted right now?
    logic [7:0] k_beat_cnt, g_beat_cnt;        // beat index within row, within group
    logic       in_glast, in_rlast;
    assign in_glast = (g_beat_cnt == cfg_g_beats - 8'd1);
    assign in_rlast = (k_beat_cnt == cfg_k_beats - 8'd1);

    //   fxl:each always_ff is a group of pipeline ff. every signal assigned "<=" become ff
    //   between two ff blocks are comb logic...
    always_ff @(posedge clk) begin
        if (rst || clear) begin
            k_beat_cnt <= '0;
            g_beat_cnt <= '0;
        end else if (fire) begin
            k_beat_cnt <= in_rlast ? 8'd0 : k_beat_cnt + 8'd1;
            g_beat_cnt <= in_glast ? 8'd0 : g_beat_cnt + 8'd1;
        end
    end

    // ------------------------------------------------------------------ S1: register beat + fetch x
    logic           s1_valid, s1_glast, s1_rlast;
    logic [4*P-1:0] s1_w;
    logic [8*P-1:0] s1_x;
    logic [15:0]    s1_scale;
    always_ff @(posedge clk) begin
        if (rst || clear) begin
            s1_valid <= 1'b0;
        end else if (advance) begin
            s1_valid <= fire;
            s1_w     <= w_data;
            s1_x     <= act_mem[k_beat_cnt[AW-1:0]];
            s1_scale <= w_scale;
            s1_glast <= in_glast;
            s1_rlast <= in_rlast;
        end
    end

    // ------------------------------------------------------------------ S2: P products + adder tree
    // use_dsp = "no": keep these small multiplies in LUTs. Without it Vivado's DSP inference
    // reads "products into an adder tree" as a multiply-accumulate cascade, then builds that
    // cascade from LUTs anyway (4x8 is too small for a DSP48E2 by default). The tree below ends
    // up as a chain of P-1 adders: 31 logic levels and 163 MHz at P=16, against 11 levels and
    // 320 MHz with the attribute (Vivado 2025.2, KU5P, 4 ns target). See Lab 6.
    (* use_dsp = "no" *) logic [P-1:0][PW-1:0] prod;
    for (genvar p = 0; p < P; p++) begin : g_mul
        // int4 x int8. The PW'() cast sizes the multiply to 12 bits so nothing is truncated.
        assign prod[p] = PW'($signed(s1_w[4*p +: 4]) * $signed(s1_x[8*p +: 8]));
    end

    // Optional pipeline register between the multipliers and the adder tree (Lab 6 measures why).
    // REG_PROD=0: multiply + whole tree in one clock period  -> long path, low Fmax
    // REG_PROD=1: one extra cycle of latency, roughly half the logic per cycle -> higher Fmax
    logic [P-1:0][PW-1:0] prod_t;              // products as seen by the tree
    logic                 m_valid, m_glast, m_rlast;
    logic [15:0]          m_scale;
    if (REG_PROD) begin : g_reg_prod
        always_ff @(posedge clk) begin
            if (rst || clear) begin
                m_valid <= 1'b0;
            end else if (advance) begin
                m_valid <= s1_valid;
                prod_t  <= prod;
                m_scale <= s1_scale;
                m_glast <= s1_glast;
                m_rlast <= s1_rlast;
            end
        end
    end else begin : g_no_reg_prod
        assign prod_t  = prod;
        assign m_valid = s1_valid;
        assign m_scale = s1_scale;
        assign m_glast = s1_glast;
        assign m_rlast = s1_rlast;
    end

    logic signed [TW-1:0] t [P];               // balanced adder tree, same structure as Lab 2
    logic signed [TW-1:0] tree_sum;
    always_comb begin
        for (int p = 0; p < P; p++) t[p] = TW'($signed(prod_t[p]));
        for (int l = 0; l < LOGP; l++)
            for (int i = 0; i < (P >> (l + 1)); i++)
                t[i] = t[2*i] + t[2*i+1];
        tree_sum = t[0];
    end

    logic                 s2_valid, s2_glast, s2_rlast;
    logic signed [TW-1:0] s2_sum;
    logic [15:0]          s2_scale;
    always_ff @(posedge clk) begin
        if (rst || clear) begin
            s2_valid <= 1'b0;
        end else if (advance) begin
            s2_valid <= m_valid;
            s2_sum   <= tree_sum;
            s2_scale <= m_scale;
            s2_glast <= m_glast;
            s2_rlast <= m_rlast;
        end
    end

    // ------------------------------------------------------------------ S3: group partial sum
    logic signed [SW-1:0] psum, psum_next;
    assign psum_next = psum + SW'(s2_sum);

    logic                 s3_valid, s3_rlast;
    logic signed [SW-1:0] s3_gsum;
    logic [15:0]          s3_scale;
    always_ff @(posedge clk) begin
        if (rst || clear) begin
            psum     <= '0;
            s3_valid <= 1'b0;
        end else if (advance) begin
            s3_valid <= s2_valid && s2_glast;   // emit one value per completed group
            s3_gsum  <= psum_next;
            s3_scale <= s2_scale;
            s3_rlast <= s2_rlast;
            if (s2_valid) psum <= s2_glast ? '0 : psum_next;
        end
    end

    // ------------------------------------------------------------------ S4: apply the group scale
    // 24-bit signed x 17-bit signed (the uint16 scale with a 0 sign bit): one DSP multiply.
    logic                    s4_valid, s4_rlast;
    logic signed [ACC_W-1:0] s4_scaled;
    always_ff @(posedge clk) begin
        if (rst || clear) begin
            s4_valid <= 1'b0;
        end else if (advance) begin
            s4_valid  <= s3_valid;
            s4_scaled <= ACC_W'($signed(s3_gsum) * $signed({1'b0, s3_scale}));
            s4_rlast  <= s3_rlast;
        end
    end

    // ------------------------------------------------------------------ S5: row accumulator -> output
    logic signed [ACC_W-1:0] acc, acc_next;
    assign acc_next = acc + s4_scaled;

    always_ff @(posedge clk) begin
        if (rst || clear) begin
            acc     <= '0;
            y_valid <= 1'b0;
        end else if (advance) begin
            y_valid <= 1'b0;
            if (s4_valid) begin
                if (s4_rlast) begin
                    y_data  <= acc_next;
                    y_valid <= 1'b1;
                    acc     <= '0;
                end else begin
                    acc <= acc_next;
                end
            end
        end
    end
endmodule
