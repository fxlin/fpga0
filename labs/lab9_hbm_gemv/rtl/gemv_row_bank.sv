// Lab 9: Single-PC Row-Parallel W4A8 GEMV Bank (R parallel rows x P lanes = 128 MACs/cycle).
//
// Consumes one dense 512-bit beat per cycle from a single HBM2/HBM2e pseudo-channel:
//   * Interleaved scale-block format (4.125 bits/weight at G=128 vs. Lab 7's 8.0 bits/weight):
//       - Before every chunk of up to S_GROUPS=4 scale groups (and at the start of every R-row
//         tile), 1 x 512-bit scale beat loads scale_buf[0..3][0..R-1] (32 x uint16).
//       - Followed by up to 4 * cfg_g_beats pure 512-bit weight beats, where lane group r
//         (w_data[4*P*r +: 4*P]) holds P signed int4 weights for parallel row r.
//   * Shared BRAM activation buffer (act_mem): MAX_K_BEATS words of 8*P bits (default 512 x 128b
//     = 8 KiB = 2 x RAMB36E2, supporting K <= 8,192). Read once per beat and broadcast to all R
//     row datapaths.
//   * Each row r runs Lab 3's 6-stage REG_PROD=1 pipeline (4-level LUT adder tree + 1 DSP48E2 for
//     S4-S5 scale multiply & 48-bit row accumulation), keeping Fmax high (~300+ MHz) without a
//     wide 128-input combinational adder tree.
//   * Output: when a row-tile finishes, all R=8 sign-extended int64 results emit in 1 cycle as a
//     single 512-bit beat (row r in y_data[64*r +: 64]).
module gemv_row_bank #(
    parameter int R           = 8,    // parallel rows per HBM channel (R*P*4 must equal 512)
    parameter int P           = 16,   // int4 lanes per row (power of two)
    parameter int MAX_K_BEATS = 512,  // BRAM depth in P-element beats (512 -> K <= 8,192)
    parameter int ACC_W       = 48    // DSP48E2 accumulator width
) (
    input  logic                            clk,
    input  logic                            rst,
    input  logic                            clear,
    // Configuration (hold stable during a GEMV)
    input  logic [15:0]                     cfg_k_beats,  // K / P  (up to MAX_K_BEATS)
    input  logic [15:0]                     cfg_g_beats,  // G / P  (e.g., 8 for G=128, P=16)
    // Shared activation BRAM write port
    input  logic                            act_we,
    input  logic [$clog2(MAX_K_BEATS)-1:0]  act_addr,
    input  logic [8*P-1:0]                  act_wdata,
    // Dense 512-bit interleaved scale/weight stream (from HBM PC read DMA)
    input  logic                            w_valid,
    output logic                            w_ready,
    input  logic [511:0]                    w_data,
    // Result stream: one 512-bit beat (R x int64 sign-extended) per R-row tile
    output logic                            y_valid,
    input  logic                            y_ready,
    output logic [R*64-1:0]                 y_data
);
    localparam int AW       = $clog2(MAX_K_BEATS);
    localparam int LOGP     = $clog2(P);
    localparam int PW       = 12;          // int4 * int8 product width
    localparam int TW       = PW + LOGP;   // 16-bit adder tree output
    localparam int SW       = 24;          // group partial sum (safe for G <= 2048)
    localparam int S_GROUPS = 512 / (16 * R); // 4 scale groups per 512-bit scale beat

    // ------------------------------------------------------------------ flow control
    logic advance, fire;
    assign advance = !(y_valid && !y_ready);
    assign w_ready = advance;
    assign fire    = w_valid && w_ready;

    // ------------------------------------------------------------------ shared BRAM activation buffer
    // 512 x 128b = 64 Kb -> Vivado infers 2 x RAMB36E2 (SDP 512x72b) with zero LUTs spent on RAM.
    (* ram_style = "block" *) logic [8*P-1:0] act_mem [MAX_K_BEATS];
    always_ff @(posedge clk) begin
        if (act_we) act_mem[act_addr] <= act_wdata;
    end

    // ------------------------------------------------------------------ scale-beat parser & counters
    logic        expect_scale;
    logic [511:0] scale_buf;               // S_GROUPS x R x uint16 scales
    logic [15:0] k_beat_cnt, g_beat_cnt;
    logic [1:0]  g_slot;                   // 0..3 within current 4-group scale block

    wire in_glast = (g_beat_cnt == cfg_g_beats - 16'd1);
    wire in_rlast = (k_beat_cnt == cfg_k_beats - 16'd1);
    wire mac_fire = fire && !expect_scale;

    always_ff @(posedge clk) begin
        if (rst || clear) begin
            expect_scale <= 1'b1;
            scale_buf    <= 512'd0;
            k_beat_cnt   <= 16'd0;
            g_beat_cnt   <= 16'd0;
            g_slot       <= 2'd0;
        end else if (fire) begin
            if (expect_scale) begin
                scale_buf    <= w_data;
                expect_scale <= 1'b0;
            end else begin
                k_beat_cnt <= in_rlast ? 16'd0 : k_beat_cnt + 16'd1;
                g_beat_cnt <= in_glast ? 16'd0 : g_beat_cnt + 16'd1;
                if (in_rlast) begin
                    g_slot       <= 2'd0;
                    expect_scale <= 1'b1;
                end else if (in_glast) begin
                    g_slot <= g_slot + 2'd1;
                    if (g_slot == 2'(S_GROUPS - 1)) begin
                        expect_scale <= 1'b1;
                    end
                end
            end
        end
    end

    // ------------------------------------------------------------------ S1: shared BRAM read + beat latch
    logic [8*P-1:0] s1_x;
    always_ff @(posedge clk) begin
        if (advance) s1_x <= act_mem[k_beat_cnt[AW-1:0]];
    end

    logic               s1_valid, s1_glast, s1_rlast;
    logic [511:0]       s1_w;
    logic [R-1:0][15:0] s1_scale;

    always_ff @(posedge clk) begin
        if (rst || clear) begin
            s1_valid <= 1'b0;
            s1_glast <= 1'b0;
            s1_rlast <= 1'b0;
        end else if (advance) begin
            s1_valid <= mac_fire;
            s1_w     <= w_data;
            s1_glast <= in_glast;
            s1_rlast <= in_rlast;
            for (int r = 0; r < R; r++) begin
                s1_scale[r] <= scale_buf[(int'(g_slot) * R + r) * 16 +: 16];
            end
        end
    end

    // ------------------------------------------------------------------ shared pipeline control flags
    logic m_valid, m_glast, m_rlast;
    logic t_valid, t_glast, t_rlast;
    logic s2_valid, s2_glast, s2_rlast;
    logic s3_valid, s3_rlast;
    logic s4_valid, s4_rlast;

    always_ff @(posedge clk) begin
        if (rst || clear) begin
            m_valid  <= 1'b0;
            m_glast  <= 1'b0;
            m_rlast  <= 1'b0;
            t_valid  <= 1'b0;
            t_glast  <= 1'b0;
            t_rlast  <= 1'b0;
            s2_valid <= 1'b0;
            s2_glast <= 1'b0;
            s2_rlast <= 1'b0;
            s3_valid <= 1'b0;
            s3_rlast <= 1'b0;
            s4_valid <= 1'b0;
            s4_rlast <= 1'b0;
        end else if (advance) begin
            m_valid  <= s1_valid;
            m_glast  <= s1_glast;
            m_rlast  <= s1_rlast;
            t_valid  <= m_valid;
            t_glast  <= m_glast;
            t_rlast  <= m_rlast;
            s2_valid <= t_valid;
            s2_glast <= t_glast;
            s2_rlast <= t_rlast;
            s3_valid <= s2_valid && s2_glast;
            s3_rlast <= s2_rlast;
            s4_valid <= s3_valid;
            s4_rlast <= s3_rlast;
        end
    end

    // ------------------------------------------------------------------ R parallel row datapaths
    logic [R-1:0][63:0] y_rows;

    for (genvar r = 0; r < R; r++) begin : g_row
        // S2a: P int4 x int8 products in LUTs (keep adder tree balanced; see Lab 5)
        (* use_dsp = "no" *) logic [P-1:0][PW-1:0] prod;
        for (genvar p = 0; p < P; p++) begin : g_mul
            assign prod[p] = PW'($signed(s1_w[(r * P + p) * 4 +: 4]) * $signed(s1_x[p * 8 +: 8]));
        end

        // [M]: register products before the 4-level adder tree (REG_PROD=1)
        logic [P-1:0][PW-1:0] prod_t;
        logic [15:0]          m_scale;
        always_ff @(posedge clk) begin
            if (advance) begin
                prod_t  <= prod;
                m_scale <= s1_scale[r];
            end
        end

        // S2b-1: first half of balanced P-input adder tree (P -> P/4, max 2 CARRY8 levels)
        localparam int HALF_L = LOGP / 2;
        localparam int MID_N  = P >> HALF_L;
        logic signed [TW-1:0] t1_comb [MID_N];
        always_comb begin
            logic signed [TW-1:0] tmp [P];
            for (int p = 0; p < P; p++) tmp[p] = TW'($signed(prod_t[p]));
            for (int l = 0; l < HALF_L; l++)
                for (int i = 0; i < (P >> (l + 1)); i++)
                    tmp[i] = tmp[2 * i] + tmp[2 * i + 1];
            for (int i = 0; i < MID_N; i++) t1_comb[i] = tmp[i];
        end

        logic signed [TW-1:0] t1_q [MID_N];
        logic [15:0]          t_scale;
        always_ff @(posedge clk) begin
            if (advance) begin
                for (int i = 0; i < MID_N; i++) t1_q[i] <= t1_comb[i];
                t_scale <= m_scale;
            end
        end

        // S2b-2: second half of adder tree (MID_N -> 1, max 2 CARRY8 levels)
        logic signed [TW-1:0] tree_sum;
        always_comb begin
            logic signed [TW-1:0] tmp2 [MID_N];
            for (int i = 0; i < MID_N; i++) tmp2[i] = t1_q[i];
            for (int l = 0; l < (LOGP - HALF_L); l++)
                for (int i = 0; i < (MID_N >> (l + 1)); i++)
                    tmp2[i] = tmp2[2 * i] + tmp2[2 * i + 1];
            tree_sum = tmp2[0];
        end

        logic signed [TW-1:0] s2_sum;
        logic [15:0]          s2_scale;
        always_ff @(posedge clk) begin
            if (advance) begin
                s2_sum   <= tree_sum;
                s2_scale <= t_scale;
            end
        end

        // S3: group partial sum
        logic signed [SW-1:0] psum, psum_next, s3_gsum;
        logic [15:0]          s3_scale;
        assign psum_next = psum + SW'(s2_sum);
        always_ff @(posedge clk) begin
            if (rst || clear) begin
                psum <= '0;
            end else if (advance) begin
                s3_gsum  <= psum_next;
                s3_scale <= s2_scale;
                if (s2_valid) psum <= s2_glast ? '0 : psum_next;
            end
        end

        // S4: group scale multiply (1 DSP48E2 per row)
        logic signed [ACC_W-1:0] s4_scaled;
        always_ff @(posedge clk) begin
            if (advance) begin
                s4_scaled <= ACC_W'($signed(s3_gsum) * $signed({1'b0, s3_scale}));
            end
        end

        // S5: 48-bit row accumulator -> sign-extended 64-bit output lane
        logic signed [ACC_W-1:0] acc, acc_next;
        assign acc_next = acc + s4_scaled;
        always_ff @(posedge clk) begin
            if (rst || clear) begin
                acc       <= '0;
                y_rows[r] <= 64'd0;
            end else if (advance && s4_valid) begin
                if (s4_rlast) begin
                    y_rows[r] <= {{(64 - ACC_W){acc_next[ACC_W-1]}}, acc_next};
                    acc       <= '0;
                end else begin
                    acc <= acc_next;
                end
            end
        end
    end

    // Shared output valid + packed 512-bit result word
    always_ff @(posedge clk) begin
        if (rst || clear) begin
            y_valid <= 1'b0;
        end else if (advance) begin
            y_valid <= s4_valid && s4_rlast;
        end
    end

    for (genvar r = 0; r < R; r++) begin : g_pack_y
        assign y_data[64 * r +: 64] = y_rows[r];
    end
endmodule
