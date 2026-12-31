// Lab 21: Parameterized N-Lane Fixed-Point Vector Processing Unit (VPU) for the Mini-NPU.
//
// Operates directly on Lab 20's tile-major (d_tiles, T, N) URAM scratchpads:
//   - out_sram  : SRAM_DEPTH x (48*N) bits  (int48 MXU outputs OR sign-extended int16 Q7.8 vectors)
//   - act_sram  : SRAM_DEPTH x (8*N)  bits  (symmetric int8 [-127, 127] activations for MXU)
//   - gamma_sram: GAMMA_DEPTH x (16*N) bits (Q7.8 RMSNorm gamma or Q1.14 RoPE cos/sin pairs)
//   - tok_amax  : internal MAX_TOKENS x 16b dynamic per-token scale register file (zero host sync!)
//
// Six operations (cfg_op):
//   0 OP_DEQUANT_REQ : int48 -> Q7.8 (+ optional dynamic int8 requant, optional on-chip tok_amax)
//   1 OP_RMSNORM     : RMSNorm(x, gamma) -> Q7.8 (+ optional fused dynamic int8 requant)
//   2 OP_SWIGLU      : SiLU(gate) * up -> Q7.8 (+ optional fused dynamic int8 requant)
//   3 OP_ADD         : saturating Q7.8 residual add (+ optional fused dynamic int8 requant)
//   4 OP_ROPE        : pairwise Q1.14 rotary embedding (+ optional fused dynamic int8 requant)
//   5 OP_SOFTMAX     : scaled causal-masked row softmax -> uint16 exp + int8 P [0..127] in act_sram
//
// High-Fmax microarchitecture (>=300 MHz on UltraScale+):
//   - Fully pipelined DSP48E2 lanes (AREG/BREG + MREG + PREG, 48x16 split into two 24x16 DSPs)
//   - 2-stage coarse(byte)/fine(bit) rounding barrel shifters: ((v >>> (sh-1)) + 1) >>> 1
//   - 3-stage registered 4-way balanced reduction trees (amax, row_max, sum_sq, row_sum)
//
// External SRAM contract: synchronous 2-cycle read latency (RAM + OREG, matching Lab 20 URAM288).
// Bit-exact against labs/lab21_vpu/vpu_golden.py; Verilator -Wall clean; Yosys-compatible.
module vpu_core #(
    parameter int N           = 32,     // parallel vector lanes (matches MXU N: 4, 8, 16, 32, 64)
    parameter int SRAM_DEPTH  = 4096,   // out_sram / act_sram depth in N-element tile rows
    parameter int GAMMA_DEPTH = 512,    // gamma_sram depth in N-element rows
    parameter int MAX_TOKENS  = 256     // max batch/prefill tokens T for internal tok_amax_mem
) (
    input  logic                            clk,
    input  logic                            rst_n,

    // Command / descriptor interface (AXI-Lite in Lab 21; Sequencer in Lab 22)
    input  logic                            cmd_start,
    input  logic [2:0]                      cfg_op,
    input  logic [3:0]                      cfg_flags,    // [0]=do_req, [1]=use_tok_scale, [2]=causal, [3]=rope_per_tok
    input  logic [15:0]                     cfg_T,        // tokens T (1..MAX_TOKENS)
    input  logic [15:0]                     cfg_d_tiles,  // D / N tiles per token
    input  logic [$clog2(SRAM_DEPTH)-1:0]   cfg_in0_base,
    input  logic [$clog2(SRAM_DEPTH)-1:0]   cfg_in1_base,
    input  logic [$clog2(SRAM_DEPTH)-1:0]   cfg_dst_base,
    input  logic [$clog2(SRAM_DEPTH)-1:0]   cfg_act_base,
    input  logic [$clog2(GAMMA_DEPTH)-1:0]  cfg_gam_base,
    input  logic [15:0]                     cfg_mul_q,    // mul_q (DEQ/SM) or inv_d_q16 (RMS)
    input  logic [5:0]                      cfg_rshift,   // rshift (DEQ/SM)
    input  logic [15:0]                     cfg_aux,      // eps_q (RMS) or pos_offset (SM)
    output logic                            busy,
    output logic                            done,
    output logic [31:0]                     perf_cycles,

    // Shared out_sram interface (48*N bits, 2-cycle read latency)
    output logic [$clog2(SRAM_DEPTH)-1:0]   out_raddr,
    input  logic [48*N-1:0]                 out_rdata,
    output logic                            out_we,
    output logic [$clog2(SRAM_DEPTH)-1:0]   out_waddr,
    output logic [48*N-1:0]                 out_wdata,

    // Shared act_sram write interface (8*N bits)
    output logic                            act_we,
    output logic [$clog2(SRAM_DEPTH)-1:0]   act_waddr,
    output logic [8*N-1:0]                  act_wdata,

    // Parameter gamma_sram read interface (16*N bits, 2-cycle read latency)
    output logic [$clog2(GAMMA_DEPTH)-1:0]  gam_raddr,
    input  logic [16*N-1:0]                 gam_rdata,

    // Optional debug / host read & preload port for internal tok_amax_mem
    input  logic                            tok_amax_host_we,
    input  logic [$clog2(MAX_TOKENS)-1:0]   tok_amax_host_addr,
    input  logic [15:0]                     tok_amax_host_wdata,
    output logic [15:0]                     tok_amax_host_rdata
);
    localparam int SRAM_AW  = $clog2(SRAM_DEPTH);
    localparam int GAMMA_AW = $clog2(GAMMA_DEPTH);
    localparam int TOK_AW   = $clog2(MAX_TOKENS);

    // Balanced 4-way reduction tree widths (works for N = 4, 8, 16, 32, 64)
    localparam int N1 = (N  >= 4) ? (N  / 4) : 1; // 1(N=4), 2(8), 4(16), 8(32), 16(64)
    localparam int N2 = (N1 >= 4) ? (N1 / 4) : 1; // 1(N<=16), 2(32), 4(64)

    localparam logic [2:0] OP_DEQUANT_REQ = 3'd0;
    localparam logic [2:0] OP_RMSNORM     = 3'd1;
    localparam logic [2:0] OP_SWIGLU      = 3'd2;
    localparam logic [2:0] OP_ADD         = 3'd3;
    localparam logic [2:0] OP_ROPE        = 3'd4;
    localparam logic [2:0] OP_SOFTMAX     = 3'd5;

    // Pass modes executed by the shared streaming pipeline
    typedef enum logic [3:0] {
        PM_DEQUANT   = 4'd0,
        PM_RMS_SUMSQ = 4'd1,
        PM_RMS_APPLY = 4'd2,
        PM_SWIGLU    = 4'd3,
        PM_ADD       = 4'd4,
        PM_ROPE      = 4'd5,
        PM_SM_MAX    = 4'd6,
        PM_SM_EXP    = 4'd7,
        PM_REQUANT   = 4'd8
    } pass_mode_t;

    typedef enum logic [2:0] {
        S_IDLE       = 3'd0,
        S_TOK_INIT   = 3'd1,
        S_SCALAR_SET = 3'd2,
        S_STREAM     = 3'd3,
        S_DRAIN      = 3'd4,
        S_NEXT_PASS  = 3'd5,
        S_DONE       = 3'd6
    } fsm_t;

    fsm_t       state;
    pass_mode_t pmode;
    logic [1:0] pass_idx;

    // Latched command config
    logic [2:0]          op_q;
    logic [3:0]          flags_q;
    logic [15:0]         T_q, d_tiles_q;
    logic [SRAM_AW-1:0]  in0_base_q, in1_base_q, dst_base_q, act_base_q;
    logic [GAMMA_AW-1:0] gam_base_q;
    logic [15:0]         mul_q_r, aux_q;
    logic [5:0]          rshift_q;

    wire do_requant    = flags_q[0] || (op_q == OP_SOFTMAX);
    wire use_tok_scale = flags_q[1];
    wire causal_en     = flags_q[2];
    wire rope_per_tok  = flags_q[3];
    wire two_in_pass   = (pmode == PM_SWIGLU) || (pmode == PM_ADD);

    // Per-token dynamic scale register file (256 x 16b -> LUTRAM)
    logic [15:0] tok_amax_mem [MAX_TOKENS];
    logic        tok_amax_vpu_we;
    logic [15:0] tok_amax_vpu_wdata;
    logic [15:0] tok_idx;
    logic [15:0] tok_amax_cur;

    assign tok_amax_host_rdata = tok_amax_mem[tok_amax_host_addr];

    always_ff @(posedge clk) begin
        if (tok_amax_host_we) begin
            tok_amax_mem[tok_amax_host_addr] <= tok_amax_host_wdata;
        end else if (tok_amax_vpu_we) begin
            tok_amax_mem[tok_idx[TOK_AW-1:0]] <= tok_amax_vpu_wdata;
        end
        tok_amax_cur <= tok_amax_mem[tok_idx[TOK_AW-1:0]];
    end

    // Per-token scalar accumulators
    logic [15:0]        amax_t;
    logic signed [15:0] row_max_t;
    logic [47:0]        sum_sq_t;
    logic [29:0]        row_sum_t;

    // Scalar normalization units (shared across all 6 ops, 3-cycle pipelined)
    logic [15:0] dyn_eff_mul;
    logic [5:0]  dyn_eff_rsh;
    vpu_dyn_scale_unit u_dyn_scale (
        .clk           (clk),
        .use_tok_scale (use_tok_scale),
        .mul_q         (mul_q_r),
        .rshift_in     (rshift_q),
        .tok_amax      (tok_amax_cur),
        .eff_mul       (dyn_eff_mul),
        .eff_rshift    (dyn_eff_rsh)
    );

    // RMSNorm mean_sq = ((sum_sq_t * inv_d_q16) >> 16) + eps_q (split 48x16 into two 24x16 DSPs)
    logic [39:0] rms_lo_s1, rms_hi_s1;
    logic [63:0] rms_prod_s2;
    logic [31:0] mean_sq_s3;
    wire         _unused_rms_lo = &{1'b0, rms_prod_s2[15:0]};
    always_ff @(posedge clk) begin
        rms_lo_s1   <= sum_sq_t[23:0]  * mul_q_r;
        rms_hi_s1   <= sum_sq_t[47:24] * mul_q_r;
        rms_prod_s2 <= {rms_hi_s1, 24'd0} + {24'd0, rms_lo_s1};
        if (|rms_prod_s2[63:48]) begin
            mean_sq_s3 <= 32'hFFFF_FFFF;
        end else begin
            logic [32:0] sum33;
            sum33 = {1'b0, rms_prod_s2[47:16]} + {17'd0, aux_q};
            mean_sq_s3 <= sum33[32] ? 32'hFFFF_FFFF : sum33[31:0];
        end
    end

    logic [15:0] rsqrt_mant;
    logic [5:0]  rsqrt_rsh;
    vpu_rsqrt_unit u_rsqrt (
        .clk        (clk),
        .v_in       (mean_sq_s3),
        .mant_u16   (rsqrt_mant),
        .rshift_out (rsqrt_rsh)
    );

    wire [29:0]  rcp_u_in = (op_q == OP_SOFTMAX) ? row_sum_t : {14'd0, amax_t};
    logic [15:0] rcp_mant;
    logic [5:0]  rcp_rsh;
    vpu_rcp_unit u_rcp (
        .clk        (clk),
        .u_in       (rcp_u_in),
        .mant_u16   (rcp_mant),
        .rshift_out (rcp_rsh)
    );

    // Latched scalar parameters for the active pass
    logic [15:0] p_mul_q;
    logic        p_rsh_zero_q;
    logic [2:0]  p_rsh_c_q;      // coarse byte shift: (rsh - 1) >> 3  (0..7 => 0..56 bits)
    logic [2:0]  p_rsh_f_q;      // fine bit shift:    (rsh - 1) & 7   (0..7 bits)
    logic [16:0] sm_max_j_q;     // tok_idx + aux_q (precomputed for causal mask)
    logic [2:0]  sc_wait_cnt;

    // -------------------------------------------------------------------------
    // Helper functions (bit-exact with vpu_golden.py)
    // -------------------------------------------------------------------------
    function automatic logic signed [15:0] clip_i16_65(input logic signed [64:0] v);
        if (v > 65'sd32767)       clip_i16_65 = 16'sd32767;
        else if (v < -65'sd32768) clip_i16_65 = -16'sd32768;
        else                      clip_i16_65 = v[15:0];
    endfunction

    function automatic logic signed [15:0] clip_i16_34(input logic signed [33:0] v);
        if (v > 34'sd32767)       clip_i16_34 = 16'sd32767;
        else if (v < -34'sd32768) clip_i16_34 = -16'sd32768;
        else                      clip_i16_34 = v[15:0];
    endfunction

    function automatic logic signed [7:0] clip_i8_34(input logic signed [33:0] v);
        if (v > 34'sd127)       clip_i8_34 = 8'sd127;
        else if (v < -34'sd127) clip_i8_34 = -8'sd127;
        else                    clip_i8_34 = v[7:0];
    endfunction

    // 2-stage coarse(byte) + fine(bit) rounding arithmetic right shift:
    // Bit-exact identity for sh >= 1: ((v >>> (sh - 1)) + 1) >>> 1 == (v + (1 << (sh - 1))) >>> sh
    function automatic logic signed [64:0] coarse_rsh_65(input logic signed [64:0] v, input logic [2:0] c);
        case (c)
            3'd0: coarse_rsh_65 = v;
            3'd1: coarse_rsh_65 = v >>> 8;
            3'd2: coarse_rsh_65 = v >>> 16;
            3'd3: coarse_rsh_65 = v >>> 24;
            3'd4: coarse_rsh_65 = v >>> 32;
            3'd5: coarse_rsh_65 = v >>> 40;
            3'd6: coarse_rsh_65 = v >>> 48;
            3'd7: coarse_rsh_65 = v >>> 56;
        endcase
    endfunction

    function automatic logic signed [64:0] fine_rnd_65(
        input logic signed [64:0] v,
        input logic [2:0]         f,
        input logic               is_zero
    );
        logic signed [64:0] vf;
        case (f)
            3'd0: vf = v;
            3'd1: vf = v >>> 1;
            3'd2: vf = v >>> 2;
            3'd3: vf = v >>> 3;
            3'd4: vf = v >>> 4;
            3'd5: vf = v >>> 5;
            3'd6: vf = v >>> 6;
            3'd7: vf = v >>> 7;
        endcase
        fine_rnd_65 = is_zero ? v : ((vf + 65'sd1) >>> 1);
    endfunction

    function automatic logic signed [33:0] coarse_rsh_34(input logic signed [33:0] v, input logic [2:0] c);
        case (c)
            3'd0:    coarse_rsh_34 = v;
            3'd1:    coarse_rsh_34 = v >>> 8;
            3'd2:    coarse_rsh_34 = v >>> 16;
            3'd3:    coarse_rsh_34 = v >>> 24;
            3'd4:    coarse_rsh_34 = v >>> 32;
            default: coarse_rsh_34 = {34{v[33]}};
        endcase
    endfunction

    function automatic logic signed [33:0] fine_rnd_34(
        input logic signed [33:0] v,
        input logic [2:0]         f,
        input logic               is_zero
    );
        logic signed [33:0] vf;
        case (f)
            3'd0: vf = v;
            3'd1: vf = v >>> 1;
            3'd2: vf = v >>> 2;
            3'd3: vf = v >>> 3;
            3'd4: vf = v >>> 4;
            3'd5: vf = v >>> 5;
            3'd6: vf = v >>> 6;
            3'd7: vf = v >>> 7;
        endcase
        fine_rnd_34 = is_zero ? v : ((vf + 34'sd1) >>> 1);
    endfunction

    function automatic logic [15:0] abs_i16(input logic signed [15:0] v);
        if (v == -16'sd32768) abs_i16 = 16'd32768;
        else if (v < 16'sd0)  abs_i16 = 16'(-v);
        else                  abs_i16 = 16'(v);
    endfunction

    // Balanced 4-way tree primitives (2 logic levels max)
    function automatic logic [15:0] max4_u16(input logic [15:0] a, b, c, d);
        logic [15:0] m01, m23;
        m01 = (a > b) ? a : b;
        m23 = (c > d) ? c : d;
        max4_u16 = (m01 > m23) ? m01 : m23;
    endfunction

    function automatic logic signed [15:0] max4_s16(input logic signed [15:0] a, b, c, d);
        logic signed [15:0] m01, m23;
        m01 = (a > b) ? a : b;
        m23 = (c > d) ? c : d;
        max4_s16 = (m01 > m23) ? m01 : m23;
    endfunction

    function automatic logic [37:0] sum4_u38(input logic [37:0] a, b, c, d);
        sum4_u38 = (a + b) + (c + d);
    endfunction

    function automatic logic [21:0] sum4_u22(input logic [21:0] a, b, c, d);
        sum4_u22 = (a + b) + (c + d);
    endfunction

    // -------------------------------------------------------------------------
    // Stream address generator (R0 -> R1 -> R2 aligned with 2-cycle SRAM OREG)
    // -------------------------------------------------------------------------
    logic [15:0]         d_cnt;
    logic                ph_cnt;         // 0=in0, 1=in1 for 2-input ops
    logic [SRAM_AW-1:0]  in0_addr_cur, in1_addr_cur, dst_addr_cur, act_addr_cur;
    logic [GAMMA_AW-1:0] gam_addr_cur;
    logic [GAMMA_AW-1:0] rope_tok_gam_base;

    logic                rd_v0, rd_v1, rd_v2;
    logic                rd_ph0, rd_ph1, rd_ph2;
    logic [15:0]         rd_d0, rd_d1, rd_d2;
    logic [SRAM_AW-1:0]  rd_dst0, rd_dst1, rd_dst2;
    logic [SRAM_AW-1:0]  rd_act0, rd_act1, rd_act2;
    logic [SRAM_AW-1:0]  out_raddr_q;
    logic [GAMMA_AW-1:0] gam_raddr_q;

    assign out_raddr = out_raddr_q;
    assign gam_raddr = gam_raddr_q;

    // -------------------------------------------------------------------------
    // Per-lane LUTs (SiLU & Exp) driven directly from arriving out_rdata (R2)
    // -------------------------------------------------------------------------
    logic signed [15:0] in0_hold_q [N];
    logic signed [15:0] silu_y_q   [N];
    logic [15:0]        exp_y_q    [N];

    for (genvar i = 0; i < N; i++) begin : g_luts
        wire signed [15:0] lane_q78 = $signed(out_rdata[48*i +: 16]);
        wire signed [17:0] sm_neg_d = {{2{row_max_t[15]}}, row_max_t} - {{2{lane_q78[15]}}, lane_q78};

        vpu_silu_lane u_silu (
            .clk   (clk),
            .x_q78 (lane_q78),
            .y_q78 (silu_y_q[i])
        );
        vpu_exp_lane u_exp (
            .clk          (clk),
            .neg_diff_q78 (sm_neg_d),
            .exp_u16      (exp_y_q[i])
        );
    end

    // Latch in0 on phase 0 of 2-input ops (SWIGLU/ADD)
    always_ff @(posedge clk) begin
        if (rd_v2 && two_in_pass && !rd_ph2) begin
            for (int i = 0; i < N; i++) begin
                in0_hold_q[i] <= $signed(out_rdata[48*i +: 16]);
            end
        end
    end

    // -------------------------------------------------------------------------
    // Shared high-Fmax lane compute pipeline:
    //   E0 (input reg) -> E1m (DSP MREG) -> E1p (DSP PREG)
    //   -> E1b (combine prod65, coarse rsh34, RoPE add/sub)
    //   -> E1c (coarse rsh65, fine rsh34/clip, SWIGLU/ADD/ROPE)
    //   -> E2  (fine rsh65/clip + causal mask -> Q7.8 / int8)
    //   -> E3m -> E3p -> E4 (PM_RMS_APPLY second multiply * gamma)
    // -------------------------------------------------------------------------
    wire fire_e0 = rd_v2 && (!two_in_pass || rd_ph2);

    logic                e0_v, e1m_v, e1p_v, e1b_v, e1c_v, e2_v, e3m_v, e3p_v, e4_v;
    logic [15:0]         e0_d, e1m_d, e1p_d, e1b_d, e1c_d;
    logic [SRAM_AW-1:0]  e0_dst, e1m_dst, e1p_dst, e1b_dst, e1c_dst, e2_dst, e3m_dst, e3p_dst, e4_dst;
    logic [SRAM_AW-1:0]  e0_act, e1m_act, e1p_act, e1b_act, e1c_act, e2_act;

    // E0: registered DSP inputs (absorbs URAM routing + pmode operand muxes)
    logic [23:0]        e0_d48_lo  [N];
    logic signed [23:0] e0_d48_hi  [N];
    logic signed [15:0] e0_d16     [N];
    logic signed [16:0] e0_sum17   [N];
    logic signed [15:0] e0_gam16   [N];
    logic signed [16:0] e0_p34_a   [N];
    logic signed [16:0] e0_p34_b   [N];

    // E1m / E1p: 2-stage DSP48E2 registers (MREG -> PREG)
    logic [39:0]        e1m_deq_lo [N], e1p_deq_lo [N];
    logic signed [40:0] e1m_deq_hi [N], e1p_deq_hi [N];
    logic signed [33:0] e1m_prod34 [N], e1p_prod34 [N];
    logic [31:0]        e1m_sq32   [N], e1p_sq32   [N];
    logic signed [16:0] e1m_sum17  [N], e1p_sum17  [N];
    logic signed [15:0] e1m_gam16  [N], e1p_gam16  [N];
    logic signed [31:0] e1m_re_ac  [N/2], e1p_re_ac [N/2];
    logic signed [31:0] e1m_re_bs  [N/2], e1p_re_bs [N/2];
    logic signed [31:0] e1m_ro_as  [N/2], e1p_ro_as [N/2];
    logic signed [31:0] e1m_ro_bc  [N/2], e1p_ro_bc [N/2];

    // E1b: combine prod65, coarse shift prod34, RoPE add/sub, fixed-shift SWIGLU & ADD
    logic signed [64:0] e1b_prod65   [N];
    logic signed [33:0] e1b_prod34_c [N];
    logic signed [15:0] e1b_swiglu16 [N];
    logic signed [15:0] e1b_add16    [N];
    logic signed [15:0] e1b_gam16    [N];
    logic signed [33:0] e1b_rope_re  [N/2];
    logic signed [33:0] e1b_rope_ro  [N/2];

    // E1c: coarse shift prod65, fine shift + clip prod34/RoPE
    logic signed [64:0] e1c_prod65_c [N];
    logic signed [15:0] e1c_other16  [N];
    logic signed [7:0]  e1c_q8       [N];
    logic signed [15:0] e1c_gam16    [N];

    // E2: fine shift + clip prod65 + causal mask
    logic signed [15:0] e2_res16 [N];
    logic signed [15:0] e2_gam16 [N];
    logic signed [7:0]  e2_q8    [N];

    // E3m -> E3p -> E4 (PM_RMS_APPLY: normed * gamma -> Q7.8)
    logic signed [31:0] e3m_rms_prod [N], e3p_rms_prod [N];
    logic signed [15:0] e4_res16     [N];

    // E0 stage
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            e0_v   <= 1'b0;
            e0_d   <= 16'd0;
            e0_dst <= '0;
            e0_act <= '0;
        end else begin
            e0_v   <= fire_e0;
            e0_d   <= rd_d2;
            e0_dst <= rd_dst2;
            e0_act <= rd_act2;
        end
        if (fire_e0) begin
            for (int i = 0; i < N; i++) begin
                logic signed [15:0] d16;
                logic signed [16:0] d17;
                d16 = $signed(out_rdata[48*i +: 16]);
                d17 = $signed(out_rdata[48*i +: 17]);

                e0_d48_lo[i] <= out_rdata[48*i +: 24];
                e0_d48_hi[i] <= $signed(out_rdata[48*i + 24 +: 24]);
                e0_d16[i]    <= d16;
                e0_sum17[i]  <= {in0_hold_q[i][15], in0_hold_q[i]} + {d16[15], d16};
                e0_gam16[i]  <= $signed(gam_rdata[16*i +: 16]);

                case (pmode)
                    PM_RMS_APPLY: begin
                        e0_p34_a[i] <= {d16[15], d16};
                        e0_p34_b[i] <= $signed({1'b0, p_mul_q});
                    end
                    PM_SWIGLU: begin
                        e0_p34_a[i] <= {silu_y_q[i][15], silu_y_q[i]};
                        e0_p34_b[i] <= {d16[15], d16};
                    end
                    default: begin // PM_REQUANT
                        e0_p34_a[i] <= d17;
                        e0_p34_b[i] <= $signed({1'b0, p_mul_q});
                    end
                endcase
            end
        end
    end

    // E1m & E1p stages (DSP48E2 MREG + PREG)
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            e1m_v   <= 1'b0; e1p_v   <= 1'b0;
            e1m_d   <= 16'd0; e1p_d  <= 16'd0;
            e1m_dst <= '0;   e1p_dst <= '0;
            e1m_act <= '0;   e1p_act <= '0;
        end else begin
            e1m_v   <= e0_v;   e1p_v   <= e1m_v;
            e1m_d   <= e0_d;   e1p_d   <= e1m_d;
            e1m_dst <= e0_dst; e1p_dst <= e1m_dst;
            e1m_act <= e0_act; e1p_act <= e1m_act;
        end
        if (e0_v) begin
            for (int i = 0; i < N; i++) begin
                logic signed [31:0] sq_s;
                sq_s = e0_d16[i] * e0_d16[i];
                e1m_deq_lo[i] <= e0_d48_lo[i] * p_mul_q;
                e1m_deq_hi[i] <= e0_d48_hi[i] * $signed({1'b0, p_mul_q});
                e1m_prod34[i] <= e0_p34_a[i] * e0_p34_b[i];
                e1m_sq32[i]   <= 32'(sq_s);
                e1m_sum17[i]  <= e0_sum17[i];
                e1m_gam16[i]  <= e0_gam16[i];
            end
            for (int p = 0; p < N/2; p++) begin
                e1m_re_ac[p] <= e0_d16[2*p]     * e0_gam16[2*p];
                e1m_re_bs[p] <= e0_d16[2*p + 1] * e0_gam16[2*p + 1];
                e1m_ro_as[p] <= e0_d16[2*p]     * e0_gam16[2*p + 1];
                e1m_ro_bc[p] <= e0_d16[2*p + 1] * e0_gam16[2*p];
            end
        end
        if (e1m_v) begin
            for (int i = 0; i < N; i++) begin
                e1p_deq_lo[i] <= e1m_deq_lo[i];
                e1p_deq_hi[i] <= e1m_deq_hi[i];
                e1p_prod34[i] <= e1m_prod34[i];
                e1p_sq32[i]   <= e1m_sq32[i];
                e1p_sum17[i]  <= e1m_sum17[i];
                e1p_gam16[i]  <= e1m_gam16[i];
            end
            for (int p = 0; p < N/2; p++) begin
                e1p_re_ac[p] <= e1m_re_ac[p];
                e1p_re_bs[p] <= e1m_re_bs[p];
                e1p_ro_as[p] <= e1m_ro_as[p];
                e1p_ro_bc[p] <= e1m_ro_bc[p];
            end
        end
    end

    // E1b stage: combine 48x16 partial products + coarse shift prod34 + RoPE add/sub
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            e1b_v   <= 1'b0;
            e1b_d   <= 16'd0;
            e1b_dst <= '0;
            e1b_act <= '0;
        end else begin
            e1b_v   <= e1p_v;
            e1b_d   <= e1p_d;
            e1b_dst <= e1p_dst;
            e1b_act <= e1p_act;
        end
        if (e1p_v) begin
            for (int i = 0; i < N; i++) begin
                logic signed [40:0] hi_sum;
                hi_sum = e1p_deq_hi[i] + $signed({25'd0, e1p_deq_lo[i][39:24]});
                e1b_prod65[i]   <= {hi_sum, e1p_deq_lo[i][23:0]};
                e1b_prod34_c[i] <= coarse_rsh_34(e1p_prod34[i], p_rsh_c_q);
                e1b_swiglu16[i] <= clip_i16_34((e1p_prod34[i] + 34'sd128) >>> 8);
                e1b_add16[i]    <= clip_i16_34({{17{e1p_sum17[i][16]}}, e1p_sum17[i]});
                e1b_gam16[i]    <= e1p_gam16[i];
            end
            for (int p = 0; p < N/2; p++) begin
                e1b_rope_re[p] <= {{2{e1p_re_ac[p][31]}}, e1p_re_ac[p]} - {{2{e1p_re_bs[p][31]}}, e1p_re_bs[p]};
                e1b_rope_ro[p] <= {{2{e1p_ro_as[p][31]}}, e1p_ro_as[p]} + {{2{e1p_ro_bc[p][31]}}, e1p_ro_bc[p]};
            end
        end
    end

    // E1c stage: coarse shift prod65 + fine shift/clip prod34 & RoPE
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            e1c_v   <= 1'b0;
            e1c_d   <= 16'd0;
            e1c_dst <= '0;
            e1c_act <= '0;
        end else begin
            e1c_v   <= e1b_v;
            e1c_d   <= e1b_d;
            e1c_dst <= e1b_dst;
            e1c_act <= e1b_act;
        end
        if (e1b_v) begin
            for (int i = 0; i < N; i++) begin
                logic signed [33:0] p34_rnd;
                p34_rnd = fine_rnd_34(e1b_prod34_c[i], p_rsh_f_q, p_rsh_zero_q);

                e1c_prod65_c[i] <= coarse_rsh_65(e1b_prod65[i], p_rsh_c_q);
                e1c_q8[i]       <= clip_i8_34(p34_rnd);
                e1c_gam16[i]    <= e1b_gam16[i];

                if (pmode != PM_ROPE) begin
                    case (pmode)
                        PM_RMS_APPLY: e1c_other16[i] <= clip_i16_34(p34_rnd);
                        PM_SWIGLU:    e1c_other16[i] <= e1b_swiglu16[i];
                        PM_ADD:       e1c_other16[i] <= e1b_add16[i];
                        default:      e1c_other16[i] <= 16'sd0;
                    endcase
                end
            end
            if (pmode == PM_ROPE) begin
                for (int p = 0; p < N/2; p++) begin
                    e1c_other16[2*p]     <= clip_i16_34((e1b_rope_re[p] + 34'sd8192) >>> 14);
                    e1c_other16[2*p + 1] <= clip_i16_34((e1b_rope_ro[p] + 34'sd8192) >>> 14);
                end
            end
        end
    end

    // E2 stage: fine shift + round + clip prod65 + causal mask
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            e2_v   <= 1'b0;
            e2_dst <= '0;
            e2_act <= '0;
        end else begin
            e2_v   <= e1c_v;
            e2_dst <= e1c_dst;
            e2_act <= e1c_act;
        end
        if (e1c_v) begin
            for (int i = 0; i < N; i++) begin
                logic signed [15:0] deq16;
                logic [16:0]        j_idx;
                deq16 = clip_i16_65(fine_rnd_65(e1c_prod65_c[i], p_rsh_f_q, p_rsh_zero_q));
                j_idx = {1'b0, (e1c_d * 16'(N)) + 16'(i)};

                if ((pmode == PM_DEQUANT) || (pmode == PM_SM_MAX)) begin
                    if ((pmode == PM_SM_MAX) && causal_en && (j_idx > sm_max_j_q))
                        e2_res16[i] <= -16'sd32768;
                    else
                        e2_res16[i] <= deq16;
                end else begin
                    e2_res16[i] <= e1c_other16[i];
                end
                e2_gam16[i] <= e1c_gam16[i];
                e2_q8[i]    <= e1c_q8[i];
            end
        end
    end

    // E3m -> E3p -> E4 stages (PM_RMS_APPLY: normed * gamma with DSP MREG+PREG)
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            e3m_v   <= 1'b0; e3p_v   <= 1'b0; e4_v   <= 1'b0;
            e3m_dst <= '0;   e3p_dst <= '0;   e4_dst <= '0;
        end else begin
            e3m_v   <= e2_v && (pmode == PM_RMS_APPLY);
            e3m_dst <= e2_dst;
            e3p_v   <= e3m_v;
            e3p_dst <= e3m_dst;
            e4_v    <= e3p_v;
            e4_dst  <= e3p_dst;
        end
        if (e2_v && (pmode == PM_RMS_APPLY)) begin
            for (int i = 0; i < N; i++)
                e3m_rms_prod[i] <= e2_res16[i] * e2_gam16[i];
        end
        if (e3m_v) begin
            for (int i = 0; i < N; i++)
                e3p_rms_prod[i] <= e3m_rms_prod[i];
        end
        if (e3p_v) begin
            for (int i = 0; i < N; i++) begin
                logic signed [33:0] p34;
                p34 = {{2{e3p_rms_prod[i][31]}}, e3p_rms_prod[i]};
                e4_res16[i] <= clip_i16_34((p34 + 34'sd128) >>> 8);
            end
        end
    end

    // -------------------------------------------------------------------------
    // 3-Stage Registered 4-Way Balanced Reduction Trees (<= 2 logic levels/stage)
    //   - amax    : R0(abs) -> R1(N->N1) -> R2(N1->N2) -> amax_t
    //   - row_max : R1(N->N1) -> R2(N1->N2) -> row_max_t
    //   - sum_sq  : R1(N->N1) -> R2(N1->N2) -> sum_sq_t
    //   - row_sum : R1(N->N1) -> R2(N1->N2) -> row_sum_t
    // -------------------------------------------------------------------------
    logic               ra0_v, ra1_v, ra2_v;
    logic [15:0]        ra0_abs [N];
    logic [15:0]        ra1_max [N1];
    logic [15:0]        ra2_max [N2];

    logic               rm1_v, rm2_v;
    logic signed [15:0] rm1_max [N1];
    logic signed [15:0] rm2_max [N2];

    logic               rs1_v, rs2_v;
    logic [37:0]        rs1_sum [N1];
    logic [37:0]        rs2_sum [N2];

    logic               re1_v, re2_v;
    logic [21:0]        re1_sum [N1];
    logic [21:0]        re2_sum [N2];

    wire amax_fire_e2 = e2_v && ((pmode == PM_DEQUANT) || (pmode == PM_SWIGLU) ||
                                 (pmode == PM_ADD)     || (pmode == PM_ROPE));
    wire amax_fire_e4 = e4_v && (pmode == PM_RMS_APPLY);

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            ra0_v <= 1'b0; ra1_v <= 1'b0; ra2_v <= 1'b0;
            rm1_v <= 1'b0; rm2_v <= 1'b0;
            rs1_v <= 1'b0; rs2_v <= 1'b0;
            re1_v <= 1'b0; re2_v <= 1'b0;
        end else begin
            ra0_v <= amax_fire_e2 || amax_fire_e4;
            ra1_v <= ra0_v;
            ra2_v <= ra1_v;

            rm1_v <= e2_v && (pmode == PM_SM_MAX);
            rm2_v <= rm1_v;

            rs1_v <= e1p_v && (pmode == PM_RMS_SUMSQ);
            rs2_v <= rs1_v;

            re1_v <= e1m_v && (pmode == PM_SM_EXP);
            re2_v <= re1_v;
        end

        // R0: abs16 for amax (shared by E2 and E4)
        if (amax_fire_e2 || amax_fire_e4) begin
            for (int i = 0; i < N; i++)
                ra0_abs[i] <= abs_i16(amax_fire_e4 ? e4_res16[i] : e2_res16[i]);
        end

        // R1: N -> N1 (4-way balanced combine)
        if (ra0_v) begin
            for (int g = 0; g < N1; g++)
                ra1_max[g] <= max4_u16(ra0_abs[4*g], ra0_abs[4*g+1], ra0_abs[4*g+2], ra0_abs[4*g+3]);
        end
        if (e2_v && (pmode == PM_SM_MAX)) begin
            for (int g = 0; g < N1; g++)
                rm1_max[g] <= max4_s16(e2_res16[4*g], e2_res16[4*g+1], e2_res16[4*g+2], e2_res16[4*g+3]);
        end
        if (e1p_v && (pmode == PM_RMS_SUMSQ)) begin
            for (int g = 0; g < N1; g++)
                rs1_sum[g] <= sum4_u38({6'd0, e1p_sq32[4*g]},   {6'd0, e1p_sq32[4*g+1]},
                                       {6'd0, e1p_sq32[4*g+2]}, {6'd0, e1p_sq32[4*g+3]});
        end
        if (e1m_v && (pmode == PM_SM_EXP)) begin
            for (int g = 0; g < N1; g++)
                re1_sum[g] <= sum4_u22({6'd0, exp_y_q[4*g]},   {6'd0, exp_y_q[4*g+1]},
                                       {6'd0, exp_y_q[4*g+2]}, {6'd0, exp_y_q[4*g+3]});
        end

        // R2: N1 -> N2 (up to 4-way balanced combine)
        // Driven via generate below for static-bounds-clean synthesis across N = 4..64
    end

    if (N1 == 1) begin : g_r2_n1
        always_ff @(posedge clk) begin
            if (ra1_v) ra2_max[0] <= ra1_max[0];
            if (rm1_v) rm2_max[0] <= rm1_max[0];
            if (rs1_v) rs2_sum[0] <= rs1_sum[0];
            if (re1_v) re2_sum[0] <= re1_sum[0];
        end
    end else if (N1 == 2) begin : g_r2_n2
        always_ff @(posedge clk) begin
            if (ra1_v) ra2_max[0] <= max4_u16(ra1_max[0], ra1_max[1], 16'd0, 16'd0);
            if (rm1_v) rm2_max[0] <= max4_s16(rm1_max[0], rm1_max[1], -16'sd32768, -16'sd32768);
            if (rs1_v) rs2_sum[0] <= sum4_u38(rs1_sum[0], rs1_sum[1], 38'd0, 38'd0);
            if (re1_v) re2_sum[0] <= sum4_u22(re1_sum[0], re1_sum[1], 22'd0, 22'd0);
        end
    end else begin : g_r2_n4p
        always_ff @(posedge clk) begin
            if (ra1_v) begin
                for (int g = 0; g < N2; g++)
                    ra2_max[g] <= max4_u16(ra1_max[4*g], ra1_max[4*g+1], ra1_max[4*g+2], ra1_max[4*g+3]);
            end
            if (rm1_v) begin
                for (int g = 0; g < N2; g++)
                    rm2_max[g] <= max4_s16(rm1_max[4*g], rm1_max[4*g+1], rm1_max[4*g+2], rm1_max[4*g+3]);
            end
            if (rs1_v) begin
                for (int g = 0; g < N2; g++)
                    rs2_sum[g] <= sum4_u38(rs1_sum[4*g], rs1_sum[4*g+1], rs1_sum[4*g+2], rs1_sum[4*g+3]);
            end
            if (re1_v) begin
                for (int g = 0; g < N2; g++)
                    re2_sum[g] <= sum4_u22(re1_sum[4*g], re1_sum[4*g+1], re1_sum[4*g+2], re1_sum[4*g+3]);
            end
        end
    end

    // Final R2 -> 1 scalar combinational combine (N2 <= 4 => max 2 logic levels)
    logic [15:0]        r2_amax_tile;
    logic signed [15:0] r2_rmax_tile;
    logic [37:0]        r2_sumsq_tile;
    logic [21:0]        r2_sumexp_tile;

    if (N2 == 1) begin : g_r3_n1
        assign r2_amax_tile   = ra2_max[0];
        assign r2_rmax_tile   = rm2_max[0];
        assign r2_sumsq_tile  = rs2_sum[0];
        assign r2_sumexp_tile = re2_sum[0];
    end else if (N2 == 2) begin : g_r3_n2
        assign r2_amax_tile   = (ra2_max[0] > ra2_max[1]) ? ra2_max[0] : ra2_max[1];
        assign r2_rmax_tile   = (rm2_max[0] > rm2_max[1]) ? rm2_max[0] : rm2_max[1];
        assign r2_sumsq_tile  = rs2_sum[0] + rs2_sum[1];
        assign r2_sumexp_tile = re2_sum[0] + re2_sum[1];
    end else begin : g_r3_n4
        assign r2_amax_tile   = max4_u16(ra2_max[0], ra2_max[1], ra2_max[2], ra2_max[3]);
        assign r2_rmax_tile   = max4_s16(rm2_max[0], rm2_max[1], rm2_max[2], rm2_max[3]);
        assign r2_sumsq_tile  = sum4_u38(rs2_sum[0], rs2_sum[1], rs2_sum[2], rs2_sum[3]);
        assign r2_sumexp_tile = sum4_u22(re2_sum[0], re2_sum[1], re2_sum[2], re2_sum[3]);
    end

    // -------------------------------------------------------------------------
    // SRAM writeback muxes (registered outputs cleanly aligned to E0/E2/E4)
    // -------------------------------------------------------------------------
    logic               out_we_q, act_we_q;
    logic [SRAM_AW-1:0] out_waddr_q, act_waddr_q;
    logic [48*N-1:0]    out_wdata_q;
    logic [8*N-1:0]     act_wdata_q;

    assign out_we    = out_we_q;
    assign out_waddr = out_waddr_q;
    assign out_wdata = out_wdata_q;
    assign act_we    = act_we_q;
    assign act_waddr = act_waddr_q;
    assign act_wdata = act_wdata_q;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            out_we_q    <= 1'b0;
            out_waddr_q <= '0;
            out_wdata_q <= '0;
            act_we_q    <= 1'b0;
            act_waddr_q <= '0;
            act_wdata_q <= '0;
        end else begin
            out_we_q <= 1'b0;
            act_we_q <= 1'b0;

            if (e1m_v && (pmode == PM_SM_EXP)) begin
                out_we_q    <= 1'b1;
                out_waddr_q <= e1m_dst;
                for (int i = 0; i < N; i++)
                    out_wdata_q[48*i +: 48] <= {32'd0, exp_y_q[i]};
            end else if (e2_v && ((pmode == PM_DEQUANT) || (pmode == PM_SWIGLU) ||
                                  (pmode == PM_ADD) || (pmode == PM_ROPE) || (pmode == PM_SM_MAX))) begin
                out_we_q    <= 1'b1;
                out_waddr_q <= e2_dst;
                for (int i = 0; i < N; i++)
                    out_wdata_q[48*i +: 48] <= {{32{e2_res16[i][15]}}, e2_res16[i]};
            end else if (e4_v && (pmode == PM_RMS_APPLY)) begin
                out_we_q    <= 1'b1;
                out_waddr_q <= e4_dst;
                for (int i = 0; i < N; i++)
                    out_wdata_q[48*i +: 48] <= {{32{e4_res16[i][15]}}, e4_res16[i]};
            end

            if (e2_v && (pmode == PM_REQUANT)) begin
                act_we_q    <= 1'b1;
                act_waddr_q <= e2_act;
                for (int i = 0; i < N; i++)
                    act_wdata_q[8*i +: 8] <= e2_q8[i];
            end
        end
    end

    // Pipeline empty check (includes compute pipeline, reduction trees, and registered writeback)
    wire pipe_busy = rd_v0 || rd_v1 || rd_v2 ||
                     e0_v  || e1m_v || e1p_v || e1b_v || e1c_v || e2_v || e3m_v || e3p_v || e4_v ||
                     ra0_v || ra1_v || ra2_v ||
                     rm1_v || rm2_v ||
                     rs1_v || rs2_v ||
                     re1_v || re2_v ||
                     out_we_q || act_we_q;

    // -------------------------------------------------------------------------
    // Main Token / Pass Control FSM
    // -------------------------------------------------------------------------
    assign busy = (state != S_IDLE);
    assign done = (state == S_DONE);

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            state             <= S_IDLE;
            pmode             <= PM_DEQUANT;
            pass_idx          <= 2'd0;
            op_q              <= 3'd0;
            flags_q           <= 4'd0;
            T_q               <= 16'd0;
            d_tiles_q         <= 16'd0;
            in0_base_q        <= '0;
            in1_base_q        <= '0;
            dst_base_q        <= '0;
            act_base_q        <= '0;
            gam_base_q        <= '0;
            mul_q_r           <= 16'd0;
            rshift_q          <= 6'd0;
            aux_q             <= 16'd0;
            tok_idx           <= 16'd0;
            d_cnt             <= 16'd0;
            ph_cnt            <= 1'b0;
            in0_addr_cur      <= '0;
            in1_addr_cur      <= '0;
            dst_addr_cur      <= '0;
            act_addr_cur      <= '0;
            gam_addr_cur      <= '0;
            rope_tok_gam_base <= '0;
            out_raddr_q       <= '0;
            gam_raddr_q       <= '0;
            rd_v0             <= 1'b0;
            rd_v1             <= 1'b0;
            rd_v2             <= 1'b0;
            rd_ph0            <= 1'b0;
            rd_ph1            <= 1'b0;
            rd_ph2            <= 1'b0;
            rd_d0             <= 16'd0;
            rd_d1             <= 16'd0;
            rd_d2             <= 16'd0;
            rd_dst0           <= '0;
            rd_dst1           <= '0;
            rd_dst2           <= '0;
            rd_act0           <= '0;
            rd_act1           <= '0;
            rd_act2           <= '0;
            amax_t            <= 16'd0;
            row_max_t         <= -16'sd32768;
            sum_sq_t          <= 48'd0;
            row_sum_t         <= 30'd0;
            p_mul_q           <= 16'd0;
            p_rsh_zero_q      <= 1'b1;
            p_rsh_c_q         <= 3'd0;
            p_rsh_f_q         <= 3'd0;
            sm_max_j_q        <= 17'd0;
            sc_wait_cnt       <= 3'd0;
            tok_amax_vpu_we   <= 1'b0;
            tok_amax_vpu_wdata<= 16'd0;
            perf_cycles       <= 32'd0;
        end else begin
            // Default pipeline advance
            rd_v0   <= 1'b0;
            rd_v1   <= rd_v0;
            rd_v2   <= rd_v1;
            rd_ph1  <= rd_ph0;
            rd_ph2  <= rd_ph1;
            rd_d1   <= rd_d0;
            rd_d2   <= rd_d1;
            rd_dst1 <= rd_dst0;
            rd_dst2 <= rd_dst1;
            rd_act1 <= rd_act0;
            rd_act2 <= rd_act1;
            tok_amax_vpu_we <= 1'b0;

            if (state != S_IDLE && state != S_DONE) begin
                perf_cycles <= perf_cycles + 32'd1;
            end

            // Update per-token reductions from balanced R2 outputs
            if (ra2_v && (r2_amax_tile > amax_t))    amax_t    <= r2_amax_tile;
            if (rm2_v && (r2_rmax_tile > row_max_t)) row_max_t <= r2_rmax_tile;
            if (rs2_v) sum_sq_t  <= sum_sq_t  + {10'd0, r2_sumsq_tile};
            if (re2_v) row_sum_t <= row_sum_t + {8'd0,  r2_sumexp_tile};

            case (state)
                S_IDLE: begin
                    if (cmd_start) begin
                        op_q              <= cfg_op;
                        flags_q           <= cfg_flags;
                        T_q               <= cfg_T;
                        d_tiles_q         <= cfg_d_tiles;
                        in0_base_q        <= cfg_in0_base;
                        in1_base_q        <= cfg_in1_base;
                        dst_base_q        <= cfg_dst_base;
                        act_base_q        <= cfg_act_base;
                        gam_base_q        <= cfg_gam_base;
                        mul_q_r           <= cfg_mul_q;
                        rshift_q          <= cfg_rshift;
                        aux_q             <= cfg_aux;
                        tok_idx           <= 16'd0;
                        rope_tok_gam_base <= cfg_gam_base;
                        perf_cycles       <= 32'd0;
                        if ((cfg_T == 16'd0) || (cfg_d_tiles == 16'd0))
                            state <= S_DONE;
                        else
                            state <= S_TOK_INIT;
                    end
                end

                // Initialize per-token accumulators & select Pass 0 mode
                S_TOK_INIT: begin
                    amax_t     <= 16'd0;
                    row_max_t  <= -16'sd32768;
                    sum_sq_t   <= 48'd0;
                    row_sum_t  <= 30'd0;
                    pass_idx   <= 2'd0;
                    sm_max_j_q <= {1'b0, tok_idx} + {1'b0, aux_q};

                    case (op_q)
                        OP_DEQUANT_REQ: pmode <= PM_DEQUANT;
                        OP_RMSNORM:     pmode <= PM_RMS_SUMSQ;
                        OP_SWIGLU:      pmode <= PM_SWIGLU;
                        OP_ADD:         pmode <= PM_ADD;
                        OP_ROPE:        pmode <= PM_ROPE;
                        default:        pmode <= PM_SM_MAX;
                    endcase

                    // Wait 4 cycles so tok_amax_cur (1 cyc) + u_dyn_scale (3 cyc) settle
                    sc_wait_cnt <= 3'd4;
                    state       <= S_SCALAR_SET;
                end

                // Wait for scalar normalization unit (dyn_scale / rsqrt / rcp) then launch stream
                S_SCALAR_SET: begin
                    if (sc_wait_cnt != 3'd0) begin
                        sc_wait_cnt <= sc_wait_cnt - 3'd1;
                    end else begin
                        logic [5:0] next_rsh, next_rsh_m1;
                        case (pmode)
                            PM_DEQUANT, PM_SM_MAX: begin
                                p_mul_q  <= dyn_eff_mul;
                                next_rsh = dyn_eff_rsh;
                            end
                            PM_RMS_APPLY: begin
                                p_mul_q  <= rsqrt_mant;
                                next_rsh = rsqrt_rsh;
                            end
                            PM_REQUANT: begin
                                p_mul_q  <= rcp_mant;
                                next_rsh = rcp_rsh;
                            end
                            default: begin
                                p_mul_q  <= 16'd0;
                                next_rsh = 6'd0;
                            end
                        endcase

                        next_rsh_m1  = next_rsh - 6'd1;
                        p_rsh_zero_q <= (next_rsh == 6'd0);
                        p_rsh_c_q    <= (next_rsh == 6'd0) ? 3'd0 : next_rsh_m1[5:3];
                        p_rsh_f_q    <= (next_rsh == 6'd0) ? 3'd0 : next_rsh_m1[2:0];

                        d_cnt        <= 16'd0;
                        ph_cnt       <= 1'b0;
                        in0_addr_cur <= in0_base_q + tok_idx[SRAM_AW-1:0];
                        in1_addr_cur <= in1_base_q + tok_idx[SRAM_AW-1:0];
                        dst_addr_cur <= dst_base_q + tok_idx[SRAM_AW-1:0];
                        act_addr_cur <= act_base_q + tok_idx[SRAM_AW-1:0];
                        gam_addr_cur <= (op_q == OP_ROPE && rope_per_tok) ? rope_tok_gam_base : gam_base_q;
                        state        <= S_STREAM;
                    end
                end

                // Issue tile-major reads (d = 0..d_tiles-1; stride = T_q)
                S_STREAM: begin
                    rd_v0   <= 1'b1;
                    rd_ph0  <= ph_cnt;
                    rd_d0   <= d_cnt;
                    rd_dst0 <= dst_addr_cur;
                    rd_act0 <= act_addr_cur;

                    // Select read address for out_sram and gamma_sram
                    if ((pmode == PM_SM_EXP) || (pmode == PM_REQUANT)) begin
                        out_raddr_q <= dst_addr_cur;
                    end else if (two_in_pass && ph_cnt) begin
                        out_raddr_q <= in1_addr_cur;
                    end else begin
                        out_raddr_q <= in0_addr_cur;
                    end
                    gam_raddr_q <= gam_addr_cur;

                    if (two_in_pass && !ph_cnt) begin
                        ph_cnt <= 1'b1;
                    end else begin
                        ph_cnt       <= 1'b0;
                        in0_addr_cur <= in0_addr_cur + T_q[SRAM_AW-1:0];
                        in1_addr_cur <= in1_addr_cur + T_q[SRAM_AW-1:0];
                        dst_addr_cur <= dst_addr_cur + T_q[SRAM_AW-1:0];
                        act_addr_cur <= act_addr_cur + T_q[SRAM_AW-1:0];
                        gam_addr_cur <= gam_addr_cur + GAMMA_AW'(1);

                        if (d_cnt == d_tiles_q - 16'd1) begin
                            state <= S_DRAIN;
                        end else begin
                            d_cnt <= d_cnt + 16'd1;
                        end
                    end
                end

                // Wait for pipeline, reduction trees & SRAM writeback to completely drain
                S_DRAIN: begin
                    if (!pipe_busy) begin
                        state <= S_NEXT_PASS;
                    end
                end

                // Decide next pass for this token, or advance to next token
                S_NEXT_PASS: begin
                    if ((op_q == OP_RMSNORM) && (pass_idx == 2'd0)) begin
                        // Pass 0 (SUMSQ) -> Pass 1 (APPLY): wait 6 cyc for rms(3) + rsqrt(3)
                        pass_idx    <= 2'd1;
                        pmode       <= PM_RMS_APPLY;
                        sc_wait_cnt <= 3'd6;
                        state       <= S_SCALAR_SET;
                    end else if ((op_q == OP_SOFTMAX) && (pass_idx == 2'd0)) begin
                        // Pass 0 (MAX) -> Pass 1 (EXP)
                        pass_idx    <= 2'd1;
                        pmode       <= PM_SM_EXP;
                        sc_wait_cnt <= 3'd0;
                        state       <= S_SCALAR_SET;
                    end else if ((op_q == OP_SOFTMAX) && (pass_idx == 2'd1)) begin
                        // Pass 1 (EXP) -> Pass 2 (REQUANT / normalize P -> act_sram): wait 3 cyc for rcp
                        pass_idx    <= 2'd2;
                        pmode       <= PM_REQUANT;
                        sc_wait_cnt <= 3'd3;
                        state       <= S_SCALAR_SET;
                    end else if ((pmode != PM_REQUANT) && do_requant) begin
                        // Final Q7.8 pass -> dynamic int8 requant pass into act_sram + save tok_amax
                        tok_amax_vpu_we    <= 1'b1;
                        tok_amax_vpu_wdata <= amax_t;
                        pass_idx           <= pass_idx + 2'd1;
                        pmode              <= PM_REQUANT;
                        sc_wait_cnt        <= 3'd3;
                        state              <= S_SCALAR_SET;
                    end else begin
                        // Token complete!
                        if (tok_idx == T_q - 16'd1) begin
                            state <= S_DONE;
                        end else begin
                            tok_idx           <= tok_idx + 16'd1;
                            rope_tok_gam_base <= rope_tok_gam_base + d_tiles_q[GAMMA_AW-1:0];
                            state             <= S_TOK_INIT;
                        end
                    end
                end

                S_DONE: begin
                    state <= S_IDLE;
                end

                default: state <= S_IDLE;
            endcase
        end
    end
endmodule
