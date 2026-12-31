// Lab 21: Shared Fixed-Point LUTs & Scalar Normalization Units for the N-lane NPU VPU.
//
// Contains:
//   - vpu_silu_lane      : 1-cycle Q7.8 -> Q7.8 SiLU with linear asymptotes outside (-8, +8)
//   - vpu_exp_lane       : 1-cycle Q7.8 (diff <= 0) -> uint16 Q0.16 exp(diff)
//   - vpu_rcp_unit       : 3-cycle 30-bit unsigned u -> (mant_u16, rshift) for 127 / u
//   - vpu_rsqrt_unit     : 3-cycle 32-bit unsigned v -> (mant_u16, rshift) for 1/sqrt(v / 2^16)
//   - vpu_dyn_scale_unit : 3-cycle (mul_q u16, rshift, tok_amax u16) -> normalized (eff_mul, eff_rshift)
//
// All modules are bit-exact with labs/lab21_vpu/vpu_golden.py, Verilator -Wall clean, and
// Yosys-compatible (no `parameter string`, no `include or relative $readmemh paths).

// -----------------------------------------------------------------------------
// 1. Per-lane SiLU: Q7.8 int16 -> 1-cycle registered Q7.8 int16
// -----------------------------------------------------------------------------
module vpu_silu_lane (
    input  logic               clk,
    input  logic signed [15:0] x_q78,
    output logic signed [15:0] y_q78
);
    wire [7:0]  idx = x_q78[11:4];       // arithmetic (x >>> 4) low 8 bits = signed Q3.4 index
    logic [15:0] rom_val;
    vpu_silu_rom u_rom (.idx(idx), .dout(rom_val));

    always_ff @(posedge clk) begin
        if (x_q78 >= 16'sd2048)       y_q78 <= x_q78;
        else if (x_q78 <= -16'sd2048) y_q78 <= 16'sd0;
        else                          y_q78 <= $signed(rom_val);
    end
endmodule

// -----------------------------------------------------------------------------
// 2. Per-lane Exp: Q7.8 non-negative delta (row_max - lane >= 0) -> 2-cycle uint16 Q0.16
//    S1: clamp & register ROM index (breaks URAM -> sub -> RAMB18E2 ADDR timing path)
//    S2: vpu_exp_rom lookup -> registered exp_u16
// -----------------------------------------------------------------------------
module vpu_exp_lane (
    input  logic               clk,
    input  logic signed [17:0] neg_diff_q78, // row_max_q78 - s_q78 (>= 0 for valid scores)
    output logic [15:0]        exp_u16
);
    logic [7:0] idx_s1;
    logic       uf_s1;

    always_ff @(posedge clk) begin
        if (neg_diff_q78 >= 18'sd2048) begin
            idx_s1 <= 8'd255;
            uf_s1  <= 1'b1;
        end else if (neg_diff_q78 <= 18'sd0) begin
            idx_s1 <= 8'd0;
            uf_s1  <= 1'b0;
        end else begin
            idx_s1 <= neg_diff_q78[10:3];
            uf_s1  <= 1'b0;
        end
    end

    logic [15:0] rom_val;
    vpu_exp_rom u_rom (.idx(idx_s1), .dout(rom_val));

    always_ff @(posedge clk) begin
        if (uf_s1) exp_u16 <= 16'd0;
        else       exp_u16 <= rom_val;
    end
endmodule

// -----------------------------------------------------------------------------
// 3. Scalar Leading-Zero-Normalized Reciprocal: 30-bit unsigned u -> 127 / u
//    3-cycle pipeline (S1: priority-encode, S2: barrel shift, S3: ROM lookup)
// -----------------------------------------------------------------------------
module vpu_rcp_unit (
    input  logic        clk,
    input  logic [29:0] u_in,
    output logic [15:0] mant_u16,
    output logic [5:0]  rshift_out
);
    logic [4:0]  msb_c;
    logic        nz_c;

    always_comb begin
        msb_c = 5'd0;
        nz_c  = 1'b0;
        for (int i = 0; i < 30; i++) begin
            if (u_in[i]) begin
                msb_c = 5'(i);
                nz_c  = 1'b1;
            end
        end
    end

    logic [4:0]  msb_s1, msb_s2;
    logic        nz_s1,  nz_s2;
    logic [29:0] u_s1;
    logic [7:0]  idx_s2;

    always_ff @(posedge clk) begin
        msb_s1 <= msb_c;
        nz_s1  <= nz_c;
        u_s1   <= u_in;
    end

    wire [29:0] u_norm_s1 = u_s1 << (5'd29 - msb_s1);
    wire        _unused_unorm = &{1'b0, u_norm_s1[29], u_norm_s1[20:0]};

    always_ff @(posedge clk) begin
        msb_s2 <= msb_s1;
        nz_s2  <= nz_s1;
        idx_s2 <= u_norm_s1[28:21];
    end

    logic [15:0] rom_val;
    vpu_rcp_rom u_rom (.idx(idx_s2), .dout(rom_val));

    always_ff @(posedge clk) begin
        if (!nz_s2) begin
            mant_u16   <= 16'd0;
            rshift_out <= 6'd8;
        end else begin
            mant_u16   <= rom_val;
            rshift_out <= {1'b0, msb_s2} + 6'd8;
        end
    end
endmodule

// -----------------------------------------------------------------------------
// 4. Scalar Even-Shift-Normalized Rsqrt: 32-bit unsigned v -> 1/sqrt(v / 2^16)
//    3-cycle pipeline (S1: priority-encode, S2: barrel shift, S3: ROM lookup)
// -----------------------------------------------------------------------------
module vpu_rsqrt_unit (
    input  logic        clk,
    input  logic [31:0] v_in,
    output logic [15:0] mant_u16,
    output logic [5:0]  rshift_out
);
    wire [31:0] v_safe = (v_in == 32'd0) ? 32'd1 : v_in;
    logic [4:0] msb_c;

    always_comb begin
        msb_c = 5'd0;
        for (int i = 0; i < 32; i++) begin
            if (v_safe[i]) msb_c = 5'(i);
        end
    end

    logic [4:0]  msb_s1;
    logic [31:0] v_s1;

    always_ff @(posedge clk) begin
        msb_s1 <= msb_c;
        v_s1   <= v_safe;
    end

    wire [31:0] v_norm_s1 = v_s1 << (5'd31 - msb_s1);
    wire        _unused_vnorm = &{1'b0, v_norm_s1[31], v_norm_s1[23:0]};

    logic [3:0] k_s2;
    logic [7:0] idx_s2;

    always_ff @(posedge clk) begin
        k_s2   <= msb_s1[4:1];
        idx_s2 <= {msb_s1[0], v_norm_s1[30:24]};
    end

    logic [15:0] rom_val;
    vpu_rsqrt_rom u_rom (.idx(idx_s2), .dout(rom_val));

    always_ff @(posedge clk) begin
        mant_u16   <= rom_val;
        rshift_out <= {2'b00, k_s2} + 6'd7;
    end
endmodule

// -----------------------------------------------------------------------------
// 5. Scalar Dynamic Scale Combiner: (mul_q * tok_amax) / 2^rshift
//    3-cycle pipeline (S1: 16x16 multiply, S2: priority-encode, S3: shift + normalize)
// -----------------------------------------------------------------------------
module vpu_dyn_scale_unit (
    input  logic        clk,
    input  logic        use_tok_scale,
    input  logic [15:0] mul_q,
    input  logic [5:0]  rshift_in,
    input  logic [15:0] tok_amax,
    output logic [15:0] eff_mul,
    output logic [5:0]  eff_rshift
);
    logic        use_s1, use_s2;
    logic [15:0] mul_s1, mul_s2;
    logic [5:0]  rsh_s1, rsh_s2;
    logic [31:0] prod_s1, prod_s2;

    always_ff @(posedge clk) begin
        use_s1  <= use_tok_scale;
        mul_s1  <= mul_q;
        rsh_s1  <= rshift_in;
        prod_s1 <= mul_q * tok_amax;
    end

    logic [4:0] msb_c;
    logic       nz_c;
    always_comb begin
        msb_c = 5'd0;
        nz_c  = 1'b0;
        for (int i = 0; i < 32; i++) begin
            if (prod_s1[i]) begin
                msb_c = 5'(i);
                nz_c  = 1'b1;
            end
        end
    end

    logic [4:0] sh_dyn_s2;
    logic       nz_s2;

    always_ff @(posedge clk) begin
        use_s2    <= use_s1;
        mul_s2    <= mul_s1;
        rsh_s2    <= rsh_s1;
        prod_s2   <= prod_s1;
        nz_s2     <= nz_c;
        sh_dyn_s2 <= (msb_c > 5'd15) ? (msb_c - 5'd15) : 5'd0;
    end

    wire [31:0] norm_s2 = prod_s2 >> sh_dyn_s2;
    wire        _unused_norm = &{1'b0, norm_s2[31:16]};

    always_ff @(posedge clk) begin
        if (!use_s2) begin
            eff_mul    <= mul_s2;
            eff_rshift <= rsh_s2;
        end else if (!nz_s2) begin
            eff_mul    <= 16'd0;
            eff_rshift <= 6'd0;
        end else begin
            eff_mul    <= norm_s2[15:0];
            eff_rshift <= (rsh_s2 > {1'b0, sh_dyn_s2}) ? (rsh_s2 - {1'b0, sh_dyn_s2}) : 6'd0;
        end
    end
endmodule
