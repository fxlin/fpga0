// Lab 20b: Weight-Stationary Processing Element (PE) with 2x DSP48E2 Weight Packing + MREG.
//
// Upgrades Lab 20's double-buffered pe_ws with two single-chip scaling features:
//   1. PIPE_MREG = 1 (default when USE_DSP=1): registers the multiplier product (DSP48E2 MREG)
//      before the vertical PCOUT -> PCIN ALU adder (PREG), splitting PREADD+MULT from ALU to
//      push the DSP grid ceiling past 500 MHz with +1 cycle total latency and 0 extra skew FFs.
//   2. PACK_W2 = 1 (default when USE_DSP=1): packs TWO 4-bit signed weights (w1, w0) into the
//      27-bit DSP48E2 port A using the exact zero-adder identity:
//          (w1 * 2^18) + w0 == { sign_ext(w1 - w0[3]), {14{w0[3]}}, w0[3:0] }
//      Multiplying by shared signed int8 activation a_in on port B computes two W4A8 MACs/cycle
//      inside one DSP48E2 and accumulates cleanly down all N <= 64 vertical cascade rows with
//      zero per-PE correction logic (a single +P[17] sign-borrow fix runs at the column bottom).
//      Runtime W8A8 mode (mode_w8=1) seamlessly maps w_shadow[7:0] onto port A for 1x W8A8.
module pe_ws #(
    parameter int W_BITS       = 8,         // shift-chain width: 4 (W4 only) or 8 (W8 or 2xW4)
    parameter int ACC_W        = 36,        // vertical psum width (36b for PACK_W2, 24/32b else)
    parameter bit USE_DSP      = 1'b1,      // 0: LUT+CARRY8 MACs, 1: 1 DSP48E2 per PE
    parameter bit DOUBLE_BUF_W = 1'b1,      // 1: background w_shadow shift + diagonal swap_in
    parameter bit PACK_W2      = USE_DSP,   // 1: 2x W4A8 weight packing in 27x18 DSP48E2
    parameter bit SUPPORT_W8   = USE_DSP,   // 1: runtime W8A8 mode via mode_w8
    parameter bit PIPE_MREG    = USE_DSP    // 1: 2-cycle MAC (DSP48E2 MREG + PREG)
) (
    input  logic                      clk,
    input  logic                      rst,
    input  logic                      load_w,   // 1: shift weights top -> bottom (w_shadow if DBUF)
    input  logic                      comp_en,  // 1: advance datapath
    input  logic                      mode_w8,  // static per-run: 0=W4A8 (2x if PACK_W2), 1=W8A8
    input  logic                      swap_in,  // DBUF: latch active weight <= w_shadow at posedge
    output logic                      swap_out, // DBUF: horizontal hop aligned with a_out
    input  logic signed [W_BITS-1:0]  w_in,
    output logic signed [W_BITS-1:0]  w_out,
    input  logic signed [7:0]         a_in,
    output logic signed [7:0]         a_out,
    input  logic signed [ACC_W-1:0]   p_in,
    output logic signed [ACC_W-1:0]   p_out
);
    // ------------------------------------------------------------------ weight registers
    // In PACK_W2=1 mode, w_shadow holds {w1[3:0], w0[3:0]} (or int8 when mode_w8=1).
    // On swap_in, we pre-adjust w_hi_reg = w1 - w0[3] (5-bit signed in [-9, +7]) so the
    // 27-bit DSP48E2 A operand is a pure zero-adder bit concatenation with zero pre-adder.
    logic signed [W_BITS-1:0] w_reg;
    logic signed [4:0]        w_hi_reg;
    logic [3:0]               w_lo_reg;

    if (DOUBLE_BUF_W) begin : g_dbuf
        logic signed [W_BITS-1:0] w_shadow;
        assign w_out = w_shadow;

        always_ff @(posedge clk) begin
            if (rst) begin
                w_shadow <= '0;
            end else if (load_w) begin
                w_shadow <= w_in;
            end
        end

        if (PACK_W2) begin : g_pack_swap
            wire [3:0] sh_lo = w_shadow[3:0];
            wire [3:0] sh_hi = w_shadow[7:4];
            wire signed [4:0] sh_hi_ext = {sh_hi[3], sh_hi};
            wire signed [4:0] sh_hi_adj = sh_hi_ext - {4'd0, sh_lo[3]};

            always_ff @(posedge clk) begin
                if (rst) begin
                    w_hi_reg <= 5'sd0;
                    w_lo_reg <= 4'd0;
                    swap_out <= 1'b0;
                end else if (comp_en) begin
                    if (swap_in) begin
                        w_lo_reg <= sh_lo;
                        w_hi_reg <= (SUPPORT_W8 && mode_w8) ? sh_hi_ext : sh_hi_adj;
                    end
                    swap_out <= swap_in;
                end
            end
            assign w_reg = '0;
        end else begin : g_std_swap
            always_ff @(posedge clk) begin
                if (rst) begin
                    w_reg    <= '0;
                    swap_out <= 1'b0;
                end else if (comp_en) begin
                    if (swap_in) w_reg <= w_shadow;
                    swap_out <= swap_in;
                end
            end
            assign w_hi_reg = 5'sd0;
            assign w_lo_reg = 4'd0;
        end
    end else begin : g_sbuf
        wire _unused_swap = &{1'b0, swap_in};
        assign swap_out = 1'b0;

        if (PACK_W2) begin : g_pack_sbuf
            wire [3:0] in_lo = w_in[3:0];
            wire [3:0] in_hi = w_in[7:4];
            wire signed [4:0] in_hi_ext = {in_hi[3], in_hi};
            wire signed [4:0] in_hi_adj = in_hi_ext - {4'd0, in_lo[3]};

            // Maintain raw 8-bit shift chain for w_out while storing pre-adjusted active weight
            logic signed [W_BITS-1:0] w_raw_reg;
            assign w_out = w_raw_reg;
            assign w_reg = '0;

            always_ff @(posedge clk) begin
                if (rst) begin
                    w_raw_reg <= '0;
                    w_hi_reg  <= 5'sd0;
                    w_lo_reg  <= 4'd0;
                end else if (load_w) begin
                    w_raw_reg <= w_in;
                    w_lo_reg  <= in_lo;
                    w_hi_reg  <= (SUPPORT_W8 && mode_w8) ? in_hi_ext : in_hi_adj;
                end
            end
        end else begin : g_std_sbuf
            assign w_out    = w_reg;
            assign w_hi_reg = 5'sd0;
            assign w_lo_reg = 4'd0;

            always_ff @(posedge clk) begin
                if (rst) begin
                    w_reg <= '0;
                end else if (load_w) begin
                    w_reg <= w_in;
                end
            end
        end
    end

    // ------------------------------------------------------------------ MAC datapath
    // With PIPE_MREG=1, m_reg maps to DSP48E2.MREG and p_out maps to DSP48E2.PREG,
    // allowing vertical PCOUT -> PCIN cascade at 500+ MHz with zero extra skew FFs.
    if (PACK_W2) begin : g_mac_pack2
        wire _unused_pack = &{1'b0, w_reg};
        logic signed [26:0] w_packed_a;
        always_comb begin
            if (SUPPORT_W8 && mode_w8) begin
                w_packed_a = {{19{w_hi_reg[3]}}, w_hi_reg[3:0], w_lo_reg[3:0]};
            end else begin
                w_packed_a = {{4{w_hi_reg[4]}}, w_hi_reg[4:0], {14{w_lo_reg[3]}}, w_lo_reg[3:0]};
            end
        end

        if (USE_DSP) begin : g_dsp_p2
            if (PIPE_MREG) begin : g_mreg
                logic signed [34:0]      m_reg;
                logic signed [ACC_W-1:0] p_reg;
                always_ff @(posedge clk) begin
                    if (rst) begin
                        m_reg <= 35'sd0;
                        p_reg <= '0;
                    end else if (comp_en) begin
                        m_reg <= w_packed_a * a_in;
                        p_reg <= p_in + {{(ACC_W-35){m_reg[34]}}, m_reg};
                    end
                end
                assign p_out = p_reg;
            end else begin : g_nomreg
                logic signed [34:0]      prod_c;
                logic signed [ACC_W-1:0] p_reg;
                assign prod_c = w_packed_a * a_in;
                always_ff @(posedge clk) begin
                    if (rst) begin
                        p_reg <= '0;
                    end else if (comp_en) begin
                        p_reg <= p_in + {{(ACC_W-35){prod_c[34]}}, prod_c};
                    end
                end
                assign p_out = p_reg;
            end
        end else begin : g_lut_p2
            (* use_dsp = "no" *) logic signed [34:0] prod_c;
            assign prod_c = w_packed_a * a_in;
            if (PIPE_MREG) begin : g_mreg
                logic signed [34:0]      m_reg;
                logic signed [ACC_W-1:0] p_reg;
                always_ff @(posedge clk) begin
                    if (rst) begin
                        m_reg <= 35'sd0;
                        p_reg <= '0;
                    end else if (comp_en) begin
                        m_reg <= prod_c;
                        p_reg <= p_in + {{(ACC_W-35){m_reg[34]}}, m_reg};
                    end
                end
                assign p_out = p_reg;
            end else begin : g_nomreg
                logic signed [ACC_W-1:0] p_reg;
                always_ff @(posedge clk) begin
                    if (rst) begin
                        p_reg <= '0;
                    end else if (comp_en) begin
                        p_reg <= p_in + {{(ACC_W-35){prod_c[34]}}, prod_c};
                    end
                end
                assign p_out = p_reg;
            end
        end
    end else begin : g_mac_std
        localparam int PW = W_BITS + 8;
        wire _unused_std = &{1'b0, mode_w8, w_hi_reg, w_lo_reg};

        if (USE_DSP) begin : g_dsp_std
            if (PIPE_MREG) begin : g_mreg
                logic signed [PW-1:0] m_reg;
                (* use_dsp = "yes" *) logic signed [ACC_W-1:0] p_reg;
                always_ff @(posedge clk) begin
                    if (rst) begin
                        m_reg <= '0;
                        p_reg <= '0;
                    end else if (comp_en) begin
                        m_reg <= a_in * w_reg;
                        p_reg <= p_in + {{(ACC_W-PW){m_reg[PW-1]}}, m_reg};
                    end
                end
                assign p_out = p_reg;
            end else begin : g_nomreg
                logic signed [PW-1:0] prod_c;
                (* use_dsp = "yes" *) logic signed [ACC_W-1:0] p_reg;
                assign prod_c = a_in * w_reg;
                always_ff @(posedge clk) begin
                    if (rst) begin
                        p_reg <= '0;
                    end else if (comp_en) begin
                        p_reg <= p_in + {{(ACC_W-PW){prod_c[PW-1]}}, prod_c};
                    end
                end
                assign p_out = p_reg;
            end
        end else begin : g_lut_std
            (* use_dsp = "no" *) logic signed [PW-1:0] prod_c;
            assign prod_c = a_in * w_reg;
            if (PIPE_MREG) begin : g_mreg
                logic signed [PW-1:0]    m_reg;
                logic signed [ACC_W-1:0] p_reg;
                always_ff @(posedge clk) begin
                    if (rst) begin
                        m_reg <= '0;
                        p_reg <= '0;
                    end else if (comp_en) begin
                        m_reg <= prod_c;
                        p_reg <= p_in + {{(ACC_W-PW){m_reg[PW-1]}}, m_reg};
                    end
                end
                assign p_out = p_reg;
            end else begin : g_nomreg
                logic signed [ACC_W-1:0] p_reg;
                always_ff @(posedge clk) begin
                    if (rst) begin
                        p_reg <= '0;
                    end else if (comp_en) begin
                        p_reg <= p_in + {{(ACC_W-PW){prod_c[PW-1]}}, prod_c};
                    end
                end
                assign p_out = p_reg;
            end
        end
    end

    // Horizontal activation register (1-cycle hop left -> right).
    // Keep in fabric FFs so Vivado never absorbs horizontal a_out into vertical DSP48E2 BCOUT,
    // which otherwise collides with the vertical PCOUT->PCIN cascade (Shape Builder 18-119).
    (* keep = "true" *) logic signed [7:0] a_out_ff;
    always_ff @(posedge clk) begin
        if (rst) begin
            a_out_ff <= '0;
        end else if (comp_en) begin
            a_out_ff <= a_in;
        end
    end
    assign a_out = a_out_ff;
endmodule
