// Lab 21: Integrated MXU + VPU + Shared URAM Scratchpad Core (Alveo U50 & Lab 22 NPU Foundation).
//
// Combines on shared on-chip URAM288 scratchpads (act_sram, out_sram, gamma_sram):
//   - Lab 20 double-buffered W4A8/W8A8 MXU (mxu_engine + systolic_gemm)
//   - Lab 21 6-op fixed-point N-lane VPU (vpu_core: DEQUANT_REQ, RMSNORM, SWIGLU, ADD, ROPE, SOFTMAX)
//   - HBM2 I/O DMA (DMA_LOAD_OUT, DMA_LOAD_GAMMA, DMA_LOAD_ACT, DMA_STORE_OUT)
//
// Executes a full Transformer SwiGLU MLP block (RMSNorm -> Gate -> Up -> SwiGLU -> Down + Residual)
// and Self-Attention (Q@K^T -> Softmax -> P@V) 100% inside on-chip URAM with zero intermediate HBM
// spills or host scale round-trips.
//
// AXI4-Lite control map (Vitis ap_ctrl_hs):
//   0x00 AP_CTRL  : [0]=ap_start, [1]=ap_done(COR), [2]=ap_idle, [3]=ap_ready
//   0x10/14 io_addr   : 64-bit HBM[1] base address (DMA_LOAD / DMA_STORE)
//   0x1C/20 w_addr    : 64-bit HBM[0] weight address (MXU_GEMM)
//   0x28 cmd_word0    : [3:0]=cmd_type, [7:4]=sub_op(vpu_op/w8), [11:8]=flags, [27:12]=T
//   0x30 cmd_word1    : [15:0]=k_tiles/d_tiles/entries, [31:16]=m_tiles/num_beats
//   0x38 cmd_word2    : [15:0]=g_tiles/mul_q, [21:16]=rshift
//   0x40 cmd_word3    : [15:0]=in0_slot/act_slot, [31:16]=in1_slot/gam_slot
//   0x48 cmd_word4    : [15:0]=dst_slot/out_slot, [31:16]=act_dst_slot
//   0x50 cmd_word5    : [31:0]=w_beats (MXU) or aux (VPU: eps_q / pos_offset)
//   0x58 PERF_CYC(RO) : cycles of last command
//   0x60 INFO    (RO) : {N[7:0], USE_DSP[7:0], SRAM_AW[7:0], GAMMA_AW[7:0]}
//   0x64 CAP     (RO) : 0x0000_000F (DBUF_MXU | W8_MXU | VPU_6OP | CMD_SEQ)
//
// cmd_type values (cmd_word0[3:0]):
//   0 = NOP
//   1 = DMA_LOAD_OUT   (HBM[1] int64 beats -> out_sram[dst_slot .. dst_slot + entries - 1])
//   2 = DMA_LOAD_GAMMA (HBM[1] int16 beats -> gamma_sram[gam_slot .. gam_slot + entries - 1])
//   3 = DMA_STORE_OUT  (out_sram[in0_slot .. in0_slot + entries - 1] -> HBM[1] int64 beats)
//   4 = DMA_LOAD_ACT   (HBM[1] int8 beats  -> act_sram[act_dst_slot .. + entries - 1])
//   5 = MXU_GEMM       (act_sram[act_slot] x HBM[0](w_addr) -> out_sram[out_slot], sub_op[0]=W8)
//   6 = VPU_OP         (vpu_core op=sub_op[2:0], flags, slots, mul_q, rshift, aux)
//   7 = CMD_LOAD_CMDS  (HBM[1] 256b descriptors, 2/beat -> cmd_sram[dst_slot .. + entries - 1])
//   8 = CMD_RUN_SEQ    (execute entries=w1_lo descriptors from cmd_sram[in0_slot ..] in 1 ap_start)
//
// 256-bit descriptor format (32 B, little-endian words 0..7):
//   [31:0]=cw0, [63:32]=cw1, [95:64]=cw2, [127:96]=cw3, [159:128]=cw4, [191:160]=cw5,
//   [223:192]=io_off_beats (added *64B to io_addr base), [255:224]=w_off_beats (*64B to w_addr base)
module npu_vpu_core #(
    parameter int N           = 32,
    parameter int SRAM_DEPTH  = 4096,
    parameter int GAMMA_DEPTH = 512,
    parameter int MAX_TOKENS  = 256,
    parameter int CMD_DEPTH   = 512,
    parameter bit USE_DSP     = 1'b1
) (
    input  logic         ap_clk,
    input  logic         ap_rst_n,

    // AXI4-Lite control slave
    input  logic         s_axi_awvalid,
    output logic         s_axi_awready,
    input  logic [11:0]  s_axi_awaddr,
    input  logic         s_axi_wvalid,
    output logic         s_axi_wready,
    input  logic [31:0]  s_axi_wdata,
    input  logic [3:0]   s_axi_wstrb,
    output logic         s_axi_bvalid,
    input  logic         s_axi_bready,
    output logic [1:0]   s_axi_bresp,
    input  logic         s_axi_arvalid,
    output logic         s_axi_arready,
    input  logic [11:0]  s_axi_araddr,
    output logic         s_axi_rvalid,
    input  logic         s_axi_rready,
    output logic [31:0]  s_axi_rdata,
    output logic [1:0]   s_axi_rresp,

    // m_axi_io: 512-bit AXI4 R/W master (HBM[1])
    output logic         m_axi_io_arvalid,
    input  logic         m_axi_io_arready,
    output logic [63:0]  m_axi_io_araddr,
    output logic [7:0]   m_axi_io_arlen,
    output logic [2:0]   m_axi_io_arsize,
    output logic [1:0]   m_axi_io_arburst,
    input  logic         m_axi_io_rvalid,
    output logic         m_axi_io_rready,
    input  logic [511:0] m_axi_io_rdata,
    output logic         m_axi_io_awvalid,
    input  logic         m_axi_io_awready,
    output logic [63:0]  m_axi_io_awaddr,
    output logic [7:0]   m_axi_io_awlen,
    output logic [2:0]   m_axi_io_awsize,
    output logic [1:0]   m_axi_io_awburst,
    output logic         m_axi_io_wvalid,
    input  logic         m_axi_io_wready,
    output logic [511:0] m_axi_io_wdata,
    output logic [63:0]  m_axi_io_wstrb,
    output logic         m_axi_io_wlast,
    input  logic         m_axi_io_bvalid,
    output logic         m_axi_io_bready,

    // m_axi_w: 512-bit AXI4 Read-Only master (HBM[0])
    output logic         m_axi_w_arvalid,
    input  logic         m_axi_w_arready,
    output logic [63:0]  m_axi_w_araddr,
    output logic [7:0]   m_axi_w_arlen,
    output logic [2:0]   m_axi_w_arsize,
    output logic [1:0]   m_axi_w_arburst,
    input  logic         m_axi_w_rvalid,
    output logic         m_axi_w_rready,
    input  logic [511:0] m_axi_w_rdata
);
    localparam int SRAM_AW  = $clog2(SRAM_DEPTH);
    localparam int GAMMA_AW = $clog2(GAMMA_DEPTH);
    localparam int CMD_AW   = $clog2(CMD_DEPTH);
    localparam int ACT_W    = 8 * N;
    localparam int OUT_W    = 48 * N;
    localparam int GAM_W    = 16 * N;

    localparam int ACT_PER_BEAT = 512 / ACT_W;           // 16(N=4), 8(N=8), 4(N=16), 2(N=32)
    localparam int ACT_SUB_W    = (ACT_PER_BEAT > 1) ? $clog2(ACT_PER_BEAT) : 1;
    localparam int GAM_PER_BEAT = 512 / GAM_W;           // 8(N=4), 4(N=8), 2(N=16), 1(N=32)
    localparam int GAM_SUB_W    = (GAM_PER_BEAT > 1) ? $clog2(GAM_PER_BEAT) : 1;

    // Output 64-bit staging geometry: N=4 -> 2 rows/beat, N>=8 -> (N/8) beats/row
    localparam int OUT_BEATS_PER_ROW = (N >= 8) ? (N / 8) : 1;
    localparam int OUT_ROWS_PER_BEAT = (N < 8)  ? (8 / N) : 1;
    localparam int OUT_BEAT_W        = (OUT_BEATS_PER_ROW > 1) ? $clog2(OUT_BEATS_PER_ROW) : 1;

    localparam logic [3:0] CMD_NOP            = 4'd0;
    localparam logic [3:0] CMD_DMA_LOAD_OUT   = 4'd1;
    localparam logic [3:0] CMD_DMA_LOAD_GAMMA = 4'd2;
    localparam logic [3:0] CMD_DMA_STORE_OUT  = 4'd3;
    localparam logic [3:0] CMD_DMA_LOAD_ACT   = 4'd4;
    localparam logic [3:0] CMD_MXU_GEMM       = 4'd5;
    localparam logic [3:0] CMD_VPU_OP         = 4'd6;
    localparam logic [3:0] CMD_LOAD_CMDS      = 4'd7;
    localparam logic [3:0] CMD_RUN_SEQ        = 4'd8;

    // =========================================================================
    // 1. AXI4-Lite Control Registers (host regs) + Active Execution Registers
    // =========================================================================
    logic        ap_start_q, ap_done_q, ap_idle_q, ap_ready_q;
    logic [63:0] host_io_addr_q, host_w_addr_q;
    logic [31:0] host_cw0_q, host_cw1_q, host_cw2_q, host_cw3_q, host_cw4_q, host_cw5_q;
    logic [63:0] io_addr_q, w_addr_q;
    logic [31:0] cw0_q, cw1_q, cw2_q, cw3_q, cw4_q, cw5_q;
    logic [31:0] perf_cyc_q;

    wire [3:0]  cmd_type   = cw0_q[3:0];
    wire [3:0]  cmd_sub_op = cw0_q[7:4];
    wire [3:0]  cmd_flags  = cw0_q[11:8];
    wire [15:0] cmd_T      = cw0_q[27:12];
    wire [15:0] cmd_w1_lo  = cw1_q[15:0];
    wire [15:0] cmd_w1_hi  = cw1_q[31:16];
    wire [15:0] cmd_w2_lo  = cw2_q[15:0];
    wire [5:0]  cmd_rshift = cw2_q[21:16];
    wire [15:0] cmd_in0    = cw3_q[15:0];
    wire [15:0] cmd_in1    = cw3_q[31:16];
    wire [15:0] cmd_dst    = cw4_q[15:0];
    wire [15:0] cmd_act    = cw4_q[31:16];
    wire [31:0] cmd_w5     = cw5_q;

    wire [31:0] info_word = {8'(N), 8'(USE_DSP), 8'(SRAM_AW), 8'(GAMMA_AW)};
    wire [31:0] cap_word  = {28'd0, 1'b1, 1'b1, USE_DSP, 1'b1}; // bit0=DBUF, 1=W8, 2=VPU_6OP, 3=CMD_SEQ

    typedef enum logic [3:0] {
        S_IDLE       = 4'd0,
        S_SEQ_FETCH  = 4'd1,
        S_DISPATCH   = 4'd2,
        S_LOAD_OUT   = 4'd3,
        S_LOAD_GAMMA = 4'd4,
        S_LOAD_ACT   = 4'd5,
        S_LOAD_CMDS  = 4'd6,
        S_STORE_OUT  = 4'd7,
        S_MXU        = 4'd8,
        S_VPU        = 4'd9,
        S_STEP_DONE  = 4'd10,
        S_FINISH     = 4'd11
    } state_t;
    state_t state;

    logic        aw_seen, w_seen;
    logic [11:0] aw_addr_q;
    logic [31:0] w_data_q;
    logic        b_valid_q, r_valid_q;
    logic [31:0] r_data_q;

    assign s_axi_awready = !aw_seen && !b_valid_q;
    assign s_axi_wready  = !w_seen  && !b_valid_q;
    assign s_axi_bvalid  = b_valid_q;
    assign s_axi_bresp   = 2'b00;
    assign s_axi_arready = !r_valid_q;
    assign s_axi_rvalid  = r_valid_q;
    assign s_axi_rdata   = r_data_q;
    assign s_axi_rresp   = 2'b00;

    wire wr_fire = (aw_seen || s_axi_awvalid) && (w_seen || s_axi_wvalid) && !b_valid_q;
    wire [11:0] wr_addr = aw_seen ? aw_addr_q : s_axi_awaddr;
    wire [31:0] wr_data = w_seen  ? w_data_q  : s_axi_wdata;
    wire _unused_axil = &{1'b0, s_axi_wstrb, s_axi_araddr[11:8], wr_addr[11:8],
                          cw0_q[31:28], cw2_q[31:22],
                          cmd_in0[15:SRAM_AW], cmd_in1[15:SRAM_AW], cmd_dst[15:SRAM_AW], cmd_act[15:SRAM_AW],
                          host_cw3_q[15:CMD_AW]};

    always_ff @(posedge ap_clk) begin
        if (!ap_rst_n) begin
            aw_seen <= 1'b0; w_seen <= 1'b0;
            aw_addr_q <= 12'd0; w_data_q <= 32'd0;
            b_valid_q <= 1'b0; r_valid_q <= 1'b0; r_data_q <= 32'd0;
            ap_start_q <= 1'b0; ap_done_q <= 1'b0;
            host_io_addr_q <= 64'd0; host_w_addr_q <= 64'd0;
            host_cw0_q <= 32'd0; host_cw1_q <= 32'd0; host_cw2_q <= 32'd0;
            host_cw3_q <= 32'd0; host_cw4_q <= 32'd0; host_cw5_q <= 32'd0;
        end else begin
            if (s_axi_awvalid && s_axi_awready && !wr_fire) begin
                aw_seen <= 1'b1; aw_addr_q <= s_axi_awaddr;
            end
            if (s_axi_wvalid && s_axi_wready && !wr_fire) begin
                w_seen <= 1'b1; w_data_q <= s_axi_wdata;
            end
            if (b_valid_q && s_axi_bready) b_valid_q <= 1'b0;

            if (state == S_IDLE && ap_start_q) ap_start_q <= 1'b0;

            if (wr_fire) begin
                aw_seen <= 1'b0; w_seen <= 1'b0; b_valid_q <= 1'b1;
                case (wr_addr[7:0])
                    8'h00: if (wr_data[0]) ap_start_q <= 1'b1;
                    8'h10: host_io_addr_q[31:0]  <= wr_data;
                    8'h14: host_io_addr_q[63:32] <= wr_data;
                    8'h1C: host_w_addr_q[31:0]   <= wr_data;
                    8'h20: host_w_addr_q[63:32]  <= wr_data;
                    8'h28: host_cw0_q            <= wr_data;
                    8'h30: host_cw1_q            <= wr_data;
                    8'h38: host_cw2_q            <= wr_data;
                    8'h40: host_cw3_q            <= wr_data;
                    8'h48: host_cw4_q            <= wr_data;
                    8'h50: host_cw5_q            <= wr_data;
                    default: ;
                endcase
            end

            if (r_valid_q && s_axi_rready) r_valid_q <= 1'b0;
            if (s_axi_arvalid && s_axi_arready) begin
                r_valid_q <= 1'b1;
                case (s_axi_araddr[7:0])
                    8'h00: begin
                        r_data_q  <= {28'd0, ap_ready_q, ap_idle_q, ap_done_q, ap_start_q};
                        ap_done_q <= 1'b0;
                    end
                    8'h10: r_data_q <= host_io_addr_q[31:0];
                    8'h14: r_data_q <= host_io_addr_q[63:32];
                    8'h1C: r_data_q <= host_w_addr_q[31:0];
                    8'h20: r_data_q <= host_w_addr_q[63:32];
                    8'h28: r_data_q <= host_cw0_q;
                    8'h30: r_data_q <= host_cw1_q;
                    8'h38: r_data_q <= host_cw2_q;
                    8'h40: r_data_q <= host_cw3_q;
                    8'h48: r_data_q <= host_cw4_q;
                    8'h50: r_data_q <= host_cw5_q;
                    8'h58: r_data_q <= perf_cyc_q;
                    8'h60: r_data_q <= info_word;
                    8'h64: r_data_q <= cap_word;
                    default: r_data_q <= 32'd0;
                endcase
            end

            // Set ap_done_q AFTER clear-on-read so a simultaneous poll never loses a done pulse
            if (state == S_FINISH) ap_done_q <= 1'b1;
        end
    end

    assign ap_idle_q  = (state == S_IDLE);
    assign ap_ready_q = (state == S_FINISH);

    // =========================================================================
    // 2. Shared On-Chip URAM/BRAM Scratchpads (act_sram, out_sram, gamma_sram)
    // =========================================================================
    logic               act_we;
    logic [SRAM_AW-1:0] act_waddr, act_raddr;
    logic [ACT_W-1:0]   act_wdata, act_rdata_oreg, act_rdata_q;

    if (SRAM_DEPTH >= 2048) begin : g_act_uram
        (* ram_style = "ultra" *) logic [ACT_W-1:0] act_mem [SRAM_DEPTH];
        logic [ACT_W-1:0] act_raw;
        always_ff @(posedge ap_clk) begin
            if (act_we) act_mem[act_waddr] <= act_wdata;
            act_raw        <= act_mem[act_raddr];
            act_rdata_oreg <= act_raw;
            act_rdata_q    <= act_rdata_oreg;
        end
    end else begin : g_act_bram
        (* ram_style = "block" *) logic [ACT_W-1:0] act_mem [SRAM_DEPTH];
        logic [ACT_W-1:0] act_raw;
        always_ff @(posedge ap_clk) begin
            if (act_we) act_mem[act_waddr] <= act_wdata;
            act_raw        <= act_mem[act_raddr];
            act_rdata_oreg <= act_raw;
            act_rdata_q    <= act_rdata_oreg;
        end
    end

    logic               out_we;
    logic [SRAM_AW-1:0] out_waddr, out_raddr;
    logic [OUT_W-1:0]   out_wdata, out_rdata_oreg;

    if (SRAM_DEPTH >= 2048) begin : g_out_uram
        (* ram_style = "ultra" *) logic [OUT_W-1:0] out_mem [SRAM_DEPTH];
        logic [OUT_W-1:0] out_raw;
        always_ff @(posedge ap_clk) begin
            if (out_we) out_mem[out_waddr] <= out_wdata;
            out_raw        <= out_mem[out_raddr];
            out_rdata_oreg <= out_raw;
        end
    end else begin : g_out_bram
        (* ram_style = "block" *) logic [OUT_W-1:0] out_mem [SRAM_DEPTH];
        logic [OUT_W-1:0] out_raw;
        always_ff @(posedge ap_clk) begin
            if (out_we) out_mem[out_waddr] <= out_wdata;
            out_raw        <= out_mem[out_raddr];
            out_rdata_oreg <= out_raw;
        end
    end

    logic                gam_we;
    logic [GAMMA_AW-1:0] gam_waddr, gam_raddr;
    logic [GAM_W-1:0]    gam_wdata, gam_rdata_oreg;

    (* ram_style = "block" *) logic [GAM_W-1:0] gam_mem [GAMMA_DEPTH];
    logic [GAM_W-1:0] gam_raw;
    always_ff @(posedge ap_clk) begin
        if (gam_we) gam_mem[gam_waddr] <= gam_wdata;
        gam_raw        <= gam_mem[gam_raddr];
        gam_rdata_oreg <= gam_raw;
    end

    // On-chip Command Buffer (CMD_DEPTH x 256b -> 4 BRAM36 at depth=512, 2-cycle OREG read)
    logic               cmd_we;
    logic [CMD_AW-1:0]  cmd_waddr, cmd_raddr;
    logic [255:0]       cmd_wdata, cmd_rdata_oreg;

    (* ram_style = "block" *) logic [255:0] cmd_mem [CMD_DEPTH];
    logic [255:0] cmd_raw;
    always_ff @(posedge ap_clk) begin
        if (cmd_we) cmd_mem[cmd_waddr] <= cmd_wdata;
        cmd_raw        <= cmd_mem[cmd_raddr];
        cmd_rdata_oreg <= cmd_raw;
    end

    // =========================================================================
    // 3. I/O Read DMA (m_axi_io AR/R -> act_sram, out_sram, or gamma_sram)
    // =========================================================================
    logic         io_dma_start, io_dma_valid, io_dma_ready, io_dma_busy;
    logic [511:0] io_dma_data;

    axi_rd_dma_512 #(
        .FIFO_DEPTH (64),
        .MAX_BURST  (64)
    ) u_io_rd_dma (
        .clk           (ap_clk),
        .rst_n         (ap_rst_n),
        .start         (io_dma_start),
        .base_addr     (io_addr_q),
        .num_beats     ({16'd0, cmd_w1_hi}),
        .busy          (io_dma_busy),
        .out_valid     (io_dma_valid),
        .out_ready     (io_dma_ready),
        .out_data      (io_dma_data),
        .m_axi_arvalid (m_axi_io_arvalid),
        .m_axi_arready (m_axi_io_arready),
        .m_axi_araddr  (m_axi_io_araddr),
        .m_axi_arlen   (m_axi_io_arlen),
        .m_axi_arsize  (m_axi_io_arsize),
        .m_axi_arburst (m_axi_io_arburst),
        .m_axi_rvalid  (m_axi_io_rvalid),
        .m_axi_rready  (m_axi_io_rready),
        .m_axi_rdata   (m_axi_io_rdata)
    );
    wire _unused_iord = &{1'b0, io_dma_busy};

    // Unpackers for LOAD_ACT, LOAD_GAMMA, LOAD_OUT, LOAD_CMDS
    logic                  rd_buf_valid;
    logic [511:0]          rd_buf_q;
    logic [ACT_SUB_W-1:0]  act_sub_idx;
    logic [GAM_SUB_W-1:0]  gam_sub_idx;
    logic                  cmd_sub_idx;
    logic [OUT_BEAT_W-1:0] out_in_beat;
    logic [OUT_W-1:0]      out_in_accum;
    logic [15:0]           ld_row_cnt;

    wire is_ld_act   = (state == S_LOAD_ACT);
    wire is_ld_gam   = (state == S_LOAD_GAMMA);
    wire is_ld_out   = (state == S_LOAD_OUT);
    wire is_ld_cmd   = (state == S_LOAD_CMDS);

    // DMA_LOAD_ACT write signals
    logic               dma_act_we;
    logic [SRAM_AW-1:0] dma_act_waddr;
    logic [ACT_W-1:0]   dma_act_wdata;
    assign dma_act_we    = is_ld_act && rd_buf_valid && (ld_row_cnt < cmd_w1_lo);
    assign dma_act_waddr = cmd_act[SRAM_AW-1:0] + ld_row_cnt[SRAM_AW-1:0];
    if (ACT_PER_BEAT == 1) begin : g_la1
        assign dma_act_wdata = rd_buf_q[ACT_W-1:0];
    end else begin : g_lan
        assign dma_act_wdata = rd_buf_q[int'(act_sub_idx) * ACT_W +: ACT_W];
    end

    // DMA_LOAD_GAMMA write signals
    assign gam_we    = is_ld_gam && rd_buf_valid && (ld_row_cnt < cmd_w1_lo);
    assign gam_waddr = cmd_in1[GAMMA_AW-1:0] + ld_row_cnt[GAMMA_AW-1:0];
    if (GAM_PER_BEAT == 1) begin : g_lg1
        assign gam_wdata = rd_buf_q[GAM_W-1:0];
    end else begin : g_lgn
        assign gam_wdata = rd_buf_q[int'(gam_sub_idx) * GAM_W +: GAM_W];
    end

    // DMA_LOAD_OUT write signals (each 512b beat holds 8 int64 lanes -> truncated to low 48b)
    logic               dma_out_we;
    logic [SRAM_AW-1:0] dma_out_waddr;
    logic [OUT_W-1:0]   dma_out_wdata;

    if (N >= 8) begin : g_lo_wide
        // Assemble OUT_BEATS_PER_ROW beats of 8 x 64b into one 48*N-bit out_sram row
        wire out_last_sub = (int'(out_in_beat) == OUT_BEATS_PER_ROW - 1);
        assign dma_out_we    = is_ld_out && io_dma_valid && out_last_sub && (ld_row_cnt < cmd_w1_lo);
        assign dma_out_waddr = cmd_dst[SRAM_AW-1:0] + ld_row_cnt[SRAM_AW-1:0];
        always_comb begin
            dma_out_wdata = out_in_accum;
            for (int k = 0; k < 8; k++) begin
                dma_out_wdata[(int'(out_in_beat) * 8 + k) * 48 +: 48] = io_dma_data[64*k +: 48];
            end
        end
    end else begin : g_lo_narrow
        // N=4: 2 rows per 512b beat (each row = 4 x 64b = 256b)
        assign dma_out_we    = is_ld_out && rd_buf_valid && (ld_row_cnt < cmd_w1_lo);
        assign dma_out_waddr = cmd_dst[SRAM_AW-1:0] + ld_row_cnt[SRAM_AW-1:0];
        always_comb begin
            dma_out_wdata = '0;
            for (int k = 0; k < N; k++) begin
                dma_out_wdata[48*k +: 48] = rd_buf_q[(int'(out_in_beat[0]) * N + k) * 64 +: 48];
            end
        end
    end

    // CMD_LOAD_CMDS write signals (2 x 256-bit descriptors per 512-bit HBM beat)
    assign cmd_we    = is_ld_cmd && rd_buf_valid && (ld_row_cnt < cmd_w1_lo);
    assign cmd_waddr = cmd_dst[CMD_AW-1:0] + ld_row_cnt[CMD_AW-1:0];
    assign cmd_wdata = cmd_sub_idx ? rd_buf_q[511:256] : rd_buf_q[255:0];

    assign io_dma_ready = (is_ld_act && !rd_buf_valid) ||
                          (is_ld_gam && !rd_buf_valid) ||
                          (is_ld_cmd && !rd_buf_valid) ||
                          (is_ld_out && ((N >= 8) ? (ld_row_cnt < cmd_w1_lo) : !rd_buf_valid));

    wire ld_act_done = is_ld_act && ((cmd_w1_lo == 16'd0) || (dma_act_we && (ld_row_cnt == cmd_w1_lo - 16'd1)));
    wire ld_gam_done = is_ld_gam && ((cmd_w1_lo == 16'd0) || (gam_we     && (ld_row_cnt == cmd_w1_lo - 16'd1)));
    wire ld_out_done = is_ld_out && ((cmd_w1_lo == 16'd0) || (dma_out_we && (ld_row_cnt == cmd_w1_lo - 16'd1)));
    wire ld_cmd_done = is_ld_cmd && ((cmd_w1_lo == 16'd0) || (cmd_we     && (ld_row_cnt == cmd_w1_lo - 16'd1)));

    always_ff @(posedge ap_clk) begin
        if (!ap_rst_n || io_dma_start) begin
            rd_buf_valid <= 1'b0;
            rd_buf_q     <= 512'd0;
            act_sub_idx  <= '0;
            gam_sub_idx  <= '0;
            cmd_sub_idx  <= 1'b0;
            out_in_beat  <= '0;
            out_in_accum <= '0;
            ld_row_cnt   <= 16'd0;
        end else if (is_ld_act) begin
            if (!rd_buf_valid && io_dma_valid) begin
                rd_buf_valid <= 1'b1; rd_buf_q <= io_dma_data; act_sub_idx <= '0;
            end else if (rd_buf_valid) begin
                if (ld_row_cnt < cmd_w1_lo) begin
                    ld_row_cnt <= ld_row_cnt + 16'd1;
                    if ((int'(act_sub_idx) == ACT_PER_BEAT - 1) || (ld_row_cnt == cmd_w1_lo - 16'd1))
                        rd_buf_valid <= 1'b0;
                    else
                        act_sub_idx <= act_sub_idx + 1'b1;
                end else rd_buf_valid <= 1'b0;
            end
        end else if (is_ld_gam) begin
            if (!rd_buf_valid && io_dma_valid) begin
                rd_buf_valid <= 1'b1; rd_buf_q <= io_dma_data; gam_sub_idx <= '0;
            end else if (rd_buf_valid) begin
                if (ld_row_cnt < cmd_w1_lo) begin
                    ld_row_cnt <= ld_row_cnt + 16'd1;
                    if ((int'(gam_sub_idx) == GAM_PER_BEAT - 1) || (ld_row_cnt == cmd_w1_lo - 16'd1))
                        rd_buf_valid <= 1'b0;
                    else
                        gam_sub_idx <= gam_sub_idx + 1'b1;
                end else rd_buf_valid <= 1'b0;
            end
        end else if (is_ld_cmd) begin
            if (!rd_buf_valid && io_dma_valid) begin
                rd_buf_valid <= 1'b1; rd_buf_q <= io_dma_data; cmd_sub_idx <= 1'b0;
            end else if (rd_buf_valid) begin
                if (ld_row_cnt < cmd_w1_lo) begin
                    ld_row_cnt <= ld_row_cnt + 16'd1;
                    if (cmd_sub_idx || (ld_row_cnt == cmd_w1_lo - 16'd1))
                        rd_buf_valid <= 1'b0;
                    else
                        cmd_sub_idx <= 1'b1;
                end else rd_buf_valid <= 1'b0;
            end
        end else if (is_ld_out) begin
            if (N >= 8) begin
                if (io_dma_valid && (ld_row_cnt < cmd_w1_lo)) begin
                    for (int k = 0; k < 8; k++)
                        out_in_accum[(int'(out_in_beat) * 8 + k) * 48 +: 48] <= io_dma_data[64*k +: 48];
                    if (int'(out_in_beat) == OUT_BEATS_PER_ROW - 1) begin
                        out_in_beat <= '0;
                        ld_row_cnt  <= ld_row_cnt + 16'd1;
                    end else begin
                        out_in_beat <= out_in_beat + 1'b1;
                    end
                end
            end else begin
                if (!rd_buf_valid && io_dma_valid) begin
                    rd_buf_valid <= 1'b1; rd_buf_q <= io_dma_data; out_in_beat <= '0;
                end else if (rd_buf_valid) begin
                    if (ld_row_cnt < cmd_w1_lo) begin
                        ld_row_cnt <= ld_row_cnt + 16'd1;
                        if ((int'(out_in_beat[0]) == OUT_ROWS_PER_BEAT - 1) || (ld_row_cnt == cmd_w1_lo - 16'd1))
                            rd_buf_valid <= 1'b0;
                        else
                            out_in_beat <= out_in_beat + 1'b1;
                    end else rd_buf_valid <= 1'b0;
                end
            end
        end
    end

    // =========================================================================
    // 4. I/O Write DMA (out_sram[in0_slot .. +entries-1] -> m_axi_io AW/W/B)
    // =========================================================================
    typedef enum logic [2:0] {
        STW_IDLE  = 3'd0,
        STW_AW    = 3'd1,
        STW_FETCH = 3'd2,
        STW_WAIT  = 3'd3,
        STW_SEND  = 3'd4,
        STW_BWAIT = 3'd5
    } stw_t;
    stw_t stw_state;

    logic        store_start;
    logic [63:0] stw_addr;
    logic [31:0] stw_beats_left;
    logic [7:0]  stw_burst_len, stw_beat_in_burst;
    logic [15:0] stw_row_idx;
    logic [OUT_BEAT_W-1:0] stw_sub_beat;
    logic        stw_aw_v, stw_w_v, stw_w_last;
    logic [511:0] stw_w_data;
    logic [OUT_W-1:0] stw_row_buf;
    logic        stw_has_row;
    logic [1:0]  stw_fetch_wait;

    wire [6:0] stw_to_4kb = 7'd64 - {1'b0, stw_addr[11:6]};
    wire [6:0] stw_rem64  = (stw_beats_left < 32'd64) ? stw_beats_left[6:0] : 7'd64;
    wire [6:0] stw_bl     = (stw_rem64 < stw_to_4kb) ? stw_rem64 : stw_to_4kb;

    assign m_axi_io_awvalid = stw_aw_v;
    assign m_axi_io_awaddr  = {stw_addr[63:6], 6'd0};
    assign m_axi_io_awlen   = stw_burst_len;
    assign m_axi_io_awsize  = 3'd6;
    assign m_axi_io_awburst = 2'b01;
    assign m_axi_io_wvalid  = stw_w_v;
    assign m_axi_io_wdata   = stw_w_data;
    assign m_axi_io_wstrb   = 64'hFFFF_FFFF_FFFF_FFFF;
    assign m_axi_io_wlast   = stw_w_last;
    assign m_axi_io_bready  = (stw_state == STW_BWAIT);

    wire [SRAM_AW-1:0] store_out_raddr = cmd_in0[SRAM_AW-1:0] + stw_row_idx[SRAM_AW-1:0];
    wire store_done = (state == S_STORE_OUT) && (stw_state == STW_IDLE) && !store_start;

    function automatic logic [511:0] pack_out_beat(
        input logic [OUT_W-1:0]      row_a,
        input logic [OUT_W-1:0]      row_b,
        input logic [OUT_BEAT_W-1:0] sub_b
    );
        logic [511:0] res;
        res = 512'd0;
        if (N >= 8) begin
            for (int k = 0; k < 8; k++) begin
                logic [47:0] v48;
                v48 = row_a[(int'(sub_b) * 8 + k) * 48 +: 48];
                res[64*k +: 64] = {{16{v48[47]}}, v48};
            end
        end else begin
            // N=4: pack row_a (low 4 int64) and row_b (high 4 int64)
            for (int k = 0; k < 4; k++) begin
                logic [47:0] va, vb;
                va = row_a[48*k +: 48];
                vb = row_b[48*k +: 48];
                res[64*k        +: 64] = {{16{va[47]}}, va};
                res[64*(k + 4)  +: 64] = {{16{vb[47]}}, vb};
            end
        end
        return res;
    endfunction

    always_ff @(posedge ap_clk) begin
        if (!ap_rst_n) begin
            stw_state <= STW_IDLE;
            stw_addr <= 64'd0; stw_beats_left <= 32'd0;
            stw_burst_len <= 8'd0; stw_beat_in_burst <= 8'd0;
            stw_row_idx <= 16'd0; stw_sub_beat <= '0;
            stw_aw_v <= 1'b0; stw_w_v <= 1'b0; stw_w_last <= 1'b0;
            stw_w_data <= 512'd0; stw_row_buf <= '0;
            stw_has_row <= 1'b0; stw_fetch_wait <= 2'd0;
        end else if (store_start) begin
            stw_addr          <= {io_addr_q[63:6], 6'd0};
            stw_beats_left    <= {16'd0, cmd_w1_hi};
            stw_row_idx       <= 16'd0;
            stw_sub_beat      <= '0;
            stw_aw_v          <= 1'b0;
            stw_w_v           <= 1'b0;
            stw_w_last        <= 1'b0;
            stw_has_row       <= 1'b0;
            stw_state         <= (cmd_w1_hi == 16'd0) ? STW_IDLE : STW_AW;
        end else begin
            case (stw_state)
                STW_IDLE: ;
                STW_AW: begin
                    if (!stw_aw_v) begin
                        stw_aw_v          <= 1'b1;
                        stw_burst_len     <= {1'b0, stw_bl} - 8'd1;
                        stw_beat_in_burst <= 8'd0;
                    end else if (m_axi_io_awready) begin
                        stw_aw_v       <= 1'b0;
                        stw_fetch_wait <= 2'd2;
                        stw_state      <= STW_FETCH;
                    end
                end
                STW_FETCH: begin
                    // Wait 2 cycles for out_sram OREG read
                    if (stw_fetch_wait != 2'd0) begin
                        stw_fetch_wait <= stw_fetch_wait - 2'd1;
                    end else begin
                        if (N >= 8) begin
                            stw_row_buf <= out_rdata_oreg;
                            stw_w_data  <= pack_out_beat(out_rdata_oreg, '0, stw_sub_beat);
                            stw_w_v     <= 1'b1;
                            stw_w_last  <= (stw_beat_in_burst == stw_burst_len);
                            stw_state   <= STW_SEND;
                        end else begin
                            // N=4: fetch 2 rows per 512b beat
                            if (!stw_has_row) begin
                                stw_row_buf    <= out_rdata_oreg;
                                stw_has_row    <= 1'b1;
                                stw_row_idx    <= stw_row_idx + 16'd1;
                                stw_fetch_wait <= 2'd2;
                            end else begin
                                stw_w_data  <= pack_out_beat(stw_row_buf,
                                                (stw_row_idx < cmd_w1_lo) ? out_rdata_oreg : '0, '0);
                                stw_has_row <= 1'b0;
                                stw_row_idx <= stw_row_idx + 16'd1;
                                stw_w_v     <= 1'b1;
                                stw_w_last  <= (stw_beat_in_burst == stw_burst_len);
                                stw_state   <= STW_SEND;
                            end
                        end
                    end
                end
                STW_SEND: begin
                    if (m_axi_io_wready) begin
                        stw_w_v <= 1'b0;
                        if (stw_w_last) begin
                            stw_w_last     <= 1'b0;
                            stw_addr       <= stw_addr + {50'd0, (stw_burst_len + 8'd1), 6'd0};
                            stw_beats_left <= stw_beats_left - {24'd0, (stw_burst_len + 8'd1)};
                            if (N >= 8) begin
                                if (int'(stw_sub_beat) == OUT_BEATS_PER_ROW - 1) begin
                                    stw_sub_beat <= '0;
                                    stw_row_idx  <= stw_row_idx + 16'd1;
                                end else begin
                                    stw_sub_beat <= stw_sub_beat + 1'b1;
                                end
                            end
                            stw_state <= STW_BWAIT;
                        end else begin
                            stw_beat_in_burst <= stw_beat_in_burst + 8'd1;
                            if (N >= 8) begin
                                if (int'(stw_sub_beat) == OUT_BEATS_PER_ROW - 1) begin
                                    stw_sub_beat   <= '0;
                                    stw_row_idx    <= stw_row_idx + 16'd1;
                                    stw_fetch_wait <= 2'd2;
                                    stw_state      <= STW_FETCH;
                                end else begin
                                    stw_sub_beat <= stw_sub_beat + 1'b1;
                                    stw_w_data   <= pack_out_beat(stw_row_buf, '0, stw_sub_beat + 1'b1);
                                    stw_w_v      <= 1'b1;
                                    stw_w_last   <= ((stw_beat_in_burst + 8'd1) == stw_burst_len);
                                end
                            end else begin
                                stw_fetch_wait <= 2'd2;
                                stw_state      <= STW_FETCH;
                            end
                        end
                    end
                end
                STW_BWAIT: begin
                    if (m_axi_io_bvalid) begin
                        stw_state <= (stw_beats_left == 32'd0) ? STW_IDLE : STW_AW;
                    end
                end
                default: stw_state <= STW_IDLE;
            endcase
        end
    end

    // =========================================================================
    // 5. MXU Engine + VPU Engine (sharing act_sram, out_sram, gamma_sram)
    // =========================================================================
    logic               mxu_start, mxu_busy, mxu_done;
    logic [31:0]        mxu_perf;
    logic [SRAM_AW-1:0] mxu_act_raddr, mxu_out_raddr, mxu_out_waddr;
    logic               mxu_out_we;
    logic [OUT_W-1:0]   mxu_out_wdata;

    mxu_engine #(
        .N          (N),
        .SRAM_DEPTH (SRAM_DEPTH),
        .USE_DSP    (USE_DSP)
    ) u_mxu (
        .clk             (ap_clk),
        .rst_n           (ap_rst_n),
        .cmd_start       (mxu_start),
        .cfg_mode_w8     (cmd_sub_op[0]),
        .cfg_w_addr      (w_addr_q),
        .cfg_T           (cmd_T),
        .cfg_k_tiles     (cmd_w1_lo),
        .cfg_m_tiles     (cmd_w1_hi),
        .cfg_g_tiles     (cmd_w2_lo),
        .cfg_w_beats     (cmd_w5),
        .cfg_act_base    (cmd_in0[SRAM_AW-1:0]),
        .cfg_out_base    (cmd_dst[SRAM_AW-1:0]),
        .busy            (mxu_busy),
        .done            (mxu_done),
        .perf_cycles     (mxu_perf),
        .act_raddr       (mxu_act_raddr),
        .act_rdata_q     (act_rdata_q),
        .out_raddr       (mxu_out_raddr),
        .out_rdata_oreg  (out_rdata_oreg),
        .out_we          (mxu_out_we),
        .out_waddr       (mxu_out_waddr),
        .out_wdata       (mxu_out_wdata),
        .m_axi_w_arvalid (m_axi_w_arvalid),
        .m_axi_w_arready (m_axi_w_arready),
        .m_axi_w_araddr  (m_axi_w_araddr),
        .m_axi_w_arlen   (m_axi_w_arlen),
        .m_axi_w_arsize  (m_axi_w_arsize),
        .m_axi_w_arburst (m_axi_w_arburst),
        .m_axi_w_rvalid  (m_axi_w_rvalid),
        .m_axi_w_rready  (m_axi_w_rready),
        .m_axi_w_rdata   (m_axi_w_rdata)
    );

    logic                vpu_start, vpu_busy, vpu_done;
    logic [31:0]         vpu_perf;
    logic [SRAM_AW-1:0]  vpu_out_raddr, vpu_out_waddr, vpu_act_waddr;
    logic                vpu_out_we, vpu_act_we;
    logic [OUT_W-1:0]    vpu_out_wdata;
    logic [ACT_W-1:0]    vpu_act_wdata;
    logic [GAMMA_AW-1:0] vpu_gam_raddr;
    logic [15:0]         vpu_tok_rdata;

    vpu_core #(
        .N           (N),
        .SRAM_DEPTH  (SRAM_DEPTH),
        .GAMMA_DEPTH (GAMMA_DEPTH),
        .MAX_TOKENS  (MAX_TOKENS)
    ) u_vpu (
        .clk                 (ap_clk),
        .rst_n               (ap_rst_n),
        .cmd_start           (vpu_start),
        .cfg_op              (cmd_sub_op[2:0]),
        .cfg_flags           (cmd_flags),
        .cfg_T               (cmd_T),
        .cfg_d_tiles         (cmd_w1_lo),
        .cfg_in0_base        (cmd_in0[SRAM_AW-1:0]),
        .cfg_in1_base        (cmd_in1[SRAM_AW-1:0]),
        .cfg_dst_base        (cmd_dst[SRAM_AW-1:0]),
        .cfg_act_base        (cmd_act[SRAM_AW-1:0]),
        .cfg_gam_base        (cmd_in1[GAMMA_AW-1:0]),
        .cfg_mul_q           (cmd_w2_lo),
        .cfg_rshift          (cmd_rshift),
        .cfg_aux             (cmd_w5[15:0]),
        .busy                (vpu_busy),
        .done                (vpu_done),
        .perf_cycles         (vpu_perf),
        .out_raddr           (vpu_out_raddr),
        .out_rdata           (out_rdata_oreg),
        .out_we              (vpu_out_we),
        .out_waddr           (vpu_out_waddr),
        .out_wdata           (vpu_out_wdata),
        .act_we              (vpu_act_we),
        .act_waddr           (vpu_act_waddr),
        .act_wdata           (vpu_act_wdata),
        .gam_raddr           (vpu_gam_raddr),
        .gam_rdata           (gam_rdata_oreg),
        .tok_amax_host_we    (1'b0),
        .tok_amax_host_addr  ('0),
        .tok_amax_host_wdata (16'd0),
        .tok_amax_host_rdata (vpu_tok_rdata)
    );
    wire _unused_eng = &{1'b0, mxu_busy, mxu_perf, vpu_busy, vpu_perf, vpu_tok_rdata, cmd_sub_op[3]};

    // Shared SRAM port muxes (mutually exclusive active engine per command in Lab 21)
    assign act_raddr = mxu_act_raddr;
    assign act_we    = (state == S_VPU) ? vpu_act_we    : dma_act_we;
    assign act_waddr = (state == S_VPU) ? vpu_act_waddr : dma_act_waddr;
    assign act_wdata = (state == S_VPU) ? vpu_act_wdata : dma_act_wdata;

    assign out_raddr = (state == S_VPU)       ? vpu_out_raddr   :
                       (state == S_STORE_OUT) ? store_out_raddr : mxu_out_raddr;
    assign out_we    = (state == S_VPU)      ? vpu_out_we    :
                       (state == S_MXU)      ? mxu_out_we    : dma_out_we;
    assign out_waddr = (state == S_VPU)      ? vpu_out_waddr :
                       (state == S_MXU)      ? mxu_out_waddr : dma_out_waddr;
    assign out_wdata = (state == S_VPU)      ? vpu_out_wdata :
                       (state == S_MXU)      ? mxu_out_wdata : dma_out_wdata;

    assign gam_raddr = vpu_gam_raddr;

    // =========================================================================
    // 6. Top Command Dispatcher + In-Order Command Buffer Sequencer FSM
    // =========================================================================
    logic              seq_active_q;
    logic [CMD_AW-1:0] seq_pc_q;
    logic [15:0]       seq_rem_q;
    logic [1:0]        seq_wait_q;
    logic [63:0]       seq_io_base_q, seq_w_base_q;

    assign cmd_raddr = seq_pc_q;

    always_ff @(posedge ap_clk) begin
        if (!ap_rst_n) begin
            state         <= S_IDLE;
            io_dma_start  <= 1'b0;
            store_start   <= 1'b0;
            mxu_start     <= 1'b0;
            vpu_start     <= 1'b0;
            perf_cyc_q    <= 32'd0;
            io_addr_q     <= 64'd0;
            w_addr_q      <= 64'd0;
            cw0_q         <= 32'd0;
            cw1_q         <= 32'd0;
            cw2_q         <= 32'd0;
            cw3_q         <= 32'd0;
            cw4_q         <= 32'd0;
            cw5_q         <= 32'd0;
            seq_active_q  <= 1'b0;
            seq_pc_q      <= '0;
            seq_rem_q     <= 16'd0;
            seq_wait_q    <= 2'd0;
            seq_io_base_q <= 64'd0;
            seq_w_base_q  <= 64'd0;
        end else begin
            io_dma_start <= 1'b0;
            store_start  <= 1'b0;
            mxu_start    <= 1'b0;
            vpu_start    <= 1'b0;

            if (state != S_IDLE && state != S_FINISH)
                perf_cyc_q <= perf_cyc_q + 32'd1;

            case (state)
                S_IDLE: begin
                    if (ap_start_q) begin
                        perf_cyc_q <= 32'd0;
                        if (host_cw0_q[3:0] == CMD_RUN_SEQ) begin
                            seq_io_base_q <= host_io_addr_q;
                            seq_w_base_q  <= host_w_addr_q;
                            seq_pc_q      <= host_cw3_q[CMD_AW-1:0];
                            seq_rem_q     <= host_cw1_q[15:0];
                            if (host_cw1_q[15:0] == 16'd0) begin
                                seq_active_q <= 1'b0;
                                state        <= S_FINISH;
                            end else begin
                                seq_active_q <= 1'b1;
                                seq_wait_q   <= 2'd2;
                                state        <= S_SEQ_FETCH;
                            end
                        end else begin
                            seq_active_q <= 1'b0;
                            io_addr_q    <= host_io_addr_q;
                            w_addr_q     <= host_w_addr_q;
                            cw0_q        <= host_cw0_q;
                            cw1_q        <= host_cw1_q;
                            cw2_q        <= host_cw2_q;
                            cw3_q        <= host_cw3_q;
                            cw4_q        <= host_cw4_q;
                            cw5_q        <= host_cw5_q;
                            state        <= S_DISPATCH;
                        end
                    end
                end

                S_SEQ_FETCH: begin
                    // 2-cycle BRAM OREG read latency for cmd_sram[seq_pc_q]
                    if (seq_wait_q != 2'd0) begin
                        seq_wait_q <= seq_wait_q - 2'd1;
                    end else begin
                        cw0_q     <= cmd_rdata_oreg[31:0];
                        cw1_q     <= cmd_rdata_oreg[63:32];
                        cw2_q     <= cmd_rdata_oreg[95:64];
                        cw3_q     <= cmd_rdata_oreg[127:96];
                        cw4_q     <= cmd_rdata_oreg[159:128];
                        cw5_q     <= cmd_rdata_oreg[191:160];
                        io_addr_q <= seq_io_base_q + {26'd0, cmd_rdata_oreg[223:192], 6'd0};
                        w_addr_q  <= seq_w_base_q  + {26'd0, cmd_rdata_oreg[255:224], 6'd0};
                        state     <= S_DISPATCH;
                    end
                end

                S_DISPATCH: begin
                    case (cmd_type)
                        CMD_DMA_LOAD_OUT: begin
                            io_dma_start <= 1'b1;
                            state        <= S_LOAD_OUT;
                        end
                        CMD_DMA_LOAD_GAMMA: begin
                            io_dma_start <= 1'b1;
                            state        <= S_LOAD_GAMMA;
                        end
                        CMD_DMA_LOAD_ACT: begin
                            io_dma_start <= 1'b1;
                            state        <= S_LOAD_ACT;
                        end
                        CMD_LOAD_CMDS: begin
                            io_dma_start <= 1'b1;
                            state        <= S_LOAD_CMDS;
                        end
                        CMD_DMA_STORE_OUT: begin
                            store_start <= 1'b1;
                            state       <= S_STORE_OUT;
                        end
                        CMD_MXU_GEMM: begin
                            mxu_start <= 1'b1;
                            state     <= S_MXU;
                        end
                        CMD_VPU_OP: begin
                            vpu_start <= 1'b1;
                            state     <= S_VPU;
                        end
                        CMD_NOP: state <= S_STEP_DONE;
                        default: state <= S_STEP_DONE;
                    endcase
                end

                S_LOAD_OUT:   if (ld_out_done) state <= S_STEP_DONE;
                S_LOAD_GAMMA: if (ld_gam_done) state <= S_STEP_DONE;
                S_LOAD_ACT:   if (ld_act_done) state <= S_STEP_DONE;
                S_LOAD_CMDS:  if (ld_cmd_done) state <= S_STEP_DONE;
                S_STORE_OUT:  if (store_done)  state <= S_STEP_DONE;
                S_MXU:        if (mxu_done)    state <= S_STEP_DONE;
                S_VPU:        if (vpu_done)    state <= S_STEP_DONE;

                S_STEP_DONE: begin
                    if (seq_active_q && (seq_rem_q > 16'd1)) begin
                        seq_pc_q   <= seq_pc_q + CMD_AW'(1);
                        seq_rem_q  <= seq_rem_q - 16'd1;
                        seq_wait_q <= 2'd2;
                        state      <= S_SEQ_FETCH;
                    end else begin
                        seq_active_q <= 1'b0;
                        state        <= S_FINISH;
                    end
                end

                S_FINISH: state <= S_IDLE;
                default:  state <= S_IDLE;
            endcase
        end
    end
endmodule
