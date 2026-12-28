// Lab 9: the Lab 5 accelerator, made synthesizable and given a standard AXI4-Lite control port,
// so it can sit behind the AWS F2 shell's OCL interface (PCIe BAR0 on the host).
//
// Differences from Lab 5's gemv_coprocessor.sv:
//   * weights live in on-chip block RAM, written by the host through registers (Lab 5 preloaded
//     them with $readmemh, which only works in simulation)
//   * the DMA reads that RAM synchronously (1-cycle latency), as real BRAM/URAM requires
//   * every input and output goes through 32-bit registers on one AXI4-Lite slave
//
// Register map (byte offsets; all registers 32-bit; written values take effect immediately).
// Requires P = 16 (weights = 64 bits = 2 registers, activation word = 128 bits = 4 registers).
//   0x00 ID        RO  0x4C4C4D31 ("LLM1")
//   0x04 CTRL      WO  bit0 = 1: start a GEMV with the CMD_* values
//   0x08 STATUS    RO  bit0 busy, bit1 done (done stays 1 until the next start)
//   0x0C PERF      RO  clock cycles taken by the last GEMV
//   0x10 CMD_BASE  RW  first weight beat         0x14 CMD_BEATS RW  number of beats (= rows*K/P)
//   0x18 CMD_ROWS  RW  output rows               0x1C CMD_KB    RW  K/P     0x20 CMD_GB  RW  G/P
//   0x24 CFG       RO  {log2 OBUF_DEPTH, log2 WMEM_DEPTH, MAX_K_BEATS, P} (one byte each)
//   0x30 W_ADDR    RW  weight write pointer      0x34 W_D0 RW weights[31:0]   0x38 W_D1 RW weights[63:32]
//   0x3C W_D2      WO  scale[15:0]: COMMITS {scale, W_D1, W_D0} to weight memory[W_ADDR], W_ADDR++
//   0x40 A_ADDR    RW  activation write pointer  0x44/48/4C A_D0..A_D2 RW
//   0x50 A_D3      WO  COMMITS {A_D3, A_D2, A_D1, A_D0} to activation buffer[A_ADDR], A_ADDR++
//   0x60 R_ADDR    RW  result read pointer
//   0x64 R_LO      RO  result[R_ADDR][31:0]
//   0x68 R_HI      RO  result[R_ADDR][47:32], sign-extended; reading R_HI ADVANCES R_ADDR
module llm_accel_axil #(
    parameter int P          = 16,
    parameter int MAX_K_BEATS     = 16,
    parameter int WMEM_DEPTH = 8192,
    parameter int OBUF_DEPTH = 512
) (
    input  logic        clk,
    input  logic        rst,
    // AXI4-Lite slave (wstrb ignored: the host always writes full 32-bit words)
    input  logic [31:0] s_axil_awaddr,
    input  logic        s_axil_awvalid,
    output logic        s_axil_awready,
    input  logic [31:0] s_axil_wdata,
    input  logic [3:0]  s_axil_wstrb,
    input  logic        s_axil_wvalid,
    output logic        s_axil_wready,
    output logic [1:0]  s_axil_bresp,
    output logic        s_axil_bvalid,
    input  logic        s_axil_bready,
    input  logic [31:0] s_axil_araddr,
    input  logic        s_axil_arvalid,
    output logic        s_axil_arready,
    output logic [31:0] s_axil_rdata,
    output logic [1:0]  s_axil_rresp,
    output logic        s_axil_rvalid,
    input  logic        s_axil_rready
);
    localparam int BEAT_W = 16 + 4 * P;
    localparam int WAW    = $clog2(WMEM_DEPTH);
    localparam int OAW    = $clog2(OBUF_DEPTH);
    localparam int KAW    = $clog2(MAX_K_BEATS);

    // ================================================================== AXI4-Lite write channel
    // AW and W may arrive in either order or together; latch each, act when both are present.
    logic        aw_got, w_got, wr_fire;
    logic [11:0] aw_addr_q;
    logic [31:0] w_data_q;
    assign s_axil_awready = !aw_got && !s_axil_bvalid;
    assign s_axil_wready  = !w_got  && !s_axil_bvalid;
    assign s_axil_bresp   = 2'b00;                   // OKAY
    assign wr_fire        = aw_got && w_got;

    always_ff @(posedge clk) begin
        if (rst) begin
            aw_got <= 1'b0; w_got <= 1'b0; s_axil_bvalid <= 1'b0;
        end else begin
            if (s_axil_awvalid && s_axil_awready) begin aw_got <= 1'b1; aw_addr_q <= s_axil_awaddr[11:0]; end
            if (s_axil_wvalid  && s_axil_wready)  begin w_got  <= 1'b1; w_data_q  <= s_axil_wdata;        end
            if (wr_fire) begin aw_got <= 1'b0; w_got <= 1'b0; s_axil_bvalid <= 1'b1; end
            if (s_axil_bvalid && s_axil_bready) s_axil_bvalid <= 1'b0;
        end
    end

    // ================================================================== registers
    logic             start;                          // one-cycle pulse
    logic [15:0]      cmd_base, cmd_beats, cmd_rows;
    logic [7:0]       cmd_kb, cmd_gb;
    logic [WAW-1:0]   w_addr;
    logic [31:0]      w_d0, w_d1;
    logic [KAW-1:0]   a_addr;
    logic [31:0]      a_d0, a_d1, a_d2;
    logic [OAW-1:0]   r_addr;
    logic             wm_we;
    logic [WAW-1:0]   wm_waddr;
    logic [BEAT_W-1:0] wm_wdata;
    logic             act_we;
    logic [KAW-1:0]   act_addr;
    logic [8*P-1:0]   act_wdata;
    logic             rd_hi_fire;                     // from the read channel: R_HI was read

    always_ff @(posedge clk) begin
        start  <= 1'b0;
        wm_we  <= 1'b0;
        act_we <= 1'b0;
        if (rst) begin
            cmd_base <= '0; cmd_beats <= '0; cmd_rows <= '0; cmd_kb <= 8'd1; cmd_gb <= 8'd1;
            w_addr <= '0; a_addr <= '0; r_addr <= '0;
        end else begin
            if (wr_fire) begin
                case (aw_addr_q)
                    12'h004: start     <= w_data_q[0];
                    12'h010: cmd_base  <= w_data_q[15:0];
                    12'h014: cmd_beats <= w_data_q[15:0];
                    12'h018: cmd_rows  <= w_data_q[15:0];
                    12'h01C: cmd_kb    <= w_data_q[7:0];
                    12'h020: cmd_gb    <= w_data_q[7:0];
                    12'h030: w_addr    <= w_data_q[WAW-1:0];
                    12'h034: w_d0      <= w_data_q;
                    12'h038: w_d1      <= w_data_q;
                    12'h03C: begin
                        wm_we    <= 1'b1;
                        wm_waddr <= w_addr;
                        wm_wdata <= {w_data_q[15:0], w_d1, w_d0};
                        w_addr   <= w_addr + 1'b1;
                    end
                    12'h040: a_addr    <= w_data_q[KAW-1:0];
                    12'h044: a_d0      <= w_data_q;
                    12'h048: a_d1      <= w_data_q;
                    12'h04C: a_d2      <= w_data_q;
                    12'h050: begin
                        act_we    <= 1'b1;
                        act_addr  <= a_addr;
                        act_wdata <= {w_data_q, a_d2, a_d1, a_d0};
                        a_addr    <= a_addr + 1'b1;
                    end
                    12'h060: r_addr    <= w_data_q[OAW-1:0];
                    default: ;
                endcase
            end
            if (rd_hi_fire) r_addr <= r_addr + 1'b1;
        end
    end

    // ================================================================== weight memory (block RAM)
    logic [BEAT_W-1:0] wmem [WMEM_DEPTH];
    always_ff @(posedge clk) begin
        if (wm_we) wmem[wm_waddr] <= wm_wdata;
    end

    // ================================================================== DMA + control
    // The BRAM output register *is* the stream's data register: it loads a new beat whenever the
    // current one has been taken (or there is none). That handles the 1-cycle read latency
    // without extra buffering.
    logic              busy, done;
    logic [31:0]       perf;
    logic [15:0]       rd_ptr, issue_left, rows_left;
    logic [OAW-1:0]    wr_ptr;
    logic [7:0]        kb_q, gb_q;
    logic              w_valid, w_ready, dma_load;
    logic [BEAT_W-1:0] beat_q;
    assign dma_load = !w_valid || w_ready;

    always_ff @(posedge clk) begin
        if (dma_load) beat_q <= wmem[rd_ptr[WAW-1:0]];  // registered read: infers block RAM
    end

    logic               y_valid;
    logic signed [47:0] y_data;

    always_ff @(posedge clk) begin
        if (rst) begin
            busy <= 1'b0; done <= 1'b0; w_valid <= 1'b0; issue_left <= '0; perf <= '0;
            rows_left <= '0; wr_ptr <= '0; rd_ptr <= '0; kb_q <= 8'd1; gb_q <= 8'd1;
        end else if (start) begin
            busy <= 1'b1; done <= 1'b0; w_valid <= 1'b0; perf <= '0;
            rd_ptr <= cmd_base; issue_left <= cmd_beats; rows_left <= cmd_rows; wr_ptr <= '0;
            kb_q <= cmd_kb; gb_q <= cmd_gb;
        end else begin
            if (busy) perf <= perf + 32'd1;
            if (dma_load) begin
                w_valid <= (issue_left != 16'd0);
                if (issue_left != 16'd0) begin
                    rd_ptr     <= rd_ptr + 16'd1;
                    issue_left <= issue_left - 16'd1;
                end
            end
            if (y_valid) begin
                wr_ptr    <= wr_ptr + 1'b1;
                rows_left <= rows_left - 16'd1;
                if (rows_left == 16'd1) begin busy <= 1'b0; done <= 1'b1; end
            end
        end
    end

    gemv_w4a8 #(.P(P), .MAX_K_BEATS(MAX_K_BEATS), .REG_PROD(1)) u_gemv (
        .clk, .rst,
        .clear     (start),
        .cfg_k_beats    (kb_q),
        .cfg_g_beats    (gb_q),
        .act_we, .act_addr, .act_wdata,
        .w_valid,
        .w_ready,
        .w_data    (beat_q[4*P-1:0]),
        .w_scale   (beat_q[BEAT_W-1:4*P]),
        .y_valid,
        .y_ready   (1'b1),
        .y_data
    );

    // ================================================================== result buffer (block RAM)
    logic [47:0] obuf [OBUF_DEPTH];
    logic [47:0] obuf_q;
    always_ff @(posedge clk) begin
        if (y_valid) obuf[wr_ptr] <= y_data;
        obuf_q <= obuf[r_addr];
    end

    // ================================================================== AXI4-Lite read channel
    logic        rd_pending;
    logic [11:0] ar_addr_q;
    assign s_axil_arready = !rd_pending && !s_axil_rvalid;
    assign s_axil_rresp   = 2'b00;
    assign rd_hi_fire     = rd_pending && (ar_addr_q == 12'h068);

    always_ff @(posedge clk) begin
        if (rst) begin
            rd_pending <= 1'b0; s_axil_rvalid <= 1'b0;
        end else begin
            if (s_axil_arvalid && s_axil_arready) begin rd_pending <= 1'b1; ar_addr_q <= s_axil_araddr[11:0]; end
            if (rd_pending) begin
                rd_pending    <= 1'b0;
                s_axil_rvalid <= 1'b1;
                case (ar_addr_q)
                    12'h000: s_axil_rdata <= 32'h4C4C_4D31;
                    12'h008: s_axil_rdata <= {30'b0, done, busy};
                    12'h00C: s_axil_rdata <= perf;
                    12'h010: s_axil_rdata <= {16'b0, cmd_base};
                    12'h014: s_axil_rdata <= {16'b0, cmd_beats};
                    12'h018: s_axil_rdata <= {16'b0, cmd_rows};
                    12'h01C: s_axil_rdata <= {24'b0, cmd_kb};
                    12'h020: s_axil_rdata <= {24'b0, cmd_gb};
                    12'h024: s_axil_rdata <= {8'(OAW), 8'(WAW), 8'(MAX_K_BEATS), 8'(P)};
                    12'h030: s_axil_rdata <= 32'(w_addr);
                    12'h034: s_axil_rdata <= w_d0;
                    12'h038: s_axil_rdata <= w_d1;
                    12'h040: s_axil_rdata <= 32'(a_addr);
                    12'h044: s_axil_rdata <= a_d0;
                    12'h048: s_axil_rdata <= a_d1;
                    12'h04C: s_axil_rdata <= a_d2;
                    12'h060: s_axil_rdata <= 32'(r_addr);
                    12'h064: s_axil_rdata <= obuf_q[31:0];
                    12'h068: s_axil_rdata <= {{16{obuf_q[47]}}, obuf_q[47:32]};
                    default: s_axil_rdata <= 32'h0;
                endcase
            end
            if (s_axil_rvalid && s_axil_rready) s_axil_rvalid <= 1'b0;
        end
    end

    // wstrb is accepted but unused; tell lint it's intentional
    logic unused_ok;
    assign unused_ok = ^{s_axil_wstrb, s_axil_awaddr[31:12], s_axil_araddr[31:12]};
endmodule
