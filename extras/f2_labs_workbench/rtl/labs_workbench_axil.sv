// Multi-lab AXI4-Lite workbench for AWS EC2 F2: instantiates the unmodified RTL modules from
// Labs 0, 1, 2, and 4 behind one 32-bit AXI4-Lite slave (the F2 shell's OCL / PCIe BAR0 port).
//
// Register map (byte offsets; all registers 32-bit):
//   0x000 ID             RO  0x4C414253 ("LABS")
//   0x004 CAPS           RO  0x00100820 ({0, LAB4_P=16, LAB2_P=8, LAB0_W=32})
//   0x008 SCRATCH        RW  32-bit scratchpad
//
//   Lab 0 (counter.sv: WIDTH=32 free-run/step + WIDTH=8 wrap counter):
//   0x100 LAB0_CTRL      RW  W: bit0=en, bit1=step(1-cyc), bit2=clr(1-cyc)
//                            R: {30'b0, wrap32_sticky, en}
//   0x104 LAB0_COUNT32   RO  u_cnt32.count
//   0x108 LAB0_COUNT8    RO  {23'b0, wrap8_sticky, u_cnt8.count}
//   0x10C LAB0_WRAP8_CNT RO  32-bit count of u_cnt8.wrap pulses
//
//   Lab 1 (mac_int8.sv):
//   0x200 LAB1_PUSH      WO  {15'b0, clear(bit16), b[7:0](15:8), a[7:0](7:0)} -> 1-cyc in_valid
//   0x204 LAB1_ACC       RO  u_mac.acc (signed int32)
//   0x208 LAB1_RST       WO  bit0=1 -> 1-cyc reset of u_mac
//
//   Lab 2 (dot_stream.sv, P=8):
//   0x300 LAB2_A0        RW  in_a[31:0]
//   0x304 LAB2_A1        RW  in_a[63:32]
//   0x308 LAB2_B0        RW  in_b[31:0]
//   0x30C LAB2_B1        RW  in_b[63:32]
//   0x310 LAB2_PUSH      WO  bit0=in_last (queues 1 beat when bit1==0); bit1=1 -> 1-cyc reset
//   0x314 LAB2_STATUS    RO  {30'b0, out_valid, in_ready}
//   0x318 LAB2_OUT       RO  out_data (signed int32); reading asserts out_ready and pops result
//
//   Lab 4 (silu_lut.sv + silu_bank.sv, P=16):
//   0x400 LAB4_SINGLE_X  WO  bits[7:0]=x_q (Q3.4 int8); pulses single in_valid, clears done[0]
//   0x404 LAB4_SINGLE_Y  RO  sign-extended 16-bit Q7.8 result
//   0x408 LAB4_STATUS    RO  {30'b0, bank_done, single_done}
//   0x410 LAB4_BANK_X0   RW  x_bus[31:0]
//   0x414 LAB4_BANK_X1   RW  x_bus[63:32]
//   0x418 LAB4_BANK_X2   RW  x_bus[95:64]
//   0x41C LAB4_BANK_X3   WO  x_bus[127:96]; commits bank in_valid, clears done[1]
//   0x420..0x43C LAB4_BANK_Y0..Y7 RO  bank_y[32*i +: 32] (lane 2i in [15:0], lane 2i+1 in [31:16])
module labs_workbench_axil #(
    parameter ROM_FILE = "silu_rom.hex"
) (
    input  logic        clk,
    input  logic        rst,
    // AXI4-Lite slave (wstrb ignored: host always writes full 32-bit words)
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
    // ================================================================== AXI4-Lite write channel
    // AW and W may arrive in either order or together; latch each, act when both are present.
    logic        aw_got, w_got, wr_fire;
    logic [11:0] aw_addr_q;
    logic [31:0] w_data_q;
    assign s_axil_awready = !aw_got && !s_axil_bvalid;
    assign s_axil_wready  = !w_got  && !s_axil_bvalid;
    assign s_axil_bresp   = 2'b00;
    assign wr_fire        = aw_got && w_got;

    always_ff @(posedge clk) begin
        if (rst) begin
            aw_got        <= 1'b0;
            w_got         <= 1'b0;
            s_axil_bvalid <= 1'b0;
        end else begin
            if (s_axil_awvalid && s_axil_awready) begin
                aw_got    <= 1'b1;
                aw_addr_q <= s_axil_awaddr[11:0];
            end
            if (s_axil_wvalid && s_axil_wready) begin
                w_got    <= 1'b1;
                w_data_q <= s_axil_wdata;
            end
            if (wr_fire) begin
                aw_got        <= 1'b0;
                w_got         <= 1'b0;
                s_axil_bvalid <= 1'b1;
            end
            if (s_axil_bvalid && s_axil_bready) begin
                s_axil_bvalid <= 1'b0;
            end
        end
    end

    // ================================================================== read channel pre-declare
    logic        rd_pending;
    logic [11:0] ar_addr_q;
    logic        lab2_out_pop;
    assign s_axil_arready = !rd_pending && !s_axil_rvalid;
    assign s_axil_rresp   = 2'b00;
    assign lab2_out_pop   = rd_pending && (ar_addr_q == 12'h318);

    // ================================================================== control registers
    logic [31:0] scratch;

    // Lab 0
    logic        lab0_en, lab0_step, lab0_clr;
    logic        lab0_wrap32_sticky, lab0_wrap8_sticky;
    logic [31:0] lab0_wrap8_cnt;

    // Lab 1
    logic              lab1_valid, lab1_clear, lab1_clr_rst;
    logic signed [7:0] lab1_a, lab1_b;

    // Lab 2
    logic [63:0] lab2_in_a, lab2_in_b;
    logic        lab2_in_valid, lab2_in_ready, lab2_in_last, lab2_clr_rst;
    logic        lab2_out_valid;
    logic signed [31:0] lab2_out_data;

    // Lab 4
    logic              lab4_single_in_valid, lab4_single_out_valid, lab4_single_done;
    logic signed [7:0] lab4_single_x;
    logic signed [15:0] lab4_single_out_y, lab4_single_y_q;

    logic         lab4_bank_in_valid, lab4_bank_out_valid, lab4_bank_done;
    logic [127:0] lab4_bank_x;
    logic [255:0] lab4_bank_out_y, lab4_bank_y_q;

    // Lab 0 outputs
    logic [31:0] lab0_count32;
    logic [7:0]  lab0_count8;
    logic        lab0_wrap32, lab0_wrap8;

    // Lab 1 output
    logic signed [31:0] lab1_acc;

    always_ff @(posedge clk) begin
        // one-cycle pulses default low
        lab0_step            <= 1'b0;
        lab0_clr             <= 1'b0;
        lab1_valid           <= 1'b0;
        lab1_clr_rst         <= 1'b0;
        lab2_clr_rst         <= 1'b0;
        lab4_single_in_valid <= 1'b0;
        lab4_bank_in_valid   <= 1'b0;

        if (rst) begin
            scratch            <= 32'd0;
            lab0_en            <= 1'b0;
            lab0_wrap32_sticky <= 1'b0;
            lab0_wrap8_sticky  <= 1'b0;
            lab0_wrap8_cnt     <= 32'd0;
            lab1_clear         <= 1'b0;
            lab1_a             <= 8'sd0;
            lab1_b             <= 8'sd0;
            lab2_in_a          <= 64'd0;
            lab2_in_b          <= 64'd0;
            lab2_in_valid      <= 1'b0;
            lab2_in_last       <= 1'b0;
            lab4_single_x      <= 8'sd0;
            lab4_single_y_q    <= 16'sd0;
            lab4_single_done   <= 1'b0;
            lab4_bank_x        <= 128'd0;
            lab4_bank_y_q      <= 256'd0;
            lab4_bank_done     <= 1'b0;
        end else begin
            // Lab 0 wrap tracking
            if (lab0_clr) begin
                lab0_wrap32_sticky <= 1'b0;
                lab0_wrap8_sticky  <= 1'b0;
                lab0_wrap8_cnt     <= 32'd0;
            end else begin
                if (lab0_wrap32) lab0_wrap32_sticky <= 1'b1;
                if (lab0_wrap8) begin
                    lab0_wrap8_sticky <= 1'b1;
                    lab0_wrap8_cnt    <= lab0_wrap8_cnt + 32'd1;
                end
            end

            // Lab 2 stream handshake completion
            if (lab2_in_valid && lab2_in_ready) begin
                lab2_in_valid <= 1'b0;
            end

            // Lab 4 capture results 1 cycle after in_valid
            if (lab4_single_out_valid) begin
                lab4_single_y_q  <= lab4_single_out_y;
                lab4_single_done <= 1'b1;
            end
            if (lab4_bank_out_valid) begin
                lab4_bank_y_q  <= lab4_bank_out_y;
                lab4_bank_done <= 1'b1;
            end

            // Register writes
            if (wr_fire) begin
                case (aw_addr_q)
                    12'h008: scratch <= w_data_q;

                    // Lab 0
                    12'h100: begin
                        lab0_en   <= w_data_q[0];
                        lab0_step <= w_data_q[1];
                        lab0_clr  <= w_data_q[2];
                    end

                    // Lab 1
                    12'h200: begin
                        lab1_a     <= $signed(w_data_q[7:0]);
                        lab1_b     <= $signed(w_data_q[15:8]);
                        lab1_clear <= w_data_q[16];
                        lab1_valid <= 1'b1;
                    end
                    12'h208: lab1_clr_rst <= w_data_q[0];

                    // Lab 2
                    12'h300: lab2_in_a[31:0]  <= w_data_q;
                    12'h304: lab2_in_a[63:32] <= w_data_q;
                    12'h308: lab2_in_b[31:0]  <= w_data_q;
                    12'h30C: lab2_in_b[63:32] <= w_data_q;
                    12'h310: begin
                        if (w_data_q[1]) begin
                            lab2_clr_rst  <= 1'b1;
                            lab2_in_valid <= 1'b0;
                        end else begin
                            lab2_in_last  <= w_data_q[0];
                            lab2_in_valid <= 1'b1;
                        end
                    end

                    // Lab 4
                    12'h400: begin
                        lab4_single_x        <= $signed(w_data_q[7:0]);
                        lab4_single_in_valid <= 1'b1;
                        lab4_single_done     <= 1'b0;
                    end
                    12'h410: lab4_bank_x[31:0]   <= w_data_q;
                    12'h414: lab4_bank_x[63:32]  <= w_data_q;
                    12'h418: lab4_bank_x[95:64]  <= w_data_q;
                    12'h41C: begin
                        lab4_bank_x[127:96] <= w_data_q;
                        lab4_bank_in_valid  <= 1'b1;
                        lab4_bank_done      <= 1'b0;
                    end
                    default: ;
                endcase
            end
        end
    end

    // ================================================================== lab instances (unmodified)
    // Lab 0: counters
    counter #(.WIDTH(32)) u_cnt32 (
        .clk   (clk),
        .rst   (rst || lab0_clr),
        .en    (lab0_en || lab0_step),
        .count (lab0_count32),
        .wrap  (lab0_wrap32)
    );

    counter #(.WIDTH(8)) u_cnt8 (
        .clk   (clk),
        .rst   (rst || lab0_clr),
        .en    (lab0_en || lab0_step),
        .count (lab0_count8),
        .wrap  (lab0_wrap8)
    );

    // Lab 1: signed INT8 MAC
    mac_int8 u_mac (
        .clk      (clk),
        .rst      (rst || lab1_clr_rst),
        .in_valid (lab1_valid),
        .clear    (lab1_clear),
        .a        (lab1_a),
        .b        (lab1_b),
        .acc      (lab1_acc)
    );

    // Lab 2: streaming 8-lane dot product with backpressure
    dot_stream #(.P(8)) u_dot (
        .clk       (clk),
        .rst       (rst || lab2_clr_rst),
        .in_valid  (lab2_in_valid),
        .in_ready  (lab2_in_ready),
        .in_a      (lab2_in_a),
        .in_b      (lab2_in_b),
        .in_last   (lab2_in_last),
        .out_valid (lab2_out_valid),
        .out_ready (lab2_out_pop),
        .out_data  (lab2_out_data)
    );

    // Lab 4: single SiLU LUT + 16-lane replicated SiLU bank
    silu_lut #(.ROM_FILE(ROM_FILE)) u_silu_single (
        .clk       (clk),
        .rst       (rst),
        .in_valid  (lab4_single_in_valid),
        .x_q       (lab4_single_x),
        .out_valid (lab4_single_out_valid),
        .y_q       (lab4_single_out_y)
    );

    silu_bank #(.P(16), .ROM_FILE(ROM_FILE)) u_silu_bank (
        .clk       (clk),
        .rst       (rst),
        .in_valid  (lab4_bank_in_valid),
        .x_bus     (lab4_bank_x),
        .out_valid (lab4_bank_out_valid),
        .y_bus     (lab4_bank_out_y)
    );

    // ================================================================== AXI4-Lite read channel
    always_ff @(posedge clk) begin
        if (rst) begin
            rd_pending    <= 1'b0;
            s_axil_rvalid <= 1'b0;
            s_axil_rdata  <= 32'd0;
            ar_addr_q     <= 12'd0;
        end else begin
            if (s_axil_arvalid && s_axil_arready) begin
                rd_pending <= 1'b1;
                ar_addr_q  <= s_axil_araddr[11:0];
            end
            if (rd_pending) begin
                rd_pending    <= 1'b0;
                s_axil_rvalid <= 1'b1;
                case (ar_addr_q)
                    12'h000: s_axil_rdata <= 32'h4C41_4253; // "LABS"
                    12'h004: s_axil_rdata <= 32'h0010_0820; // {0, P_silu=16, P_dot=8, W_cnt=32}
                    12'h008: s_axil_rdata <= scratch;

                    12'h100: s_axil_rdata <= {30'b0, lab0_wrap32_sticky, lab0_en};
                    12'h104: s_axil_rdata <= lab0_count32;
                    12'h108: s_axil_rdata <= {23'b0, lab0_wrap8_sticky, lab0_count8};
                    12'h10C: s_axil_rdata <= lab0_wrap8_cnt;

                    12'h204: s_axil_rdata <= lab1_acc;

                    12'h300: s_axil_rdata <= lab2_in_a[31:0];
                    12'h304: s_axil_rdata <= lab2_in_a[63:32];
                    12'h308: s_axil_rdata <= lab2_in_b[31:0];
                    12'h30C: s_axil_rdata <= lab2_in_b[63:32];
                    12'h314: s_axil_rdata <= {30'b0, lab2_out_valid, lab2_in_ready};
                    12'h318: s_axil_rdata <= lab2_out_data;

                    12'h404: s_axil_rdata <= {{16{lab4_single_y_q[15]}}, lab4_single_y_q};
                    12'h408: s_axil_rdata <= {30'b0, lab4_bank_done, lab4_single_done};
                    12'h410: s_axil_rdata <= lab4_bank_x[31:0];
                    12'h414: s_axil_rdata <= lab4_bank_x[63:32];
                    12'h418: s_axil_rdata <= lab4_bank_x[95:64];
                    12'h420: s_axil_rdata <= lab4_bank_y_q[31:0];
                    12'h424: s_axil_rdata <= lab4_bank_y_q[63:32];
                    12'h428: s_axil_rdata <= lab4_bank_y_q[95:64];
                    12'h42C: s_axil_rdata <= lab4_bank_y_q[127:96];
                    12'h430: s_axil_rdata <= lab4_bank_y_q[159:128];
                    12'h434: s_axil_rdata <= lab4_bank_y_q[191:160];
                    12'h438: s_axil_rdata <= lab4_bank_y_q[223:192];
                    12'h43C: s_axil_rdata <= lab4_bank_y_q[255:224];
                    default: s_axil_rdata <= 32'd0;
                endcase
            end
            if (s_axil_rvalid && s_axil_rready) begin
                s_axil_rvalid <= 1'b0;
            end
        end
    end

    // wstrb and upper address bits are unused by design; silence lint warnings explicitly
    logic unused_ok;
    assign unused_ok = ^{s_axil_wstrb, s_axil_awaddr[31:12], s_axil_araddr[31:12]};
endmodule
