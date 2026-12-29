// Lab 9: Reusable 512-bit Aligned AXI4 Read DMA (memory -> valid/ready stream).
//
// Issues strictly full-width 64-byte-aligned INCR bursts (ARSIZE=3'd6, ARADDR[5:0]==0,
// SUPPORTS_NARROW_BURST=0 safe) clamped to 4 KB boundaries (max 64 beats = 4,096 bytes/burst).
// Uses credit-based reservation (fifo_reserved = stored + in-flight beats) into an internal
// FIFO so multiple bursts stay in flight simultaneously to hide HBM latency with zero deadlock.
module axi_rd_dma_512 #(
    parameter int FIFO_DEPTH = 128,   // power of two (>= 64; 128 = two full 4 KB bursts in flight)
    parameter int MAX_BURST  = 64     // max beats per AXI4 INCR burst (64 x 64 B = 4,096 B)
) (
    input  logic         clk,
    input  logic         rst_n,
    // Command interface
    input  logic         start,
    input  logic [63:0]  base_addr,   // 64-byte aligned start address
    input  logic [31:0]  num_beats,   // total 512-bit beats to read
    output logic         busy,
    // Output stream (512-bit valid/ready)
    output logic         out_valid,
    input  logic         out_ready,
    output logic [511:0] out_data,
    // AXI4 Read Master channels (AR + R)
    output logic         m_axi_arvalid,
    input  logic         m_axi_arready,
    output logic [63:0]  m_axi_araddr,
    output logic [7:0]   m_axi_arlen,
    output logic [2:0]   m_axi_arsize,
    output logic [1:0]   m_axi_arburst,
    input  logic         m_axi_rvalid,
    output logic         m_axi_rready,
    input  logic [511:0] m_axi_rdata
);
    localparam int FW = $clog2(FIFO_DEPTH);
    wire _unused_base = &{1'b0, base_addr[5:0]};
    wire _unused_addr_lo = &{1'b0, base_addr[5:0]};

    // 512-bit data FIFO (inferred as BRAM/URAM when depth >= 64)
    logic [511:0]  fifo_mem [FIFO_DEPTH];
    logic [FW-1:0] wr_ptr, rd_ptr;
    logic [FW:0]   fifo_count;     // beats currently stored
    logic [FW:0]   fifo_reserved;  // stored + requested-on-AR beats

    logic        running;
    logic [63:0] ar_addr;
    logic [31:0] ar_left;
    logic [31:0] r_left;
    logic        ar_valid_q;
    logic [7:0]  ar_len_q;
    logic [6:0]  ar_beats_q;       // ar_len_q + 1 (1..64)

    // Beats remaining before the next 4 KB (0x1000) boundary at 64 bytes/beat
    wire [6:0] beats_to_4kb = 7'd64 - {1'b0, ar_addr[11:6]};
    wire [6:0] rem_cap      = (ar_left < 32'(MAX_BURST)) ? ar_left[6:0] : 7'(MAX_BURST);
    wire [6:0] bl_next      = (rem_cap < beats_to_4kb) ? rem_cap : beats_to_4kb;

    wire [FW:0] fifo_free = FIFO_DEPTH[FW:0] - fifo_reserved;
    wire        has_room  = (32'(fifo_free) >= 32'(bl_next));

    wire ar_fire = m_axi_arvalid && m_axi_arready;
    wire r_fire  = running && m_axi_rvalid && m_axi_rready;
    wire pop     = out_valid && out_ready;

    assign m_axi_arvalid = ar_valid_q;
    assign m_axi_araddr  = {ar_addr[63:6], 6'd0};
    assign m_axi_arlen   = ar_len_q;
    assign m_axi_arsize  = 3'd6;   // 64 bytes/beat
    assign m_axi_arburst = 2'b01;  // INCR
    assign m_axi_rready  = running; // credit reservation guarantees room in fifo_mem

    assign out_valid = (fifo_count != '0);
    assign out_data  = fifo_mem[rd_ptr];
    assign busy      = running || (fifo_count != '0);

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            running       <= 1'b0;
            ar_addr       <= 64'd0;
            ar_left       <= 32'd0;
            r_left        <= 32'd0;
            ar_valid_q    <= 1'b0;
            ar_len_q      <= 8'd0;
            ar_beats_q    <= 7'd0;
            wr_ptr        <= '0;
            rd_ptr        <= '0;
            fifo_count    <= '0;
            fifo_reserved <= '0;
        end else begin
            if (start) begin
                running       <= (num_beats != 32'd0);
                ar_addr       <= {base_addr[63:6], 6'd0};
                ar_left       <= num_beats;
                r_left        <= num_beats;
                ar_valid_q    <= 1'b0;
                ar_len_q      <= 8'd0;
                ar_beats_q    <= 7'd0;
                wr_ptr        <= '0;
                rd_ptr        <= '0;
                fifo_count    <= '0;
                fifo_reserved <= '0;
            end else begin
                // AR burst launch
                if (running && !ar_valid_q && (ar_left != 32'd0) && has_room) begin
                    ar_valid_q <= 1'b1;
                    ar_len_q   <= {1'b0, bl_next} - 8'd1;
                    ar_beats_q <= bl_next;
                end else if (ar_fire) begin
                    ar_valid_q <= 1'b0;
                    ar_addr    <= ar_addr + {51'd0, ar_beats_q, 6'd0};
                    ar_left    <= ar_left - {25'd0, ar_beats_q};
                end

                // R beat capture into FIFO
                if (r_fire) begin
                    fifo_mem[wr_ptr] <= m_axi_rdata;
                    wr_ptr           <= wr_ptr + 1'b1;
                    r_left           <= r_left - 32'd1;
                    if (r_left == 32'd1) running <= 1'b0;
                end

                // FIFO read pointer
                if (pop) rd_ptr <= rd_ptr + 1'b1;

                // Track stored count and credit reservation
                fifo_count <= fifo_count
                            + (r_fire ? {{FW{1'b0}}, 1'b1} : '0)
                            - (pop    ? {{FW{1'b0}}, 1'b1} : '0);

                fifo_reserved <= fifo_reserved
                               + (ar_fire ? (FW + 1)'(ar_beats_q) : '0)
                               - (pop     ? (FW + 1)'(1)          : '0);
            end
        end
    end
endmodule
