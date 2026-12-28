// Lab 5: a host-driven GEMV coprocessor built around the Lab 3 W4A8 GEMV engine.
//
//            host (cocotb = the CPU + driver)
//              │ act writes        │ command (base, beats, rows, kb, gb) + start
//              ▼                   ▼
//   ┌───────────────────────────────────────────────────────────────────┐
//   │  act buffer ◄───┐       ┌─────────┐   weight beats   ┌──────────┐ │
//   │                 └──────►│  GEMV   │◄─────────────────│   DMA    │ │
//   │                         │ engine  │                  └────┬─────┘ │
//   │  result buffer ◄────────┤ (Lab 3) │                       │       │
//   │        │                └─────────┘              weight memory    │
//   │        │                                         ("HBM", preloaded│
//   │        ▼ rd_addr / rd_data                        by $readmemh)   │
//   └───────────────────────────────────────────────────────────────────┘
//
// This is the "whole-model decode engine" split from the first chat: all weights live in the
// accelerator's own memory. Per GEMV the host sends only an int8 activation vector and a
// 5-field command, and reads back one int48 per output row. In a real card the weight memory
// is HBM behind AXI (with latency and bursts), and the host link is PCIe DMA. Here they are
// idealised so the sim stays simple and fast.

module gemv_coprocessor #(
    parameter int    P          = 16,
    parameter int    MAX_K_BEATS     = 16,
    parameter int    WMEM_DEPTH = 8192,               // weight beats
    parameter int    OBUF_DEPTH = 512,                // max rows per GEMV
    parameter string WMEM_FILE  = "weights.hex"       // written by compile_model.py
) (
    input  logic                           clk,
    input  logic                           rst,
    // command interface: fields are sampled when `start` is high for one cycle
    input  logic                           start,
    input  logic [15:0]                    cmd_base,     // first beat address in weight memory
    input  logic [15:0]                    cmd_beats,    // number of beats = rows * K / P
    input  logic [15:0]                    cmd_rows,     // N
    input  logic [7:0]                     cmd_kb,       // K / P
    input  logic [7:0]                     cmd_gb,       // G / P
    output logic                           busy,
    output logic                           done,         // rises when a GEMV finishes, falls on start
    output logic [31:0]                    perf_cycles,  // cycles the last GEMV took (a perf counter)
    // activation buffer write port (straight through to the engine)
    input  logic                           act_we,
    input  logic [$clog2(MAX_K_BEATS)-1:0]      act_addr,
    input  logic [8*P-1:0]                 act_wdata,
    // result read port: registered, data appears one cycle after rd_addr
    input  logic [$clog2(OBUF_DEPTH)-1:0]  rd_addr,
    output logic signed [47:0]             rd_data
);
    localparam int BEAT_W = 16 + 4 * P;               // {scale[15:0], weights[4P-1:0]}

    //   fxl: 11111111  datapath
    // ------------------------------------------------------------------ weight memory ("HBM")
    logic [BEAT_W-1:0] wmem [WMEM_DEPTH];
    initial $readmemh(WMEM_FILE, wmem);

    // ------------------------------------------------------------------ DMA: stream beats to the engine
    logic [15:0] rd_ptr, beats_left, rows_left;
    logic [7:0]  kb_q, gb_q;
    logic        w_valid, w_ready;
    // fxl: current weight beat to stream to the engine. 16 bits scale; 4*P bits weights
    //      b/c we read it async, synthesized as LUT (not block RAM)
    logic [BEAT_W-1:0] beat;        

    // fxl: below, with params from host, the hw fetches weights autonomously. (hence DMA)
    assign w_valid = busy && (beats_left != 16'd0);
    assign beat    = wmem[rd_ptr[$clog2(WMEM_DEPTH)-1:0]]; // fxl: async read. 

    // ------------------------------------------------------------------ the Lab 3 engine. just call it
    logic               y_valid;
    logic signed [47:0] y_data;
    gemv_w4a8 #(.P(P), .MAX_K_BEATS(MAX_K_BEATS)) u_gemv (
        .clk, .rst,
        .clear     (start),
        .cfg_k_beats    (kb_q),
        .cfg_g_beats    (gb_q),
        .act_we, .act_addr, .act_wdata,
        .w_valid,
        .w_ready,
        .w_data    (beat[4*P-1:0]),
        .w_scale   (beat[BEAT_W-1:4*P]),
        .y_valid,
        .y_ready   (1'b1),                             // result buffer always has room
        .y_data
    );

    // ------------------------------------------------------------------ result buffer
    logic signed [47:0] obuf [OBUF_DEPTH];
    logic [15:0]        wr_ptr;
    always_ff @(posedge clk) begin
        if (y_valid) obuf[wr_ptr[$clog2(OBUF_DEPTH)-1:0]] <= y_data;
        rd_data <= obuf[rd_addr];
    end

    // fxl: 22222222 control (aka sequencer)
    // ------------------------------------------------------------------ control
    always_ff @(posedge clk) begin
        if (rst) begin
            busy        <= 1'b0;
            done        <= 1'b0;
            beats_left  <= '0;
            perf_cycles <= '0;
        end else if (start) begin      //   fxl: latch the cmd. 
            busy        <= 1'b1;
            done        <= 1'b0;
            rd_ptr      <= cmd_base;
            beats_left  <= cmd_beats;
            rows_left   <= cmd_rows;
            kb_q        <= cmd_kb;
            gb_q        <= cmd_gb;
            wr_ptr      <= '0;
            perf_cycles <= '0;
        end else if (busy) begin
            perf_cycles <= perf_cycles + 32'd1;
            if (w_valid && w_ready) begin       //   fxl: drive the fetch
                rd_ptr     <= rd_ptr + 16'd1;
                beats_left <= beats_left - 16'd1;
            end
            if (y_valid) begin          // fxl: track result completion
                wr_ptr    <= wr_ptr + 16'd1;
                rows_left <= rows_left - 16'd1;
                if (rows_left == 16'd1) begin           // that was the last row
                    busy <= 1'b0;
                    done <= 1'b1;
                end
            end
        end
    end
endmodule
