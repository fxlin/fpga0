#include "gemv_w4a8_kernel.h"


// fxl: complete standalone hardware IP containing both the bus interfaces and the compute + DMA logic;
//      The only thing outside this file is the platform shell  (u50 vitis, or aws f2 wrapper)


// ---------------------------------------------------------------- process 1: activations -> BRAM
static void load_act(const mem_word_t* act, act_word_t buf[MAX_K_BEATS], int kb) {
LOAD_ACT:
    for (int i = 0; i < kb; i++) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=4 max=16
        buf[i] = act[i];
    }
}

// ---------------------------------------------------------------- process 2: weights from memory
// A pipelined loop reading consecutive addresses becomes AXI burst reads: this is the "DMA" that
// Lab 5's RTL wrote by hand. Burst length and outstanding requests are set on the interface.
//   fxl: called DMA, b/c the hw block autonomously generates addr and streams data in/out of memory 
static void read_weights(const mem_word_t* wmem, int base, int beats, hls::stream<beat_t>& w) {
READ_W:
    for (int i = 0; i < beats; i++) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=4 max=4096
        w.write(beat_t(wmem[base + i].range(16 + 4 * P - 1, 0)));
    }
}

// ---------------------------------------------------------------- process 3: the Lab 7 datapath
static void compute(hls::stream<beat_t>& w_in, const act_word_t act[MAX_K_BEATS],
                    hls::stream<acc_t>& y_out, int rows, int kb, int gb) {
    acc_t      acc  = 0;
    ap_int<24> psum = 0;
    int        b = 0, g = 0;
COMPUTE:
    for (int i = 0; i < rows * kb; i++) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=4 max=4096
        beat_t     beat = w_in.read();
        act_word_t xw   = act[b];
        ap_int<16> sum  = 0;
        for (int p = 0; p < P; p++) {
#pragma HLS UNROLL
            ap_int<4> q = beat.range(4 * p + 3, 4 * p);
            ap_int<8> x = xw.range(8 * p + 7, 8 * p);
            sum += q * x;
        }
        const bool glast = (g == gb - 1), rlast = (b == kb - 1);
        ap_int<24> ps = psum + sum;
        if (glast) {
            ap_uint<16> scale = beat.range(16 + 4 * P - 1, 4 * P);
            acc_t a2 = acc + ps * ap_int<17>(scale);
            psum = 0;
            if (rlast) { y_out.write(a2); acc = 0; } else { acc = a2; }
        } else {
            psum = ps;
        }
        g = glast ? 0 : g + 1;
        b = rlast ? 0 : b + 1;
    }
}

// ---------------------------------------------------------------- process 4: results -> memory
static void write_y(hls::stream<acc_t>& y_in, ap_uint<64>* y, int rows) {
WRITE_Y:
    for (int r = 0; r < rows; r++) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=1 max=512
        y[r] = ap_uint<64>(ap_int<64>(y_in.read()));   // sign-extend 48 -> 64 bits
    }
}

// ---------------------------------------------------------------- top level
void gemv_w4a8_kernel(const mem_word_t* wmem, const mem_word_t* act, ap_uint<64>* y,
                     int base, int beats, int rows, int kb, int gb) {
//  fxl below: bus interfaces, mode=m_axi becomes a reg, holding buffer's base addr in DRAM addr space                          
//        below: crates a 128bit axi4 master port. at link/wiring time, routes through AXI to a HBM channel
#pragma HLS INTERFACE mode=m_axi port=wmem bundle=gmem0 offset=slave depth=8192 max_read_burst_length=64 num_read_outstanding=16
#pragma HLS INTERFACE mode=m_axi port=act  bundle=gmem1 offset=slave depth=16
#pragma HLS INTERFACE mode=m_axi port=y    bundle=gmem1 offset=slave depth=512
//  below: every scalar with mode=s_axilite  ---> a reg in a small AIX-lite register file 
#pragma HLS INTERFACE mode=s_axilite port=base
#pragma HLS INTERFACE mode=s_axilite port=beats
#pragma HLS INTERFACE mode=s_axilite port=rows
#pragma HLS INTERFACE mode=s_axilite port=kb
#pragma HLS INTERFACE mode=s_axilite port=gb
#pragma HLS INTERFACE mode=s_axilite port=return

// DATAFLOW makes each call below its own free-running process (its own generated FSM with an
// ap_start/ap_done pair), all started by one kernel invocation and overlapping: weights are
// burst-read while earlier beats compute while earlier rows write back. The processes never
// reference each other; they synchronize ONLY through the channels between them. csynth derives
// the process graph type-blind, by def-use analysis over the region (load_act writes act_buf,
// compute reads it -> an edge); the channel's TYPE then picks the hardware and sync granularity:
//   hls::stream -> a real FIFO (depth below): blocking read/write = per-element valid/ready,
//                  Lab 2's backpressure generated from a pragma. depth=64 is elasticity, enough
//                  slack for read_weights to run ahead and ride out DRAM burst latency.
//   array       -> compute() re-reads act_buf[b] every row (random access), so no FIFO fits:
//                  it becomes a ping-pong channel (PIPO) = classic double buffering, a depth-2
//                  FIFO whose elements are whole buffers. Each load_act run commits one copy
//                  (its ap_done), each compute run consumes exactly one, paired strictly in
//                  order; the "swap" is the full/empty flags redirecting addresses, no data
//                  moves. Within one call, compute is held off until the buffer is complete
//                  (no half-valid RAM); the second copy pays off only ACROSS calls (N+1's
//                  load_act fills pong while N's compute reads ping), and only if starts may
//                  overlap (ap_ctrl_chain / queued starts, not a write-start-poll-done loop).
// Arrays also make csynth police canonical form: one producer process, one consumer, no process
// doing both -- violate it and csynth errors, or quietly serializes (watch the report latency).
// None of that control exists in this file: the per-process start/done wiring, act_buf's
// full/empty flags and the start-token FIFO are generated, visible only in build/.../syn/verilog.

// fxl: below, on chip DMA and compute data path, as parallel processes
#pragma HLS DATAFLOW
    act_word_t act_buf[MAX_K_BEATS];
    hls::stream<beat_t> w_stream("w_stream");       // fifo channel
    hls::stream<acc_t>  y_stream("y_stream");
#pragma HLS STREAM variable=w_stream depth=64
#pragma HLS STREAM variable=y_stream depth=64
    load_act(act, act_buf, kb);
    read_weights(wmem, base, beats, w_stream);
    compute(w_stream, act_buf, y_stream, rows, kb, gb);
    write_y(y_stream, y, rows);
}
