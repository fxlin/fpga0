#include "gemv_hls.h"

// One loop iteration = one weight beat = one clock cycle (PIPELINE II=1).
// The loop over rows and beats-per-row is written as ONE flat loop with counters, exactly like
// the RTL's k_beat_cnt/g_beat_cnt. A nested loop would restart the pipeline at every row and lose a few
// cycles each time.
void gemv_w4a8_hls(hls::stream<beat_t>& w_in,
                   const act_word_t act[MAX_K_BEATS],
                   hls::stream<acc_t>& y_out,
                   ap_uint<16> rows, ap_uint<8> kb, ap_uint<8> gb) {
// HLS turns this function into an RTL module, so every argument must become a port. The
// INTERFACE pragmas pin down WHICH protocol each one becomes: the body describes the datapath,
// these lines describe the module boundary. (C simulation ignores them entirely -- that's why
// run_csim_gcc.sh can build this file with plain g++.) Each mode here recreates a port you
// built by hand earlier in the course:
//   axis       -> w_valid/w_ready/w_data of Labs 2-3; read() stalls, backpressure included
//   ap_memory  -> act_mem's RAM read port (addr/ce/q, 1-cycle synchronous read)
//   ap_none    -> cfg_k_beats/cfg_g_beats: bare wires, so the CALLER must hold them stable while running
//   ap_ctrl_hs -> Lab 5's start/busy/done control handshake, on the function "call" itself
// Lab 8 turns the same knob further: mode=m_axi makes an array port a burst-reading AXI4 master.
#pragma HLS INTERFACE mode=axis port=w_in             // AXI-Stream: TDATA/TVALID/TREADY
#pragma HLS INTERFACE mode=axis port=y_out
#pragma HLS INTERFACE mode=ap_memory port=act storage_type=ram_1p   // a RAM port: addr/ce/q
#pragma HLS INTERFACE mode=ap_none port=rows          // plain wires, held stable by the caller
#pragma HLS INTERFACE mode=ap_none port=kb
#pragma HLS INTERFACE mode=ap_none port=gb
#pragma HLS INTERFACE mode=ap_ctrl_hs port=return     // ap_start / ap_done / ap_idle handshake

    acc_t        acc  = 0;      // row accumulator          (RTL stage S5)
    ap_int<24>   psum = 0;      // group partial sum        (RTL stage S3)
    ap_uint<8>   b    = 0;      // beat index within the row
    ap_uint<8>   g    = 0;      // beat index within the group
    const int    total = rows * kb;

BEATS:
    for (int i = 0; i < total; i++) { // each beat ... 
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=4 max=4096
        beat_t     beat = w_in.read();     // fxl: read one beat of data ...
        act_word_t xw   = act[b];

        // fxl: below - this beat's MAC (quant)
        // P int4 x int8 products and their sum: UNROLL makes P multipliers + an adder tree
        ap_int<16> sum = 0;
    LANES:
        for (int p = 0; p < P; p++) {
#pragma HLS UNROLL
            ap_int<4> q = beat.range(4 * p + 3, 4 * p);       // quantized weights 
            ap_int<8> x = xw.range(8 * p + 7, 8 * p);         // activations....
            sum += q * x;
        }

        // fxl: below - stages S3 (group psum), S4 (scale multiply) and S5 (row accumulator).
        const bool glast = (g == gb - 1);   // beat is the last of its scale grp?
        const bool rlast = (b == kb - 1);   // beat is the last of its row?
        ap_int<24> ps    = psum + sum;
        if (glast) {
            ap_uint<16> scale = beat.range(16 + 4 * P - 1, 4 * P);
            acc_t a2 = acc + ps * ap_int<17>(scale);    // one multiply per group, not per weight
            psum = 0;
            if (rlast) { // row ends. emit the result... 
                y_out.write(a2);
                acc = 0;
            } else {
                acc = a2;
            }
        } else {
            psum = ps;
        }
        // fxl: advance beat indices (within row/group)
        g = glast ? ap_uint<8>(0) : ap_uint<8>(g + 1);
        b = rlast ? ap_uint<8>(0) : ap_uint<8>(b + 1);
    }
}
