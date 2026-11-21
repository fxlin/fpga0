#include "gemv_hls.h"

// One loop iteration = one weight beat = one clock cycle (PIPELINE II=1).
// The loop over rows and beats-per-row is written as ONE flat loop with counters, exactly like
// the RTL's kb_cnt/gb_cnt. A nested loop would restart the pipeline at every row and lose a few
// cycles each time.
void gemv_w4a8_hls(hls::stream<beat_t>& w_in,
                   const act_word_t act[MAX_KB],
                   hls::stream<acc_t>& y_out,
                   ap_uint<16> rows, ap_uint<8> kb, ap_uint<8> gb) {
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
    for (int i = 0; i < total; i++) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=4 max=4096
        beat_t     beat = w_in.read();
        act_word_t xw   = act[b];

        // P int4 x int8 products and their sum: UNROLL makes P multipliers + an adder tree
        ap_int<16> sum = 0;
    LANES:
        for (int p = 0; p < P; p++) {
#pragma HLS UNROLL
            ap_int<4> q = beat.range(4 * p + 3, 4 * p);
            ap_int<8> x = xw.range(8 * p + 7, 8 * p);
            sum += q * x;
        }

        const bool glast = (g == gb - 1);
        const bool rlast = (b == kb - 1);
        ap_int<24> ps    = psum + sum;
        if (glast) {
            ap_uint<16> scale = beat.range(16 + 4 * P - 1, 4 * P);
            acc_t a2 = acc + ps * ap_int<17>(scale);    // one multiply per group, not per weight
            psum = 0;
            if (rlast) {
                y_out.write(a2);
                acc = 0;
            } else {
                acc = a2;
            }
        } else {
            psum = ps;
        }
        g = glast ? ap_uint<8>(0) : ap_uint<8>(g + 1);
        b = rlast ? ap_uint<8>(0) : ap_uint<8>(b + 1);
    }
}
