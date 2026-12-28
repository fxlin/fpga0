#include "gemv_w4a8_kernel_4x.h"

// ---------------------------------------------------------------- process 1: activations -> BRAM
// Reads ceil(kb / 4) 512-bit beats from gmem1 and unpacks 4 x 128-bit activation words per beat.
static void load_act_4x(const mem_word512_t* act, act_word_t buf[MAX_K_BEATS], int kb) {
    const int n_words = (kb + 3) >> 2;
LOAD_ACT:
    for (int i = 0; i < n_words; i++) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=1 max=4
        mem_word512_t w = act[i];
        for (int s = 0; s < 4; s++) {
#pragma HLS UNROLL
            const int idx = 4 * i + s;
            if (idx < MAX_K_BEATS) buf[idx] = w.range(128 * s + 127, 128 * s);
        }
    }
}

// ---------------------------------------------------------------- process 2: 512-bit weight stream
static void read_weights_4x(const mem_word512_t* wmem, int base, int beats,
                            hls::stream<beat4_t>& w_out) {
READ_W:
    for (int i = 0; i < beats; i++) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=4 max=1024
        mem_word512_t mw = wmem[base + i];
        beat4_t packed = 0;
        for (int e = 0; e < N_ENG; e++) {
#pragma HLS UNROLL
            packed.range(BEAT_W * (e + 1) - 1, BEAT_W * e) =
                mw.range(128 * e + BEAT_W - 1, 128 * e);
        }
        w_out.write(packed);
    }
}

// ---------------------------------------------------------------- process 3: 4x row-parallel GEMV
// Broadcasts one 128-bit activation beat act[b] to 4 independent P=16 engines every cycle.
static void compute_4x(hls::stream<beat4_t>& w_in, const act_word_t act[MAX_K_BEATS],
                       hls::stream<y4_t>& y_out, int rows, int kb, int gb) {
    acc_t      acc[N_ENG];
    ap_int<24> psum[N_ENG];
#pragma HLS ARRAY_PARTITION variable=acc  complete
#pragma HLS ARRAY_PARTITION variable=psum complete
    for (int e = 0; e < N_ENG; e++) {
#pragma HLS UNROLL
        acc[e]  = 0;
        psum[e] = 0;
    }

    const int row_groups = (rows + N_ENG - 1) / N_ENG;
    int b = 0, g = 0;
COMPUTE:
    for (int i = 0; i < row_groups * kb; i++) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=4 max=1024
        beat4_t    w4 = w_in.read();
        act_word_t xw = act[b];
        const bool glast = (g == gb - 1);
        const bool rlast = (b == kb - 1);

        y4_t ypack;
        for (int e = 0; e < N_ENG; e++) {
#pragma HLS UNROLL
            beat_t     beat = w4.range(BEAT_W * (e + 1) - 1, BEAT_W * e);
            ap_int<16> sum  = 0;
            for (int p = 0; p < P; p++) {
#pragma HLS UNROLL
                ap_int<4> q = beat.range(4 * p + 3, 4 * p);
                ap_int<8> x = xw.range(8 * p + 7, 8 * p);
                sum += q * x;
            }
            ap_int<24> ps = psum[e] + sum;
            if (glast) {
                ap_uint<16> scale = beat.range(BEAT_W - 1, 4 * P);
                acc_t a2 = acc[e] + ps * ap_int<17>(scale);
                psum[e] = 0;
                if (rlast) {
                    ypack.r[e] = a2;
                    acc[e]     = 0;
                } else {
                    acc[e] = a2;
                }
            } else {
                psum[e] = ps;
            }
        }
        if (rlast) y_out.write(ypack);
        g = glast ? 0 : g + 1;
        b = rlast ? 0 : b + 1;
    }
}

// ---------------------------------------------------------------- process 4: 8 rows / 512b write
// Packs two 4-row groups (8 x sign-extended int64) into each full-width 512-bit AXI write beat.
static void write_y_4x(hls::stream<y4_t>& y_in, mem_word512_t* y, int rows) {
    const int row_groups = (rows + N_ENG - 1) / N_ENG;
    const int y_words    = (rows + 7) / 8;
WRITE_Y:
    for (int w = 0; w < y_words; w++) {
#pragma HLS PIPELINE II=2
#pragma HLS LOOP_TRIPCOUNT min=1 max=64
        mem_word512_t out = 0;
        y4_t lo = y_in.read();
        for (int e = 0; e < N_ENG; e++) {
#pragma HLS UNROLL
            const int r_idx = 8 * w + e;
            if (r_idx < rows) out.range(64 * e + 63, 64 * e) = ap_uint<64>(ap_int<64>(lo.r[e]));
        }
        if (2 * w + 1 < row_groups) {
            y4_t hi = y_in.read();
            for (int e = 0; e < N_ENG; e++) {
#pragma HLS UNROLL
                const int r_idx = 8 * w + 4 + e;
                if (r_idx < rows) {
                    out.range(256 + 64 * e + 63, 256 + 64 * e) = ap_uint<64>(ap_int<64>(hi.r[e]));
                }
            }
        }
        y[w] = out;
    }
}

// ---------------------------------------------------------------- top level
void gemv_w4a8_kernel_4x(const mem_word512_t* wmem, const mem_word512_t* act, mem_word512_t* y,
                         int base, int beats, int rows, int kb, int gb) {
#pragma HLS INTERFACE mode=m_axi port=wmem bundle=gmem0 offset=slave depth=2048 max_read_burst_length=64 num_read_outstanding=16
#pragma HLS INTERFACE mode=m_axi port=act  bundle=gmem1 offset=slave depth=4
#pragma HLS INTERFACE mode=m_axi port=y    bundle=gmem1 offset=slave depth=64
#pragma HLS INTERFACE mode=s_axilite port=base
#pragma HLS INTERFACE mode=s_axilite port=beats
#pragma HLS INTERFACE mode=s_axilite port=rows
#pragma HLS INTERFACE mode=s_axilite port=kb
#pragma HLS INTERFACE mode=s_axilite port=gb
#pragma HLS INTERFACE mode=s_axilite port=return

#pragma HLS DATAFLOW
    act_word_t            act_buf[MAX_K_BEATS];
#pragma HLS ARRAY_PARTITION variable=act_buf cyclic factor=4
    hls::stream<beat4_t>  w_stream("w_stream");
    hls::stream<y4_t>     y_stream("y_stream");
#pragma HLS STREAM variable=w_stream depth=64
#pragma HLS STREAM variable=y_stream depth=64

    load_act_4x(act, act_buf, kb);
    read_weights_4x(wmem, base, beats, w_stream);
    compute_4x(w_stream, act_buf, y_stream, rows, kb, gb);
    write_y_4x(y_stream, y, rows);
}
