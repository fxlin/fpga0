// Lab 8's W4A8 GEMV DATAFLOW kernel packaged for AMD Alveo U50 (Vitis 2022.1 + XRT / HBM2).
// Self-contained copy of labs/lab07_axi_kernel/src/gemv_w4a8_kernel.{h,cpp} with extern "C" linkage
// for v++ -c / v++ -l on platform xilinx_u50_gen3x16_xdma_5_202210_1.
#include <ap_int.h>
#include <hls_stream.h>

static constexpr int P = 16;
static constexpr int MAX_K_BEATS = 16;

typedef ap_uint<128>        mem_word_t;   // 16 bytes per weight beat (80 bits used) or 16x int8 acts
typedef ap_uint<16 + 4 * P> beat_t;       // {scale[15:0], 16 x int4}
typedef ap_uint<8 * P>      act_word_t;
typedef ap_int<48>          acc_t;

// ---------------------------------------------------------------- process 1: activations -> BRAM
static void load_act(const mem_word_t* act, act_word_t buf[MAX_K_BEATS], int kb) {
LOAD_ACT:
    for (int i = 0; i < kb; i++) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=4 max=16
        buf[i] = act[i];
    }
}

// ---------------------------------------------------------------- process 2: weights from HBM
static void read_weights(const mem_word_t* wmem, int base, int beats, hls::stream<beat_t>& w) {
READ_W:
    for (int i = 0; i < beats; i++) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=4 max=4096
        w.write(beat_t(wmem[base + i].range(16 + 4 * P - 1, 0)));
    }
}

// ---------------------------------------------------------------- process 3: Lab 7/8 W4A8 datapath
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
            if (rlast) {
                y_out.write(a2);
                acc = 0;
            } else {
                acc = a2;
            }
        } else {
            psum = ps;
        }
        g = glast ? 0 : g + 1;
        b = rlast ? 0 : b + 1;
    }
}

// ---------------------------------------------------------------- process 4: results -> HBM
static void write_y(hls::stream<acc_t>& y_in, ap_uint<64>* y, int rows) {
WRITE_Y:
    for (int r = 0; r < rows; r++) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=1 max=512
        y[r] = ap_uint<64>(ap_int<64>(y_in.read()));
    }
}

// ---------------------------------------------------------------- top level (XRT kernel entry)
extern "C" void gemv_w4a8_kernel(const mem_word_t* wmem, const mem_word_t* act, ap_uint<64>* y,
                                int base, int beats, int rows, int kb, int gb) {
#pragma HLS INTERFACE mode=m_axi port=wmem bundle=gmem0 offset=slave depth=8192 max_read_burst_length=64 num_read_outstanding=16
#pragma HLS INTERFACE mode=m_axi port=act  bundle=gmem1 offset=slave depth=16
#pragma HLS INTERFACE mode=m_axi port=y    bundle=gmem1 offset=slave depth=512
#pragma HLS INTERFACE mode=s_axilite port=base
#pragma HLS INTERFACE mode=s_axilite port=beats
#pragma HLS INTERFACE mode=s_axilite port=rows
#pragma HLS INTERFACE mode=s_axilite port=kb
#pragma HLS INTERFACE mode=s_axilite port=gb
#pragma HLS INTERFACE mode=s_axilite port=return

#pragma HLS DATAFLOW
    act_word_t act_buf[MAX_K_BEATS];
    hls::stream<beat_t> w_stream("w_stream");
    hls::stream<acc_t>  y_stream("y_stream");
#pragma HLS STREAM variable=w_stream depth=64
#pragma HLS STREAM variable=y_stream depth=64
    load_act(act, act_buf, kb);
    read_weights(wmem, base, beats, w_stream);
    compute(w_stream, act_buf, y_stream, rows, kb, gb);
    write_y(y_stream, y, rows);
}
