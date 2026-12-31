// Lab 7: the Lab 3 W4A8 GEMV engine, written in Vitis HLS C++.
// Same numerics, same beat format, same golden vectors. Compare this file with
// labs/lab03_gemv/rtl/gemv_w4a8.sv: ~60 lines of C++ vs ~200 lines of SystemVerilog.
#pragma once
#include <ap_int.h>
#include <hls_stream.h>

constexpr int P      = 16;     // int4 weights per beat
constexpr int MAX_K_BEATS = 16;     // activation buffer depth in beats (K <= 256)

typedef ap_uint<16 + 4 * P> beat_t;     // {scale[15:0], weights[4P-1:0]}: identical to the RTL
typedef ap_uint<8 * P>      act_word_t; // P int8 activations
typedef ap_int<48>          acc_t;      // one output row

void gemv_w4a8_hls(hls::stream<beat_t>& w_in,
                   const act_word_t act[MAX_K_BEATS],
                   hls::stream<acc_t>& y_out,
                   ap_uint<16> rows, ap_uint<8> kb, ap_uint<8> gb);