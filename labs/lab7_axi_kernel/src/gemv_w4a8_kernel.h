// Lab 8: the GEMV engine as a deployable HLS kernel with standard AXI interfaces.
//
//   m_axi  (AXI4 master)   : the kernel itself reads weights/activations from DDR/HBM and writes
//                            results back. This is how a real accelerator talks to memory.
//   s_axilite (AXI-Lite)   : control registers (base address, shape, start/done) for the host.
//
// Inside, DATAFLOW turns four functions into four concurrently running hardware processes
// connected by FIFOs:   load_act -> read_weights -> compute -> write_y
#pragma once
#include <ap_int.h>
#include <hls_stream.h>

constexpr int P      = 16;
constexpr int MAX_K_BEATS = 16;
constexpr int WMEM_WORDS = 8192;   // weight beats in memory (Lab 5's model uses 6,916)
constexpr int MAX_ROWS   = 512;

typedef ap_uint<128>        mem_word_t;   // one 128-bit memory word per weight beat (80 bits used)
typedef ap_uint<16 + 4 * P> beat_t;       // {scale, 16 x int4}: same format as the RTL
typedef ap_uint<8 * P>      act_word_t;
typedef ap_int<48>          acc_t;

void gemv_w4a8_kernel(const mem_word_t* wmem,   // weights, all layers, laid out by compile_model.py
                     const mem_word_t* act,    // K/P activation words for this call
                     ap_uint<64>* y,           // one sign-extended int48 per output row
                     int base, int beats, int rows, int kb, int gb);
