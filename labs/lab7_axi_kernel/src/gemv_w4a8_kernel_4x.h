// Lab 7 (4x row-parallel HLS track): native 512-bit AXI4 W4A8 GEMV kernel.
//
// Four parallel P=16 engines compute 4 output rows simultaneously from a single 512-bit weight
// word per cycle (4 x 128-bit row beats side-by-side) while broadcasting one 128-bit activation
// word to all 4 engines:
//   * m_axi_gmem0 (512-bit RO) : weights, 4 rows interleaved per 512-bit word (16 GB/s @ 250 MHz)
//   * m_axi_gmem1 (512-bit RW) : activations (4 x 128b words/beat) and results (8 x int64 rows/beat)
//   * s_axi_control (32-bit)   : exact same register offsets (0x00..0x54) as the 1x kernel
//
// Because every AXI4 port is natively 512-bit (AxSIZE=6, 64B-aligned), this kernel drops into
// AWS F2's cl_axi_sc_2x2 (SUPPORTS_NARROW_BURST=0) with ZERO width-conversion bridge.
#pragma once
#include <ap_int.h>
#include <hls_stream.h>

constexpr int P              = 16;
constexpr int N_ENG          = 4;     // 4 parallel P=16 engines across 4 weight rows
constexpr int BEAT_W         = 16 + 4 * P;   // 80 bits: {scale[15:0], 16 x int4}
constexpr int MAX_K_BEATS    = 16;    // up to K = 256 (4 x 512-bit activation words)
constexpr int WMEM_WORDS_512 = 2048;  // 2048 x 64 B = 128 KiB (tiny LLM uses 1,732)
constexpr int MAX_ROWS       = 512;

typedef ap_uint<512>             mem_word512_t;
typedef ap_uint<BEAT_W>          beat_t;
typedef ap_uint<N_ENG * BEAT_W>  beat4_t;
typedef ap_uint<8 * P>           act_word_t;
typedef ap_int<48>               acc_t;

struct y4_t {
    acc_t r[N_ENG];
};

void gemv_w4a8_kernel_4x(const mem_word512_t* wmem,
                         const mem_word512_t* act,
                         mem_word512_t* y,
                         int base, int beats, int rows, int kb, int gb);
