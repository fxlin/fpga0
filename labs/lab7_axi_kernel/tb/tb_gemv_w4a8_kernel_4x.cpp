// Lab 7 (4x row-parallel HLS track) C testbench: repacks the 9 tiny-LLM layers into
// 4-row-interleaved 512-bit weight words and replays all 603 GEMV calls bit-exactly.
#include <cstdio>
#include <cstdlib>
#include <unordered_map>
#include <vector>

#include "../src/gemv_w4a8_kernel_4x.h"
#include "hex_io.h"

int main() {
    auto weights  = read_hex<BEAT_W>("weights.hex");
    auto calls    = read_hex<32>("calls.hex");     // base, beats, rows, kb, gb, act_off, y_off
    auto act      = read_hex<8 * P>("act.hex");
    auto expected = read_hex<48>("expected.hex");

    // Pack each unique layer (identified by 1x base) into 4-row-interleaved 512-bit words:
    //   wmem512[base512 + rg * kb + b].range(128*e + 79, 128*e) = row (4*rg + e), beat b
    std::vector<mem_word512_t> wmem512(WMEM_WORDS_512, 0);
    std::unordered_map<int, int> base1x_to_base512;
    int next_base512 = 0;

    int n_calls = calls.size() / 7;
    if (const char* m = std::getenv("MAX_CALLS")) n_calls = std::min(n_calls, std::atoi(m));

    for (int c = 0; c < n_calls; c++) {
        const int base1x = calls[7 * c], rows = calls[7 * c + 2], kb = calls[7 * c + 3];
        if (base1x_to_base512.count(base1x)) continue;
        const int row_groups = (rows + N_ENG - 1) / N_ENG;
        const int b512       = next_base512;
        base1x_to_base512[base1x] = b512;
        for (int rg = 0; rg < row_groups; rg++) {
            for (int b = 0; b < kb; b++) {
                mem_word512_t mw = 0;
                for (int e = 0; e < N_ENG; e++) {
                    const int r = rg * N_ENG + e;
                    if (r < rows) {
                        mw.range(128 * e + BEAT_W - 1, 128 * e) = weights[base1x + r * kb + b];
                    }
                }
                wmem512[b512 + rg * kb + b] = mw;
            }
        }
        next_base512 += row_groups * kb;
    }

    int errors = 0;
    long long beats512_total = 0;
    for (int c = 0; c < n_calls; c++) {
        const int base1x  = calls[7 * c];
        const int rows    = calls[7 * c + 2];
        const int kb      = calls[7 * c + 3];
        const int gb      = calls[7 * c + 4];
        const int act_off = calls[7 * c + 5];
        const int y_off   = calls[7 * c + 6];

        const int base512  = base1x_to_base512[base1x];
        const int beats512 = ((rows + N_ENG - 1) / N_ENG) * kb;

        mem_word512_t abuf[MAX_K_BEATS / 4] = {};
        for (int i = 0; i < kb; i++) {
            abuf[i / 4].range(128 * (i % 4) + 127, 128 * (i % 4)) = act[act_off + i];
        }
        mem_word512_t y512[MAX_ROWS / 8] = {};

        gemv_w4a8_kernel_4x(wmem512.data(), abuf, y512, base512, beats512, rows, kb, gb);

        for (int r = 0; r < rows; r++) {
            ap_uint<64> raw = y512[r / 8].range(64 * (r % 8) + 63, 64 * (r % 8));
            const long long got  = ap_int<64>(raw).to_int64();
            const long long want = acc_t(expected[y_off + r]).to_int64();
            if (got != want) {
                if (errors < 10) std::printf("ERROR call %d row %d: got %lld want %lld\n", c, r, got, want);
                errors++;
            }
        }
        beats512_total += beats512;
    }

    std::printf("%d GEMV calls, %lld 512-bit weight beats (%d words packed), %d mismatches\n",
                n_calls, beats512_total, next_base512, errors);
    std::printf(errors ? "TEST FAILED\n" : "TEST PASSED\n");
    return errors ? 1 : 0;
}
