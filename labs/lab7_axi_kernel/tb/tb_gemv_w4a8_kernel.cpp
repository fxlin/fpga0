// Lab 8 C testbench: replay Lab 5's tiny-LLM trace (603 GEMV calls) through the HLS kernel.
// Memory is plain host arrays here; in co-simulation, Vitis wraps them in AXI memory models.
// MAX_CALLS=<n> limits the number of calls (co-simulation is ~1000x slower than C simulation;
// MAX_CALLS=9 covers one full decode step).
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "../src/gemv_w4a8_kernel.h"
#include "hex_io.h"

int main() {
    auto weights  = read_hex<16 + 4 * P>("weights.hex");
    auto calls    = read_hex<32>("calls.hex");     // per call: base, beats, rows, kb, gb, act_off, y_off
    auto act      = read_hex<8 * P>("act.hex");
    auto expected = read_hex<48>("expected.hex");

    std::vector<mem_word_t> wmem(WMEM_WORDS, 0);
    for (size_t i = 0; i < weights.size(); i++) wmem[i] = weights[i];

    int n_calls = calls.size() / 7;
    if (const char* m = std::getenv("MAX_CALLS")) n_calls = std::min(n_calls, std::atoi(m));

    int errors = 0;
    long long beats_total = 0;
    for (int c = 0; c < n_calls; c++) {
        const int base = calls[7 * c], beats = calls[7 * c + 1], rows = calls[7 * c + 2];
        const int kb = calls[7 * c + 3], gb = calls[7 * c + 4];
        const int act_off = calls[7 * c + 5], y_off = calls[7 * c + 6];
        mem_word_t abuf[MAX_K_BEATS] = {};
        for (int i = 0; i < kb; i++) abuf[i] = act[act_off + i];
        ap_uint<64> y[MAX_ROWS] = {};

        gemv_w4a8_kernel(wmem.data(), abuf, y, base, beats, rows, kb, gb);

        for (int r = 0; r < rows; r++) {
            const long long got  = ap_int<64>(y[r]).to_int64();
            const long long want = acc_t(expected[y_off + r]).to_int64();
            if (got != want) {
                if (errors < 10) std::printf("ERROR call %d row %d: got %lld want %lld\n", c, r, got, want);
                errors++;
            }
        }
        beats_total += beats;
    }
    std::printf("%d GEMV calls, %lld weight beats, %d mismatches\n", n_calls, beats_total, errors);
    std::printf(errors ? "TEST FAILED\n" : "TEST PASSED\n");
    return errors ? 1 : 0;
}
