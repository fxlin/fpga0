// Lab 7 C testbench: replay Lab 3's golden vectors through the HLS function.
// Used unchanged for C simulation (fast, pure C++) and C/RTL co-simulation (the generated RTL
// runs in xsim, driven by this same code). Returns 0 on success: Vitis checks the exit code.
//
// This file is never synthesized: only the top function becomes RTL, so a testbench may use any
// C++ (printf, files, vectors). In csim the call below just executes the C body; in cosim Vitis
// transactors intercept it and replay the arguments as signal-level traffic on the generated
// ports (stream beats onto TVALID/TDATA, scalars onto wires, a pulse on ap_start), returning
// the RTL's outputs as the "return value". Same architecture as Lab 5's cocotb co-simulation.
#include <cstdio>

#include "../src/gemv_hls.h"
#include "hex_io.h"

int main() {
    auto tests    = read_hex<32>("tests.hex");          // per test: N, K/P, G/P, act/beat/y offsets
    auto act      = read_hex<8 * P>("act.hex");
    auto beats    = read_hex<16 + 4 * P>("beats.hex");
    auto expected = read_hex<48>("expected.hex");

    int errors = 0;
    const int n_tests = tests.size() / 6;
    for (int t = 0; t < n_tests; t++) {
        const int rows = tests[6 * t], kb = tests[6 * t + 1], gb = tests[6 * t + 2];
        const int act_off = tests[6 * t + 3], beat_off = tests[6 * t + 4], y_off = tests[6 * t + 5];

        act_word_t abuf[MAX_K_BEATS] = {};
        for (int i = 0; i < kb; i++) abuf[i] = act[act_off + i];
        hls::stream<beat_t> w_in("w_in");
        hls::stream<acc_t>  y_out("y_out");
        for (int i = 0; i < rows * kb; i++) w_in.write(beats[beat_off + i]);

        gemv_w4a8_hls(w_in, abuf, y_out, rows, kb, gb);

        for (int r = 0; r < rows; r++) {
            acc_t got  = y_out.read();
            acc_t want = acc_t(expected[y_off + r]);    // reinterpret the 48 bits as signed
            if (got != want) {
                if (errors < 10)
                    std::printf("ERROR test %d row %d: got %lld want %lld\n", t, r,
                                (long long)got.to_int64(), (long long)want.to_int64());
                errors++;
            }
        }
        std::printf("test %2d: N=%3d K=%3d G=%2d  %s\n", t, rows, kb * P, gb * P,
                    errors ? "MISMATCH" : "bit-exact");
    }
    std::printf(errors ? "TEST FAILED (%d errors)\n" : "TEST PASSED\n", errors);
    return errors ? 1 : 0;
}
