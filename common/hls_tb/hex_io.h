// Read the golden-vector .hex files (one hex number per line, as written by the Python
// generators) into ap_uint values. Shared by the HLS C testbenches of Labs 7 and 8.
#pragma once
#include <ap_int.h>

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

// Directory holding the vector files. Vitis copies `tb.file` entries into the simulation's
// working directory, so the default "." works there; plain-g++ runs set VEC_DIR.
inline std::string vec_path(const std::string& name) {
    const char* dir = std::getenv("VEC_DIR");
    return (dir ? std::string(dir) : std::string(".")) + "/" + name;
}

template <int W>
std::vector<ap_uint<W>> read_hex(const std::string& name) {
    std::vector<ap_uint<W>> out;
    std::ifstream f(vec_path(name));
    if (!f) {
        std::fprintf(stderr, "cannot open %s\n", vec_path(name).c_str());
        std::exit(2);
    }
    std::string line;
    while (std::getline(f, line)) {
        if (line.empty()) continue;
        ap_uint<W> v = 0;
        for (char c : line) {
            int d = (c >= '0' && c <= '9') ? c - '0' : (c >= 'a' && c <= 'f') ? c - 'a' + 10
                  : (c >= 'A' && c <= 'F') ? c - 'A' + 10 : -1;
            if (d < 0) continue;
            v = (v << 4) | ap_uint<W>(d);
        }
        out.push_back(v);
    }
    return out;
}
