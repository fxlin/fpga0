// Minimal stand-in for Vitis HLS's <hls_stream.h>, ONLY for running C simulation with plain
// g++ on a machine without Vitis (see labs/lab06_hls_gemv/run_csim_gcc.sh).
// With Vitis installed, do not put this directory on the include path: the real header is used.
//
// In C simulation an hls::stream is just an unbounded FIFO. Functions in a DATAFLOW region run
// one after another, so the producer finishes before the consumer starts; same as Vitis csim.
#pragma once
#include <cassert>
#include <cstddef>
#include <queue>

namespace hls {
template <typename T, int DEPTH = 0>
class stream {
  public:
    stream() = default;
    explicit stream(const char*) {}
    void write(const T& v) { q_.push(v); }
    T read() {
        assert(!q_.empty() && "read from an empty hls::stream (deadlock in hardware)");
        T v = q_.front();
        q_.pop();
        return v;
    }
    void operator<<(const T& v) { write(v); }
    void operator>>(T& v) { v = read(); }
    bool empty() const { return q_.empty(); }
    bool full() const { return false; }
    std::size_t size() const { return q_.size(); }

  private:
    std::queue<T> q_;
};
}  // namespace hls
