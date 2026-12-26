#pragma once

#include "curve.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <vector>

// little-endian reader over a whole dump file; exits on truncation, since a short dump is a broken recording
struct DumpReader {
    std::vector<char> bytes;
    std::size_t at = 0;

    void take(void *out, std::size_t n) {
        if (at + n > bytes.size()) {
            std::fprintf(stderr, "dump truncated at byte %zu\n", at);
            std::exit(1);
        }
        std::memcpy(out, bytes.data() + at, n);
        at += n;
    }

    template <class T> T get() {
        T v;
        take(&v, sizeof v);
        return v;
    }

    [[nodiscard]] bool done() const { return at == bytes.size(); }
};

// false when the file does not exist
[[nodiscard]] inline bool open_dump(const char *path, DumpReader &r) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        return false;
    }
    r.bytes.assign(std::istreambuf_iterator<char>(f), {});
    return true;
}

struct CurveRecord {
    goi::Curve curve;
    std::vector<float> in;
    std::vector<float> want;
};

// one curve of the probe's dump: i32 n, the evaluation cache, two wrap modes, n keys, i32 count, inputs, outputs
inline CurveRecord read_curve(DumpReader &r) {
    const auto n = r.get<int32_t>();
    CurveRecord c{};
    c.curve.cache = r.get<goi::CurveCache>();
    c.curve.pre_wrap = r.get<int32_t>();
    c.curve.post_wrap = r.get<int32_t>();
    if (n < 0 || n > goi::Curve::MAX_KEYS) {
        std::fprintf(stderr, "curve with %d keys, the port holds at most %d\n", n, goi::Curve::MAX_KEYS);
        std::exit(1);
    }
    c.curve.count = n;
    r.take(c.curve.keys, sizeof(goi::Key) * static_cast<std::size_t>(n));
    const auto count = static_cast<std::size_t>(r.get<int32_t>());
    c.in.resize(count);
    c.want.resize(count);
    r.take(c.in.data(), count * 4);
    r.take(c.want.data(), count * 4);
    return c;
}
