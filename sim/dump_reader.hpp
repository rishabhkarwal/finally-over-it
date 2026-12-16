#pragma once

#include "../recs/native.hpp"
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

// one curve of the curve probe's dump: i32 n, the native header, n keys, i32 count, inputs, outputs
inline CurveRecord read_curve(DumpReader &r) {
    const auto n = r.get<int32_t>();
    unsigned char header[native::curve::end];
    r.take(header, sizeof header);
    if (n < 0 || n > goi::Curve::MAX_KEYS) {
        std::fprintf(stderr, "curve with %d keys, the port holds at most %d\n", n, goi::Curve::MAX_KEYS);
        std::exit(1);
    }
    CurveRecord c{};
    std::memcpy(&c.curve.cache, header, sizeof c.curve.cache);
    std::memcpy(&c.curve.pre_wrap, header + native::curve::pre_wrap, 4);
    std::memcpy(&c.curve.post_wrap, header + native::curve::post_wrap, 4);
    c.curve.count = n;
    r.take(c.curve.keys, sizeof(goi::Key) * static_cast<std::size_t>(n));
    const auto count = static_cast<std::size_t>(r.get<int32_t>());
    c.in.resize(count);
    c.want.resize(count);
    r.take(c.in.data(), count * 4);
    r.take(c.want.data(), count * 4);
    return c;
}
