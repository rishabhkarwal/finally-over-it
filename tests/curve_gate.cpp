// replays the game's own AnimationCurve::Evaluate calls from a dump written by the curve probe and compares bit for bit
#include "../recs/native.hpp"
#include "curve.hpp"

#include <bit>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <vector>

namespace {

struct Reader {
    std::vector<char> bytes;
    std::size_t at = 0;
    void take(void *out, std::size_t n) {
        if (at + n > bytes.size()) {
            std::fprintf(stderr, "curve_gate: dump truncated at byte %zu\n", at);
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
};

// per curve: i32 n, the native header, n keys, i32 count, count inputs, count outputs
int check_curve(Reader &r, int which) {
    const auto n = r.get<int32_t>();
    unsigned char header[native::curve::end];
    r.take(header, sizeof header);
    if (n < 0 || n > goi::Curve::MAX_KEYS) {
        std::fprintf(stderr, "curve %d: %d keys, the port holds at most %d\n", which, n, goi::Curve::MAX_KEYS);
        std::exit(1);
    }
    goi::Curve cv{};
    std::memcpy(&cv.cache, header, sizeof cv.cache);
    std::memcpy(&cv.pre_wrap, header + native::curve::pre_wrap, 4);
    std::memcpy(&cv.post_wrap, header + native::curve::post_wrap, 4);
    cv.count = n;
    r.take(cv.keys, sizeof(goi::Key) * static_cast<std::size_t>(n));
    const auto count = r.get<int32_t>();
    std::vector<float> in(static_cast<std::size_t>(count));
    std::vector<float> want(in.size());
    r.take(in.data(), in.size() * 4);
    r.take(want.data(), want.size() * 4);
    int bad = 0;
    for (std::size_t i = 0; i < in.size(); ++i) {
        const float got = goi::evaluate(cv, in[i]);
        if (std::bit_cast<uint32_t>(got) != std::bit_cast<uint32_t>(want[i])) {
            if (bad++ < 10) {
                std::printf("curve %d call %zu: t=%a want %a got %a\n", which, i, static_cast<double>(in[i]),
                            static_cast<double>(want[i]), static_cast<double>(got));
            }
        }
    }
    std::printf("curve %d: %d keys, wrap (%d,%d), %d/%d calls match\n", which, n, cv.pre_wrap, cv.post_wrap,
                count - bad, count);
    return bad;
}

} // namespace

int main(int argc, char **argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s curves.bin\n", argv[0]);
        return 2;
    }
    std::ifstream f(argv[1], std::ios::binary);
    if (!f) {
        std::printf("no %s: record it with the curve probe\n", argv[1]);
        return 77;
    }
    Reader r{std::vector<char>(std::istreambuf_iterator<char>(f), {})};
    int bad = 0;
    for (int which = 0; r.at < r.bytes.size(); ++which) {
        bad += check_curve(r, which);
    }
    return bad == 0 ? 0 : 1;
}
