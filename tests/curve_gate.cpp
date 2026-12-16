// replays the game's own AnimationCurve::Evaluate calls from a dump written by the curve probe and compares bit for bit
#include "dump_reader.hpp"

#include <bit>
#include <cstdio>

int main(int argc, char **argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s curves.bin\n", argv[0]);
        return 2;
    }
    DumpReader r;
    if (!open_dump(argv[1], r)) {
        std::printf("no %s: record it with the curve probe\n", argv[1]);
        return 77;
    }
    int bad = 0;
    for (int which = 0; !r.done(); ++which) {
        CurveRecord c = read_curve(r);
        int wrong = 0;
        for (std::size_t i = 0; i < c.in.size(); ++i) {
            const float got = goi::evaluate(c.curve, c.in[i]);
            if (std::bit_cast<uint32_t>(got) != std::bit_cast<uint32_t>(c.want[i]) && wrong++ < 10) {
                std::printf("curve %d call %zu: t=%a want %a got %a\n", which, i, static_cast<double>(c.in[i]),
                            static_cast<double>(c.want[i]), static_cast<double>(got));
            }
        }
        std::printf("curve %d: %d keys, wrap (%d,%d), %zu/%zu calls match\n", which, c.curve.count, c.curve.pre_wrap,
                    c.curve.post_wrap, c.in.size() - static_cast<std::size_t>(wrong), c.in.size());
        bad += wrong;
    }
    return bad == 0 ? 0 : 1;
}
