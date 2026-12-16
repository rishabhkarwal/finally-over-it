// steps a world rebuilt from the game's snapshot s0 and checks it against s1..sN, taken after each game step
#include "import.hpp"

#include <cstdio>
#include <exception>

int main(int argc, char **argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s s0.bin s1.bin [s2.bin ...]\n", argv[0]);
        return 2;
    }
    try {
        Snapshot s0 = read_snapshot(argv[1]);
        GoiImport::World w = GoiImport::load(s0);
        auto at_start = GoiImport::diff(w, s0);
        if (!at_start.empty()) {
            std::printf("import differs from s0 in %zu fields, first: %s\n", at_start.size(), at_start[0].c_str());
            return 1;
        }
        for (int k = 2; k < argc; ++k) {
            w.world->Step(s0.dt, 300, 30);
            auto d = GoiImport::diff(w, read_snapshot(argv[k]));
            std::printf("step %d: %zu fields differ\n", k - 1, d.size());
            for (std::size_t i = 0; i < d.size() && i < 40; ++i) {
                std::printf("  %s\n", d[i].c_str());
            }
            if (!d.empty()) {
                return 1;
            }
        }
    } catch (const std::exception &e) {
        std::fprintf(stderr, "step_gate: %s\n", e.what());
        return 1;
    }
    return 0;
}
