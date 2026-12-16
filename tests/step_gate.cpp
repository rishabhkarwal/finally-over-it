// steps a world rebuilt from the game snapshot dir/s0.bin and checks it against dir/s1.bin.. after each step
#include "import.hpp"

#include <cstdio>
#include <exception>
#include <filesystem>
#include <string>

int main(int argc, char **argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s segment_dir (holding s0.bin, s1.bin, ...)\n", argv[0]);
        return 2;
    }
    const std::string dir = argv[1];
    const auto path = [&](int k) { return dir + "/s" + std::to_string(k) + ".bin"; };
    try {
        Snapshot s0 = read_snapshot(path(0));
        GoiImport::World w = GoiImport::load(s0);
        auto at_start = GoiImport::diff(w, s0);
        if (!at_start.empty()) {
            std::printf("import differs from s0 in %zu fields, first: %s\n", at_start.size(), at_start[0].c_str());
            return 1;
        }
        int k = 1;
        for (; std::filesystem::exists(path(k)); ++k) {
            w.world->Step(s0.dt, 300, 30);
            auto d = GoiImport::diff(w, read_snapshot(path(k)));
            std::printf("step %d: %zu fields differ\n", k, d.size());
            for (std::size_t i = 0; i < d.size() && i < 40; ++i) {
                std::printf("  %s\n", d[i].c_str());
            }
            if (!d.empty()) {
                return 1;
            }
        }
        if (k == 1) {
            std::fprintf(stderr, "step_gate: no %s\n", path(1).c_str());
            return 1;
        }
        std::printf("%d steps match\n", k - 1);
    } catch (const std::exception &e) {
        std::fprintf(stderr, "step_gate: %s\n", e.what());
        return 1;
    }
    return 0;
}
