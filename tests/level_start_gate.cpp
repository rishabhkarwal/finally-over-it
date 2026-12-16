// gate: the sim's level start after the opening matches the game's snapshot of that frame bit for bit
#include <cstddef>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <string>

#include "level_start.hpp"

int main(int argc, char **argv) {
    if (argc != 3 || !std::filesystem::exists(std::string(argv[1]) + "/f0.bin")) {
        std::fprintf(stderr, "usage: level_start_gate recs/frames/seg3 recs/curves.bin\n");
        return 77;
    }
    try {
        const std::string dir = argv[1];
        const auto g = goi::start_level(dir, argv[2]);
        const long k = g->frame - goi::load_game(dir)->frame;
        const auto d = GoiImport::diff(g->w, read_snapshot(dir + "/f" + std::to_string(k) + ".bin"));
        std::printf("level start at frame %ld after the opening: %zu fields differ from the game\n", k, d.size());
        for (std::size_t i = 0; i < d.size() && i < 30; ++i) {
            std::printf("  %s\n", d[i].c_str());
        }
        if (!d.empty()) {
            return 1;
        }
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "level_start_gate: %s\n", e.what());
        return 1;
    }
}
