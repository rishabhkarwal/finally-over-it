// gate: the level built from the game's files and played through its opening matches the game's memory bit for bit
#include <cstdio>
#include <cstddef>
#include <exception>
#include <filesystem>
#include <string>
#include <vector>

#include "scene.hpp"

int main(int argc, char **argv) {
    if (argc != 5 || !std::filesystem::exists(argv[1]) || !std::filesystem::exists(std::string(argv[4]) + "/f0.bin")) {
        std::fprintf(stderr, "usage: scene_gate recs/scene.bin recs/curves.bin recs/opening.bin recs/frames/open\n");
        return 77;
    }
    try {
        constexpr int STEPS = 656; // the climber waking up, from the level's load to the first input
        const std::string dir = argv[4];
        DumpReader r = goi::open_or_throw(argv[3]);
        std::vector<goi::Vec2> moves(STEPS);
        r.take(moves.data(), sizeof(goi::Vec2) * moves.size());
        const auto g = goi::load_scene(argv[1], argv[2], goi::load_game(dir)->frame);
        goi::play_opening(*g, moves);
        const Snapshot s = read_snapshot(dir + "/f" + std::to_string(STEPS) + ".bin");
        GoiImport::name_by_place(g->w, s);
        const std::vector<std::string> d = GoiImport::diff(g->w, s);
        std::printf("scene_gate: %d bodies, %zu fixtures, %zu differences\n", g->w.world->GetBodyCount(),
                    g->w.maps.fixture.size(), d.size());
        for (std::size_t k = 0; k < d.size() && k < 40; ++k) {
            std::printf("  %s\n", d[k].c_str());
        }
        return d.empty() ? 0 : 1;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "scene_gate: %s\n", e.what());
        return 1;
    }
}
