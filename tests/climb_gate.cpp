// replays a whole climb in the compact world from the level start and compares the climber's chain with the real game's
// frames, recorded from action `first` on; late in a climb the hand's height can hold for a frame
// usage: climb_gate <level start capture> <segment dir> <clock frame> <first>; the segment has climb.moves and x.bin
#include <array>
#include <cstdio>
#include <filesystem>
#include <string>
#include <Box2D/Dynamics/Contacts/b2Contact.h>
#include "captures.hpp"
constexpr int EPISODE = 2000, HOLD = 4; // clock.hpp sizes its tables by the trainer's
#include "clock.hpp"
#include "dump_reader.hpp"

int main(int argc, char **argv) {
    if (argc != 5) {
        return std::fprintf(stderr, "usage: climb_gate <level start capture> <segment dir> <clock frame> <first>\n"), 2;
    }
    const std::string dir = argv[2];
    if (!std::filesystem::exists(argv[1]) || !std::filesystem::exists(dir + "/x.bin")) {
        return std::printf("climb_gate: no recording, skipped\n"), 77;
    }
    DumpReader moves;
    DumpReader game;
    if (!open_dump((dir + "/climb.moves").c_str(), moves) || !open_dump((dir + "/x.bin").c_str(), game)) {
        return std::fprintf(stderr, "climb_gate: %s lacks climb.moves or x.bin\n", dir.c_str()), 1;
    }
    char *capture[] = {argv[1], nullptr};
    Captures c(capture);
    start_at(c, std::stoi(argv[3]), BREATH);
    c.lv.shapes = c.shapes.data(), c.lv.proxy = c.proxy.data(), c.lv.collide = c.collide.data(),
    c.lv.nodes = c.nodes.data(), c.lv.nodeCount = int(c.nodes.size());
    c.fl.collider = c.collider.data(), c.fl.info = c.info.data(), c.fl.craneX = c.crane.data();
    World &w = c.in[0];
    Frame &f = c.frameIn[0];
    const int first = std::stoi(argv[4]);
    const auto frames = game.get<int32_t>();
    const auto bodies = game.get<int32_t>();
    int bad = 0;
    int held = 0;
    for (int k = 0; k < first + frames; ++k) {
        for (int b = 0; k >= first && b < bodies; ++b) {
            std::array<float, 26> row{}; // an id, then the local position and the rest
            game.take(row.data(), sizeof row);
            if (b == 0 || b >= CHAIN_BODIES) {
                continue;
            }
            const auto &at = f.h.local[b].pos;
            if ((row[2] != at.x || row[3] != at.y || row[4] != at.z) && bad++ < 5) {
                std::printf("  action %d body %d: game %.9g %.9g %.9g, compact %.9g %.9g %.9g\n", k, b, row[2], row[3],
                            row[4], at.x, at.y, at.z);
            }
        }
        const float z = f.h.local[2].pos.z;
        const float x = moves.get<float>();
        step_frame<true>(c.lv, c.fl, w, f, x, moves.get<float>());
        held += int(k >= first && f.h.local[2].pos.z == z);
    }
    std::printf("%d of the game's frames after action %d, %d positions differ, the hand's height held %d times\n",
                frames, first, bad, held);
    return int(bad > 0 || frames == 0 || held == 0);
}
