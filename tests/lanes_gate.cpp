// steps games side by side in vector lanes and one at a time, and compares every byte after every frame
// usage: lanes_gate <seg> <curves>
#include <filesystem>
#include <memory>
#include <string>
#include "frame_import.hpp"
#include "lanes.hpp"
#include "throw_player.hpp"

int main(int argc, char **argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: lanes_gate <seg> <curves>\n");
        return 2;
    }
    if (!std::filesystem::exists(std::string(argv[1]) + "/f0.bin")) {
        std::puts("no recording: skipped");
        return 77;
    }
    // the odd count leaves some lanes empty
    constexpr int GAMES = 2 * GROUP - 3, FRAMES = 400;
    auto g = goi::start_level(argv[1], argv[2]);
    LevelStore level;
    FrameStore store;
    import_level(*g->w.world, level), import_frame_level(*g, level, store, 480 * 120);
    std::vector<World> grouped(GAMES), alone;
    std::vector<Frame> grouped_frame(GAMES), alone_frame;
    for (size_t t = 0; t < size_t(GAMES); ++t) {
        // every third game plays on from the start, the rest are thrown, so contact counts differ between lanes
        if (t % 3 != 0) {
            do {
                throw_player(level, *g->w.world, false);
            } while (g->w.world->GetContactCount() > WC);
        }
        import_game_world(*g, level, store, grouped[t]), import_frame(*g, store, grouped_frame[t]);
        goi::step(*g, 0.0f, 0.0f, 1);
    }
    alone = grouped, alone_frame = grouped_frame;
    const auto group = std::make_unique<FrameGroup>();
    std::vector<b2Vec2> mouse(GAMES);
    int differ = 0;
    for (int n = 0; n < FRAMES; ++n) {
        for (int t = 0; t < GAMES; ++t) {
            const auto [dx, dy] = mouse_at(t % 8, n);
            mouse[size_t(t)].Set(dx, dy);
            step_frame<true>(level.lv, store.fl, alone[size_t(t)], alone_frame[size_t(t)], dx, dy);
        }
        for (int t = 0; t < GAMES; t += GROUP) {
            const auto i = size_t(t);
            group->step(level.lv, store.fl, &grouped[i], &grouped_frame[i], &mouse[i], std::min(GROUP, GAMES - t));
        }
        for (size_t t = 0; t < size_t(GAMES); ++t) {
            differ += int(!same_words(&grouped[t], &alone[t], sizeof(World)) ||
                          !same_words(&grouped_frame[t], &alone_frame[t], sizeof(Frame)));
        }
    }
    std::printf("%d games in %d lanes, %d frames: %d differ\n", GAMES, LANES, FRAMES, differ);
    return int(differ != 0);
}
