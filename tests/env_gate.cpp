// the batch env gives the same games on any number of threads, and the same game as stepping it directly

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#include "env.hpp"
#include "goi_env.h"

namespace {

constexpr int N = 6;
constexpr int CALLS = 300;

float action(int call, int i, int axis) {
    return static_cast<float>(((call * 7 + i * 13 + axis * 5) % 41) - 20);
}
int hold(int call, int i) {
    return 1 + (call + i) % 6;
}
bool reset(int call, int i) {
    return call == 150 + 20 * i;
}

// every observation of every call, for one thread count
std::vector<float> run(const char *dir, const char *curves, const char *hand, int threads) {
    GoiEnv *e = goi_env_create(dir, curves, hand, N, threads);
    if (e == nullptr) {
        std::exit(1);
    }
    std::vector<float> all(static_cast<std::size_t>(CALLS) * N * goi::OBS);
    for (int c = 0; c < CALLS; c++) {
        std::vector<float> a(static_cast<std::size_t>(2 * N));
        std::vector<int> h(N);
        std::vector<unsigned char> r(N);
        for (int i = 0; i < N; i++) {
            const auto k = 2 * static_cast<std::size_t>(i);
            a[k] = action(c, i, 0);
            a[k + 1] = action(c, i, 1);
            h[i] = hold(c, i);
            r[i] = reset(c, i) ? 1 : 0;
        }
        if (goi_env_step(e, a.data(), h.data(), r.data(), &all[static_cast<std::size_t>(c) * N * goi::OBS]) != 0) {
            std::fprintf(stderr, "env_gate: %s\n", goi_env_error(e));
            std::exit(1);
        }
    }
    goi_env_destroy(e);
    return all;
}

} // namespace

int main(int argc, char **argv) {
    if (argc != 4) {
        std::fprintf(stderr, "usage: env_gate recs/frames/seg3 recs/curves.bin recs/hub/hub.bin\n");
        return 2;
    }
    if (!std::filesystem::exists(std::string(argv[1]) + "/f0.bin")) {
        std::fprintf(stderr, "env_gate: no recordings in %s\n", argv[1]);
        return 77;
    }
    const std::vector<float> one = run(argv[1], argv[2], argv[3], 1);
    const std::vector<float> many = run(argv[1], argv[2], argv[3], 4);
    if (std::memcmp(one.data(), many.data(), one.size() * sizeof(float)) != 0) {
        std::fprintf(stderr, "env_gate: 4 threads differ from 1 thread\n");
        return 1;
    }
    // game 1 stepped directly, with no reset since its reset call (170) comes after a fresh start
    auto g = goi::start_level(argv[1], argv[2]);
    const goi::LevelHand hand = goi::level_hand(argv[3], *g, 1L * CALLS * 6);
    g->hand = hand.hand();
    const float z = g->hub_z;
    bool moved = false;
    std::vector<float> o(goi::OBS);
    long frames = 0;
    for (int c = 0; c < CALLS; c++) {
        if (reset(c, 1)) {
            g = goi::start_level(argv[1], argv[2]), g->hand = hand.hand();
        } else {
            goi::step(*g, action(c, 1, 0), action(c, 1, 1), hold(c, 1));
            frames += hold(c, 1);
        }
        moved |= goi::world_position(g->h, 2).z != z;
        goi::observe(*g, o.data());
        if (std::memcmp(o.data(), &one[(static_cast<std::size_t>(c) * N + 1) * goi::OBS], o.size() * sizeof(float)) !=
            0) {
            std::fprintf(stderr, "env_gate: game 1 differs from a direct step at call %d\n", c);
            return 1;
        }
    }
    if (!moved) {
        std::fprintf(stderr, "env_gate: the hand's animation never moved the Hub\n");
        return 1;
    }
    std::printf("%d games x %d calls match on 1 and 4 threads and against a direct step (%ld frames, 1 reset each)\n",
                N, CALLS, frames);
    return 0;
}
