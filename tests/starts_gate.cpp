// varied starts: without an error they are the climb's own states bit for bit, and with one none has fallen
// usage: starts_gate <level start.bin> <paths.bin> <climb.moves>   from the folder that holds recs/
#include <cstring>
#include <map>
#include <string>
#include <Box2D/Dynamics/Contacts/b2Contact.h>
#include "cpu_env.hpp"
#include "ppo.hpp"
#include "train.hpp"

static int failed = 0;
static void check(bool ok, const std::string &what) {
    failed += ok ? 0 : 1;
    std::printf("%s: %s\n", ok ? "ok" : "FAILED", what.c_str());
}

int main(int argc, char **argv) {
    if (argc != 4) {
        return std::puts("usage: starts_gate <level start.bin> <paths.bin> <climb.moves>"), 2;
    }
    for (int k = 1; k < argc; ++k) {
        if (!std::filesystem::exists(argv[k])) {
            return std::printf("%s is missing\n", argv[k]), 77;
        }
    }
    char *files[] = {argv[1], nullptr};
    Captures c(files);
    start_at(c, 2177, 4.83817768f);
    Env env(c, 4096);
    Start first{c.in[0], c.frameIn[0], {}};
    env.restore({{0, &first}}), env.step(0), first.v = env.views()[0];
    const Paths map(argv[2]);

    Settings set;
    set.starts = argv[3], set.run_up = 1.0f;
    float state[HAND] = {};
    hand_at(state, {0, 1.0f, HAND_MM, 33.0f}, {{24.0f, 0.0f}, {-48.0f, 0.0f}}, 1);
    check(state[HAND - 4] == -33.0f / HAND_SPEED && state[HAND - 2] == -57.0f / HAND_SPEED,
          "a start's hand has the climb's speed, up to its own top");
    for (const int delay : {-1, 0, 2}) {
        set.human = delay;
        const Climb climb = follow(c, first, argv[3], human_hand(set), &map, false);
        std::map<int, const Kept *> at; // the climb's states by the game's clock
        for (const Kept &s : climb.states) {
            at[s.start.f.frame] = &s;
        }
        const std::string hand = "hand " + std::to_string(delay) + ", ";
        for (const float error : {0.0f, 0.5f, 2.0f}) {
            if (delay != 0 && error > 0) {
                continue;
            }
            set.exact = 0, set.small_error = error, set.large_error = error;
            Starts starts(set);
            starts.add(climb);
            const int before = starts.known.filled();
            std::mt19937_64 rng(1); // NOLINT(bugprone-random-generator-seed): the same draws every time
            const float kept = starts.vary(env, &map, rng);
            const std::string with = hand + "error " + std::to_string(error).substr(0, 4) + ": ";
            int other = 0, fallen = 0, stretches = 0, bare = 0;
            float apart = 0, faster = 0;
            size_t count = 0;
            const int top = Starts::bin_of(climb.states.back().start.v);
            for (int b = 0; b <= top; ++b) {
                for (const Kept &s : starts.known.bin[size_t(b)]) {
                    const Kept &meant = *at.at(s.start.f.frame);
                    const float *v = s.start.v.v, *w = meant.start.v.v;
                    // NOLINTNEXTLINE(bugprone-suspicious-memory-comparison): bit identity is the test
                    const bool same = std::memcmp(&s.start, &meant.start, sizeof(Start)) == 0 && s.left == meant.left;
                    other += same ? 0 : 1;
                    fallen += w[1] - v[1] > 5.0f && w[1] < ZONE_Y ? 1 : 0;
                    apart += std::hypot(v[0] - w[0], v[1] - w[1]),
                        faster += std::hypot(v[SPEED_AT] - w[SPEED_AT], v[SPEED_AT + 1] - w[SPEED_AT + 1]), ++count;
                }
            }
            for (int b = 0; b <= top; b += STRETCH, ++stretches) {
                const auto from = starts.known.bin.begin() + b;
                bare += std::all_of(from, from + STRETCH, [](const auto &bin) { return bin.empty(); }) ? 1 : 0;
            }
            std::printf("%s%.0f%% kept, %zu starts, %.2f m and %.1f m/s from the climb on average\n", with.c_str(),
                        100 * double(kept), count, double(apart) / double(count), double(faster) / double(count));
            if (error == 0) {
                check(other == 0 && kept == 1.0f, with + std::to_string(other) + " starts differ from the climb's own");
            }
            check(fallen == 0, with + std::to_string(fallen) + " starts have fallen");
            check(starts.known.filled() >= before, with + "no bin lost its starts");
            // a leap may cross a stretch
            check(bare * 10 <= stretches,
                  with + std::to_string(bare) + " of " + std::to_string(stretches) + " stretches of 20 m are bare");
        }
    }
    return failed > 0 ? 1 : 0;
}
