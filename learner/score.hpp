// play a net from the level start in many worlds to see how often and how fast it finishes; train.hpp includes it
#pragma once
#include <algorithm>
#include <array>

// a quarter of the worlds each play with this much of the net's own random noise
constexpr std::array NOISE = {0.0f, 0.25f, 0.5f, 1.0f};
constexpr int LONGEST = 80 * 120 / HOLD; // actions; a net that needs over 80 s is no use here
constexpr uint64_t TEST_SEED = 1;        // the same luck for every net, so their scores compare

struct Score {
    int games = 0, broken = 0;
    std::vector<int> won;   // actions each finished climb took, fastest first
    std::vector<float> far; // progress of the rest, lowest first
    double finished() const { return games > 0 ? double(won.size()) / games : 0.0; }
    double seconds(double q) const {
        return won.empty() ? 0.0 : won[size_t(q * double(won.size() - 1))] * HOLD / 120.0;
    }
};
struct Scores {
    std::array<Score, NOISE.size()> at;
    // the first climb to win, or else the one that got furthest: its moves and the pot, one an action
    std::vector<b2Vec2> moves, pot;
    int world = 0;
    bool win = false;
};

// plays every world of `env` from `first`; the net is left as it was
template <class Learner>
Scores score(Learner &ppo, Env &env, const Start &first, const HumanHand &human, uint64_t seed = TEST_SEED) {
    const int n = env.n, kinds = int(NOISE.size());
    const size_t many = size_t(n);
    std::vector<std::pair<int, const Start *>> all;
    all.reserve(many);
    for (int t = 0; t < n; ++t) {
        all.push_back({t, &first});
    }
    env.restore(all), env.step(0);
    std::vector<float> raw(many * VIEW), x(raw.size()), a(many * 2), mean(many * 2), logp(many), value(many);
    std::vector<float> reached(many);
    std::vector<int> when(many);
    std::vector<char> over(many);
    std::vector<b2Vec2> played, pot; // by action, then world, until the first win
    Scores out;
    std::mt19937_64 luck(seed);
    std::swap(ppo.rng, luck);
    int left = n;
    for (int s = 0; s < LONGEST && left > 0; ++s) {
        for (int t = 0; t < n; ++t) {
            std::memcpy(&raw[size_t(t) * VIEW], env.views()[t].v, VIEW * sizeof(float));
        }
        ppo.normalise(raw.data(), n, x.data()), ppo.act(x.data(), n, mean.data(), logp.data(), value.data(), true);
        ppo.act(x.data(), n, a.data(), logp.data(), value.data());
        for (int t = 0; t < n; ++t) {
            const auto aim = [&](size_t k) { return mean[k] + (a[k] - mean[k]) * NOISE[size_t(t % kinds)]; };
            const float want[2] = {aim(size_t(t) * 2), aim(size_t(t) * 2 + 1)};
            env.mouse()[t] = human.move(env.hands() + size_t(t) * HAND, human.wanted(want, MOUSE), HOLD);
        }
        const bool open = !out.win;
        if (open) {
            played.insert(played.end(), env.mouse(), env.mouse() + n);
        }
        env.step(HOLD);
        for (int t = 0; t < n; ++t) {
            const size_t i = size_t(t);
            const View &v = env.views()[t];
            if (open) {
                pot.emplace_back(v.v[0], v.v[1]);
            }
            if (over[i]) {
                continue;
            }
            Score &mine = out.at[size_t(t % kinds)];
            const bool bad = env.overflow()[t] || !std::isfinite(v.progress), won = !bad && v.offRoute < 0;
            if (!bad && v.progress > reached[i]) {
                reached[i] = v.progress, when[i] = s + 1;
            }
            if (won) {
                mine.won.push_back(s + 1), when[i] = s + 1;
                out.world = out.win ? out.world : t, out.win = true;
            }
            mine.broken += bad, over[i] = char(won ? 1 : bad ? 2 : 0), left -= over[i] != 0;
        }
    }
    std::swap(ppo.rng, luck);
    for (int t = 0; t < n; ++t) {
        Score &mine = out.at[size_t(t % kinds)];
        ++mine.games;
        if (over[size_t(t)] != 1) {
            mine.far.push_back(reached[size_t(t)]);
        }
    }
    for (Score &one : out.at) {
        std::sort(one.far.begin(), one.far.end());
    }
    if (!out.win) {
        out.world = int(std::max_element(reached.begin(), reached.end()) - reached.begin());
    }
    for (size_t s = 0; s < size_t(when[size_t(out.world)]); ++s) {
        out.moves.push_back(played[s * many + size_t(out.world)]), out.pot.push_back(pot[s * many + size_t(out.world)]);
    }
    return out;
}

template <class Learner> int score_main(int argc, char **argv) {
    if (argc < 5) {
        return std::puts("usage: policy <ppo.bin> <worlds> <climb> <frames.bin>...\n"
                         "writes the fastest climb, or the furthest if none wins, to <climb>.moves and <climb>.pot"),
               2;
    }
    const std::string net = argv[1];
    int n = 0;
    Settings::read("<worlds>", argv[2], n);
    if (n < int(NOISE.size())) {
        throw std::runtime_error("play at least " + std::to_string(NOISE.size()) + " worlds");
    }
    Captures c(argv + 4);
    if (c.at[0].first != 0) {
        throw std::runtime_error("the first capture is not the level start");
    }
    // the hand and the clock are those the net trained with, unless the environment says otherwise
    Settings set = settings_of(net);
    set.built(HOLD, MOUSE, VIEW);
    if ((set.clock >= 0) != (set.breath_at >= 0)) {
        throw std::runtime_error("CLOCK and BREATH_AT need each other");
    }
    if (set.clock >= 0) {
        start_at(c, set.clock, set.breath_at);
    }
    Env env(c, n);
    Learner ppo({.inputs = VIEW, .actions = 2, .hidden = goi::Ppo::width_of(net)}, 1);
    ppo.load(net);
    const Scores got = score(ppo, env, {c.in[0], c.frameIn[0], {}}, human_hand(set));
    for (size_t k = 0; k < NOISE.size(); ++k) {
        const Score &one = got.at[k];
        std::printf("noise %.2f: finished %.1f%%, fastest %.2f s, median %.2f s, broken %d, the rest reached %.0f m\n",
                    double(NOISE[k]), 100 * one.finished(), one.seconds(0), one.seconds(0.5), one.broken,
                    one.far.empty() ? 0.0 : double(one.far[one.far.size() / 2]));
    }
    write_replay(argv[3], got.moves, got.pot);
    std::printf("world %d %s after %.2f s\n", got.world, got.win ? "won first," : "got furthest; none won. It stopped",
                double(got.moves.size()) * HOLD / 120);
    return 0;
}
