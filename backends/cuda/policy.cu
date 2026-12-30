// climb from the level start in many worlds, print how each amount of random noise does, and write the mouse of the
// fastest climb, one move a physics step; a quarter of the worlds each play with 0, 0.25, 0.5 and 1 times the noise
// usage: policy_gpu <ppo.bin> <worlds> <actions.bin> <pot.bin> <frames.bin>...; pot.bin holds the pot by action
// CLOCK=<frame> BREATH_AT=<normalised time> start it where a running game is
// the hand is the one in settings.txt beside the net, or HUMAN
#include "cuda_env.hpp"
#include "ppo_cuda.hpp"
#include "train.hpp"
#include "clock.hpp"

constexpr int LONGEST = 80 * 120 / HOLD; // actions; a net that needs over 80 s is no use here

int main(int argc, char **argv) {
    if (argc < 6) {
        return std::puts("usage: policy_gpu <ppo.bin> <worlds> <actions.bin> <pot.bin> <frames.bin>..."), 2;
    }
    const int n = std::atoi(argv[2]);
    Captures c(argv + 5);
    if (c.at[0].first != 0) {
        throw std::runtime_error("the first capture is not the level start");
    }
    if (const char *now = std::getenv("CLOCK")) {
        const char *breath = std::getenv("BREATH_AT");
        if (!breath) {
            throw std::runtime_error("CLOCK needs BREATH_AT");
        }
        start_at(c, std::atoi(now), float(std::atof(breath)));
    }
    Env env(c, n);
    Settings set = settings_of(argv[1]);
    set.built(HOLD, MOUSE, VIEW);
    const HumanHand human = human_hand(set);
    PpoCuda ppo({.inputs = VIEW, .actions = 2, .hidden = goi::Ppo::width_of(argv[1])}, std::random_device{}());
    ppo.load(argv[1]);
    const Start first{c.in[0], c.frameIn[0], {}};
    std::vector<std::pair<int, const Start *>> all;
    for (int t = 0; t < n; ++t) {
        all.push_back({t, &first});
    }
    env.restore(all), env.step(0);
    const size_t many = size_t(n);
    std::vector<float> raw(many * VIEW), x(raw.size()), a(many * 2), mean(many * 2), logp(many), value(many);
    std::vector<char> broken(many);
    constexpr float NOISE[] = {0.0f, 0.25f, 0.5f, 1.0f};
    std::vector<int> times[4];
    std::vector<float> reached(many);
    int lost[4] = {};
    std::vector<char> won(many);
    int over = 0;
    std::vector<b2Vec2> played, pot;
    int winner = -1;
    for (int s = 0; s < LONGEST && over < n; ++s) {
        for (int t = 0; t < n; ++t) {
            std::memcpy(&raw[size_t(t) * VIEW], env.views()[t].v, VIEW * sizeof(float));
        }
        ppo.normalise(raw.data(), n, x.data()), ppo.act(x.data(), n, mean.data(), logp.data(), value.data(), true);
        ppo.act(x.data(), n, a.data(), logp.data(), value.data());
        for (size_t k = 0; k < a.size(); ++k) {
            a[k] = mean[k] + (a[k] - mean[k]) * NOISE[k / 2 % 4];
        }
        for (int t = 0; t < n; ++t) {
            const b2Vec2 want(std::clamp(a[size_t(t) * 2], -4.0f, 4.0f) * MOUSE,
                              std::clamp(a[size_t(t) * 2 + 1], -4.0f, 4.0f) * MOUSE);
            env.mouse()[t] = human.move(env.hands() + size_t(t) * HAND, want, HOLD);
        }
        if (winner < 0) {
            played.insert(played.end(), env.mouse(), env.mouse() + n);
        }
        env.step(HOLD);
        const int had = winner;
        for (int t = 0; t < n; ++t) {
            const View &v = env.views()[t];
            if (had < 0) {
                pot.emplace_back(v.v[0], v.v[1]);
            }
            if (won[size_t(t)] || broken[size_t(t)]) {
                continue;
            }
            broken[size_t(t)] = env.overflow()[t] || !std::isfinite(v.progress);
            won[size_t(t)] = !broken[size_t(t)] && v.offRoute < 0;
            over += won[size_t(t)] || broken[size_t(t)];
            lost[t % 4] += broken[size_t(t)];
            reached[size_t(t)] = broken[size_t(t)] ? reached[size_t(t)] : std::max(reached[size_t(t)], v.progress);
            if (won[size_t(t)]) {
                times[t % 4].push_back(s + 1), winner = winner < 0 ? t : winner;
            }
        }
    }
    for (int k = 0; k < 4; ++k) {
        const std::vector<int> &got = times[k]; // in the order they won
        const auto at = [&](size_t q) { return got.empty() ? 0.0 : got[q] * HOLD / 120.0; };
        std::vector<float> far; // of the worlds that did not finish
        for (size_t t = size_t(k); t < many; t += 4) {
            if (!won[t]) {
                far.push_back(reached[t]);
            }
        }
        std::sort(far.begin(), far.end());
        std::printf("noise %.2f: finished %.1f%%, fastest %.2f s, median %.2f s, broken %d, the rest reached %.0f m\n",
                    double(NOISE[k]), 100.0 * double(got.size()) / (n / 4), at(0), at(got.size() / 2), lost[k],
                    far.empty() ? 0.0 : double(far[far.size() / 2]));
    }
    if (winner < 0) {
        return std::puts("no world won"), 1;
    }
    std::FILE *moves = std::fopen(argv[3], "wb"), *path = std::fopen(argv[4], "wb");
    if (!moves || !path) {
        throw std::runtime_error("cannot write the climb");
    }
    for (size_t i = size_t(winner); i < played.size(); i += many) {
        for (int k = 0; k < HOLD; ++k) {
            std::fwrite(&played[i], sizeof(b2Vec2), 1, moves);
        }
        std::fwrite(&pot[i], sizeof(b2Vec2), 1, path);
    }
    if (std::fclose(moves) || std::fclose(path)) {
        throw std::runtime_error("cannot write the climb");
    }
    std::printf("world %d won first, after %.2f s\n", winner, double(played.size() / many) * HOLD / 120);
}
