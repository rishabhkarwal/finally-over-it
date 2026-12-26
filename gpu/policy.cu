// climb from the level start in many worlds and write the mouse of the first one to win, one move a physics step
// usage: policy_gpu <ppo.bin> <worlds> <actions.bin> <pot.bin> <frames.bin>...; pot.bin holds the pot by action
// CLOCK=<frame> BREATH_AT=<normalised time> start it where a running game is
#include "cuda_env.hpp"
#include "ppo_cuda.hpp"
#include "train.hpp"
#include "clock.hpp"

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
    PpoCuda ppo({.inputs = VIEW, .actions = 2, .hidden = goi::Ppo::width_of(argv[1])}, std::random_device{}());
    ppo.load(argv[1]);
    const Start first{c.in[0], c.frameIn[0], {}};
    std::vector<std::pair<int, const Start *>> all;
    for (int t = 0; t < n; ++t) {
        all.push_back({t, &first});
    }
    env.restore(all), env.step(0);
    const size_t many = size_t(n);
    std::vector<float> raw(many * VIEW), x(raw.size()), a(many * 2), logp(many), value(many);
    std::vector<char> broken(many);
    std::vector<b2Vec2> played, pot;
    int winner = -1;
    for (int s = 0; s < EPISODE && winner < 0; ++s) {
        for (int t = 0; t < n; ++t) {
            std::memcpy(&raw[size_t(t) * VIEW], env.views()[t].v, VIEW * sizeof(float));
        }
        ppo.normalise(raw.data(), n, x.data()), ppo.act(x.data(), n, a.data(), logp.data(), value.data());
        for (int t = 0; t < n; ++t) {
            env.mouse()[t].Set(std::clamp(a[size_t(t) * 2], -4.0f, 4.0f) * MOUSE,
                               std::clamp(a[size_t(t) * 2 + 1], -4.0f, 4.0f) * MOUSE);
        }
        played.insert(played.end(), env.mouse(), env.mouse() + n);
        env.step(HOLD);
        for (int t = 0; t < n; ++t) {
            const View &v = env.views()[t];
            broken[size_t(t)] |= env.overflow()[t] || !std::isfinite(v.progress);
            pot.emplace_back(v.v[0], v.v[1]);
            if (winner < 0 && !broken[size_t(t)] && v.offRoute < 0) {
                winner = t;
            }
        }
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
