// play a policy from the level start in many worlds and write the best one's mouse, for tools/dump --actions
// usage: metal_policy <ppo.bin> <actions an episode> <worlds> <actions.bin> <frames.bin>...   GREEDY=1 takes the mean
#include <cmath>
#include <Box2D/Dynamics/Contacts/b2Contact.h>
#include "captures.hpp"
#include "metal_env.hpp"
#include "ppo.hpp"

constexpr int HOLD = 4;        // as in train.mm
constexpr float MOUSE = 12.0f; // the hammer saturates near 20 a frame

int main(int argc, char **argv) {
    if (argc < 6) {
        return std::puts("usage: metal_policy <ppo.bin> <actions> <worlds> <actions.bin> <frames.bin>..."), 2;
    }
    const int steps = std::atoi(argv[2]), n = std::atoi(argv[3]);
    const bool greedy = std::getenv("GREEDY");
    Captures c(argv + 5);
    if (c.at[0].first != 0) {
        throw std::runtime_error("the first capture is not the level start");
    }
    Env env(c, n);
    goi::Ppo ppo({.inputs = VIEW, .actions = 2, .hidden = goi::Ppo::width_of(argv[1])}, 1);
    ppo.load(argv[1]);
    for (int t = 0; t < n; ++t) {
        env.worlds()[t] = c.in[0], env.frames()[t] = c.frameIn[0], env.hold()[t] = 0;
    }
    env.step();
    std::vector<float> raw(size_t(n) * VIEW), x(raw.size()), a(size_t(n) * 2), logp(static_cast<size_t>(n)),
        value(static_cast<size_t>(n));
    std::vector<float> best(static_cast<size_t>(n)), height(static_cast<size_t>(n));
    std::vector<int> when(static_cast<size_t>(n));
    std::vector<char> broken(static_cast<size_t>(n));
    std::vector<b2Vec2> pot(static_cast<size_t>(n));
    std::vector<b2Vec2> played(size_t(n) * size_t(steps));
    for (int s = 0; s < steps; ++s) {
        for (int t = 0; t < n; ++t) {
            std::memcpy(&raw[size_t(t) * VIEW], env.views()[t].v, sizeof env.views()[t].v);
        }
        ppo.normalise(raw.data(), n, x.data()), ppo.act(x.data(), n, a.data(), logp.data(), value.data(), greedy);
        for (int t = 0; t < n; ++t) {
            const size_t i = size_t(t);
            env.mouse()[t].Set(std::clamp(a[i * 2], -4.0f, 4.0f) * MOUSE,
                               std::clamp(a[i * 2 + 1], -4.0f, 4.0f) * MOUSE);
            env.hold()[t] = broken[i] ? 0 : HOLD, played[i * size_t(steps) + size_t(s)] = env.mouse()[t];
        }
        env.step();
        for (int t = 0; t < n; ++t) {
            const size_t i = size_t(t);
            const View &v = env.views()[t];
            broken[i] = broken[i] || env.overflow()[t] || !std::isfinite(v.progress);
            if (!broken[i] && v.progress > best[i]) {
                best[i] = v.progress, when[i] = s + 1, height[i] = v.v[1], pot[i].Set(v.v[0], v.v[1]);
            }
        }
    }
    const size_t top = size_t(std::max_element(best.begin(), best.end()) - best.begin());
    std::FILE *f = std::fopen(argv[4], "wb");
    if (!f) {
        throw std::runtime_error("cannot write the actions");
    }
    for (int s = 0; s < when[top]; ++s) {
        for (int k = 0; k < HOLD; ++k) {
            std::fwrite(&played[top * size_t(steps) + size_t(s)], sizeof(b2Vec2), 1, f);
        }
    }
    if (std::fclose(f)) {
        throw std::runtime_error("cannot write the actions");
    }
    std::vector<float> q = best;
    std::sort(q.begin(), q.end());
    std::printf("predicted pot %.9g %.9g\n", double(pot[top].x), double(pot[top].y));
    std::printf(
        "%d worlds, %d broken: progress p10 %.1f, median %.1f, p90 %.1f, best %.1f at pot y %.2f after %d frames\n", n,
        int(std::count(broken.begin(), broken.end(), 1)), double(q[size_t(n) / 10]), double(q[size_t(n) / 2]),
        double(q[size_t(n) * 9 / 10]), double(q.back()), double(height[top]), when[top] * HOLD);
}
