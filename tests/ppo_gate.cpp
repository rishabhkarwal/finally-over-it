// the learner's gradient against finite differences, a checkpoint round trip, and a task it must learn

#include <cstdio>
#include <filesystem>

#include "ppo.hpp"

namespace {

int failures = 0;
void expect(bool ok, const char *what, double got) {
    std::printf("%s %s: %g\n", ok ? "ok  " : "FAIL", what, got);
    failures += ok ? 0 : 1;
}

void gradient() {
    goi::Ppo ppo({.inputs = 5, .actions = 2, .hidden = 8, .entropy = 0.01F}, 3);
    std::normal_distribution<float> normal;
    goi::Ppo::Batch b{64, {}, {}, {}, {}, {}};
    const auto fill = [&](std::vector<float> &v, int n) {
        v.resize(n);
        std::generate(v.begin(), v.end(), [&] { return normal(ppo.rng); });
    };
    constexpr int DEMOS = 9;
    b.demos = DEMOS;
    ppo.demonstrate({}, {}, 0.7F);
    fill(b.x, (64 + DEMOS) * 5);
    fill(b.advantage, 64);
    fill(b.target, 64);
    b.action.resize(128);
    b.logp.resize(64);
    std::vector<float> value(64);
    ppo.act(b.x.data(), 64, b.action.data(), b.logp.data(), value.data());
    for (int i = 0; i < 2 * DEMOS; i++) {
        b.action.push_back(normal(ppo.rng));
    }
    // some samples end up clipped and some not
    for (float &p : b.logp) {
        p += 0.3F * normal(ppo.rng);
    }
    std::vector<float> grad(ppo.params.size());
    ppo.loss(b, nullptr, grad.data());
    double error = 0;
    double size = 0;
    for (std::size_t i = 0; i < grad.size(); i++) {
        const float old = ppo.params[i];
        const float step = 5e-4F;
        ppo.params[i] = old + step;
        const double up = ppo.loss(b, nullptr, nullptr);
        ppo.params[i] = old - step;
        const double down = ppo.loss(b, nullptr, nullptr);
        ppo.params[i] = old;
        const double wanted = (up - down) / (2.0 * step);
        error += (wanted - grad[i]) * (wanted - grad[i]);
        size += wanted * wanted;
    }
    expect(std::sqrt(error / size) < 0.002, "relative gradient error", std::sqrt(error / size));
}

// a point on a line must be pushed to 0 and held there; doing nothing scores about -1 a step
double train_point(goi::Ppo &ppo, int rounds) {
    constexpr std::size_t ENVS = 256;
    constexpr std::size_t STEPS = 32;
    std::normal_distribution<float> normal;
    std::vector<float> raw(ENVS * 2), x(ENVS * 2), next(ENVS);
    const auto start = [&](std::size_t e) {
        raw[e * 2] = normal(ppo.rng);
        raw[e * 2 + 1] = 0.0F;
    };
    for (std::size_t e = 0; e < ENVS; e++) {
        start(e);
    }
    double score = 0;
    for (int round = 0; round < rounds; round++) {
        goi::Rollout r(STEPS, ENVS, ppo.config);
        score = 0;
        for (std::size_t t = 0; t < STEPS; t++) {
            const std::size_t at = t * ENVS;
            ppo.observe(raw.data(), ENVS);
            ppo.normalise(raw.data(), ENVS, &r.x[at * 2]);
            ppo.act(&r.x[at * 2], ENVS, &r.action[at], &r.logp[at], &r.value[at]);
            for (std::size_t e = 0; e < ENVS; e++) {
                raw[e * 2 + 1] = 0.8F * raw[e * 2 + 1] + 0.1F * std::clamp(r.action[at + e], -2.0F, 2.0F);
                raw[e * 2] += raw[e * 2 + 1];
                r.reward[at + e] = -raw[e * 2] * raw[e * 2];
                r.done[at + e] = t == STEPS - 1 ? 1 : 0;
                score += r.reward[at + e];
            }
            ppo.normalise(raw.data(), ENVS, x.data());
            ppo.values(x.data(), ENVS, &r.next_value[at]);
            for (std::size_t e = 0; e < ENVS && t == STEPS - 1; e++) {
                start(e);
            }
        }
        ppo.update(r);
    }
    return score / static_cast<double>(ENVS * STEPS);
}

void learns() {
    const goi::PpoConfig c{.inputs = 2, .actions = 1, .hidden = 32, .minibatch = 2048, .learning_rate = 1e-3F};
    goi::Ppo ppo(c, 7);
    const double before = train_point(ppo, 1);
    const double after = train_point(ppo, 150);
    std::printf("     point task: %.3f before, %.3f after\n", before, after);
    expect(before < -0.5 && after > -0.25, "point task", after);

    const std::string path = std::filesystem::temp_directory_path() / "goi_ppo_gate.bin";
    ppo.save(path);
    goi::Ppo other(c, 8);
    other.load(path);
    other.rng = ppo.rng;
    train_point(ppo, 2);
    train_point(other, 2);
    expect(other.params == ppo.params, "a loaded run goes on exactly", 1);
    bool refused = false;
    try {
        goi::Ppo({.inputs = 3, .actions = 1, .hidden = 32}, 1).load(path);
    } catch (const std::runtime_error &) {
        refused = true;
    }
    expect(refused, "refuses another network's checkpoint", refused ? 1 : 0);
    std::filesystem::remove(path);
}

} // namespace

int main() {
    gradient();
    learns();
    return failures == 0 ? 0 : 1;
}
