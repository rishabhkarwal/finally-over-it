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

void gradient(bool taught) {
    goi::Ppo ppo({.inputs = 5, .actions = 2, .hidden = 8, .entropy = 0.01F, .limit = 0.1F, .bound = 0.5F}, 3);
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
    if (taught) {
        fill(b.taught, 64 * 4);
    }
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
    fill(b.eager, 64);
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
    expect(std::sqrt(error / size) < 0.002,
           taught ? "relative gradient error under a teacher" : "relative gradient error", std::sqrt(error / size));
}

// skipping the zeros must give what BLAS gives, also where a layer does not fill the last strip
void skips_zeros() {
    constexpr int N = 300;
    goi::Mlp net{.in = 70, .hidden = 150, .out = 3};
    std::mt19937_64 rng = goi::Ppo({.inputs = 1, .actions = 1, .hidden = 1}, 4).rng;
    std::normal_distribution<float> normal;
    std::vector<float> p(net.size()), x(70UL * N), dy(3UL * N);
    for (std::vector<float> *v : {&p, &x, &dy}) {
        std::generate(v->begin(), v->end(), [&] { return normal(rng); });
    }
    std::vector<float> out[3], grad[3];
    for (const int skip : {0, 1, 2}) {
        net.skip_below = skip == 1 ? 2.0F : 0.0F;
        net.halves = skip == 2 && goi::half::READY;
        goi::Mlp::Work w;
        net.forward(p.data(), x.data(), N, w);
        out[skip] = w.y;
        if (net.halves) {
            // rounding turns a few nodes near 0 on or off, which would hide the error of the way back
            goi::Mlp{.in = net.in, .hidden = net.hidden, .out = net.out}.forward(p.data(), x.data(), N, w);
        }
        grad[skip].resize(net.size());
        net.backward(p.data(), x.data(), dy.data(), N, w, grad[skip].data());
    }
    const auto apart = [](const std::vector<float> &a, const std::vector<float> &b) {
        double error = 0;
        double size = 0;
        for (std::size_t i = 0; i < a.size(); i++) {
            error += (a[i] - b[i]) * (a[i] - b[i]);
            size += a[i] * a[i];
        }
        return std::sqrt(error / size);
    };
    expect(apart(out[0], out[1]) < 1e-5, "answers with the zeros skipped, relative error", apart(out[0], out[1]));
    expect(apart(grad[0], grad[1]) < 1e-5, "gradient with the zeros skipped", apart(grad[0], grad[1]));
    expect(apart(out[0], out[2]) < 5e-3, "answers in half precision, 0 where there is none", apart(out[0], out[2]));
    expect(apart(grad[0], grad[2]) < 5e-3, "gradient in half precision", apart(grad[0], grad[2]));
}

// a batch shared between cores must give the mean gradient of its parts, each small enough for one core
void shared() {
    constexpr int PARTS = 5;
    constexpr int DEMOS = 9;
    constexpr int PART = goi::BLOCK - DEMOS;
    goi::Ppo ppo({.inputs = 5, .actions = 2, .hidden = 8, .entropy = 0.01F}, 3);
    ppo.demonstrate({}, {}, 0.7F);
    std::normal_distribution<float> normal;
    const auto draw = [&](std::size_t n) {
        std::vector<float> v(n);
        std::generate(v.begin(), v.end(), [&] { return normal(ppo.rng); });
        return v;
    };
    const std::vector<float> demo_x = draw(DEMOS * 5UL), demo_action = draw(DEMOS * 2UL);
    goi::Ppo::Batch all{PARTS * PART, {}, {}, {}, {}, {}, DEMOS};
    std::vector<float> want(ppo.params.size()), got(ppo.params.size());
    const auto join = [](std::vector<float> &to, const std::vector<float> &v) {
        to.insert(to.end(), v.begin(), v.end());
    };
    for (int k = 0; k < PARTS; k++) {
        goi::Ppo::Batch b{PART, draw(PART * 5UL), draw(PART * 2UL), draw(PART), draw(PART), draw(PART), DEMOS};
        join(all.x, b.x), join(all.action, b.action), join(all.logp, b.logp);
        join(all.advantage, b.advantage), join(all.target, b.target);
        join(b.x, demo_x), join(b.action, demo_action);
        ppo.loss(b, nullptr, want.data());
    }
    join(all.x, demo_x), join(all.action, demo_action);
    ppo.loss(all, nullptr, got.data());
    double error = 0;
    double size = 0;
    for (std::size_t i = 0; i < got.size(); i++) {
        const double w = want[i] / PARTS;
        error += (got[i] - w) * (got[i] - w);
        size += w * w;
    }
    expect(std::sqrt(error / size) < 1e-5, "a batch shared between cores, relative error", std::sqrt(error / size));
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

// a net loaded into a bigger one must answer the same, whatever the added input holds, and still learn
void grows(goi::Ppo &small, const std::string &path) {
    small.save(path);
    expect(goi::Ppo::width_of(path) == small.config.hidden, "a checkpoint tells its width", goi::Ppo::width_of(path));
    goi::Ppo big({.inputs = 3, .actions = 1, .hidden = 48, .epochs = 1, .minibatch = 500}, 9);
    big.load(path);
    constexpr int N = 500;
    std::normal_distribution<float> normal;
    std::vector<float> raw(2UL * N), wide(3UL * N), x(2UL * N), y(3UL * N), a(N), b(N), logp(N), logq(N), v(N), u(N);
    for (std::size_t i = 0; i < N; i++) {
        wide[i * 3] = raw[i * 2] = normal(small.rng);
        wide[i * 3 + 1] = raw[i * 2 + 1] = normal(small.rng);
        wide[i * 3 + 2] = 5.0F * normal(small.rng);
    }
    small.normalise(raw.data(), N, x.data());
    small.act(x.data(), N, a.data(), logp.data(), v.data(), true);
    big.normalise(wide.data(), N, y.data());
    big.act(y.data(), N, b.data(), logq.data(), u.data(), true);
    float apart = 0;
    for (std::size_t i = 0; i < N; i++) {
        apart = std::max({apart, std::abs(a[i] - b[i]), std::abs(logp[i] - logq[i]), std::abs(v[i] - u[i])});
    }
    expect(apart < 1e-4F, "a grown net answers the same", apart);
    std::vector<float> grad(big.params.size());
    big.loss({N, y, b, logq, std::vector<float>(N, 1.0F), std::vector<float>(N, 1.0F)}, nullptr, grad.data());
    expect(std::any_of(grad.begin() + 96, grad.begin() + 128, [](float g) { return g != 0.0F; }),
           "and learns from its added input", 1);
    goi::Rollout r(1, N, big.config);
    r.x = y, r.action = b, r.logp = logq, r.value = u;
    std::fill(r.done.begin(), r.done.end(), 1);
    for (float &reward : r.reward) {
        reward = normal(small.rng);
    }
    big.update(r);
    float moved = 0;
    for (std::size_t i = 96; i < 128; i++) {
        moved = std::max(moved, std::abs(big.params[i]));
    }
    expect(moved > 0 && moved < big.config.learning_rate, "without a jump in its first step", moved);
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
        goi::Ppo({.inputs = 2, .actions = 1, .hidden = 16}, 1).load(path);
    } catch (const std::runtime_error &) {
        refused = true;
    }
    expect(refused, "refuses a wider network's checkpoint", refused ? 1 : 0);
    goi::Ppo student({.inputs = 2, .actions = 1, .hidden = 8, .minibatch = 2048, .learning_rate = 3e-3F}, 5);
    student.learn_from(ppo);
    train_point(student, 60);
    const double copied = train_point(student, 1);
    expect(copied > -0.3, "a smaller net learns the task from its teacher", copied);
    grows(ppo, path);
    std::filesystem::remove(path);
}

// what is played carries over as much as asked, while what is learnt holds only the fresh draw
void smooths() {
    constexpr int N = 20000;
    goi::Ppo ppo({.inputs = 1, .actions = 1, .hidden = 8, .smooth = 0.7F}, 5);
    const std::vector<float> outputs(std::size_t{N} * 2, 0.0F);
    std::vector<float> noise(std::size_t{N} * 2), action(N), logp(N);
    for (int s = 0; s < 30; s++) {
        ppo.sample(outputs.data(), N, action.data(), logp.data(), false, ppo.rng, noise.data());
    }
    // without a draw, `logp` is the spread and the constant of a normal's density
    ppo.sample(outputs.data(), 1, action.data(), logp.data(), true, ppo.rng);
    const double size = std::exp(-logp[0] - 0.9189385);
    const std::vector<float> before = noise;
    ppo.sample(outputs.data(), N, action.data(), logp.data(), false, ppo.rng, noise.data());
    double square = 0;
    double shared = 0;
    double learnt = 0;
    double apart = 0;
    for (std::size_t i = 0; i < N; i++) {
        const double played = (action[i] + noise[i * 2 + 1]) / size;
        square += played * played / N;
        shared += played * before[i * 2] / N;
        learnt += action[i] / size * before[i * 2] / N;
        apart = std::max(apart, std::abs(played - noise[i * 2]));
    }
    expect(std::abs(square - 1) < 0.04, "smoothed noise keeps its size", square);
    expect(std::abs(shared - 0.7) < 0.04, "and carries over", shared);
    expect(std::abs(learnt) < 0.04, "but not in the action that is learnt from", learnt);
    expect(apart < 1e-5, "and the noise kept is the noise played", apart);
}

} // namespace

int main() {
    smooths();
    gradient(false);
    gradient(true);
    skips_zeros();
    shared();
    learns();
    return failures == 0 ? 0 : 1;
}
