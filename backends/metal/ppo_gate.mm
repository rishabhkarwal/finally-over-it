// the GPU learner against the processor's: outputs, losses and gradients of the same batches
#include "ppo_metal.hpp"

namespace {
int failures = 0;
void expect(bool ok, const char *what, double got) {
    std::printf("%s %s: %g\n", ok ? "ok  " : "FAIL", what, got);
    failures += ok ? 0 : 1;
}
double apart(const std::vector<float> &a, const std::vector<float> &b) {
    double error = 0;
    double size = 0;
    for (std::size_t i = 0; i < a.size(); i++) {
        const double gap = static_cast<double>(a[i]) - b[i];
        error += gap * gap;
        size += static_cast<double>(b[i]) * b[i];
    }
    return std::sqrt(error / size);
}
struct Pair {
    goi::Ppo cpu;
    PpoMetal gpu;
    explicit Pair(const goi::PpoConfig &c) : cpu(c, 3), gpu(c, 3) {
        // the first layers' spread everywhere, or the policy's head is too small to test what lies under it
        std::normal_distribution<float> normal(0.0F, 0.05F);
        for (float &p : cpu.params) {
            p = normal(cpu.rng);
        }
        gpu.params = cpu.params;
        cpu.demonstrate({}, {}, 0.7F);
        gpu.demonstrate({}, {}, 0.7F);
    }
    void compare(const char *what, int samples, int demos, bool taught) {
        const goi::PpoConfig &c = cpu.config;
        std::normal_distribution<float> normal;
        const auto draw = [&](int n, int width) {
            std::vector<float> v(static_cast<std::size_t>(n) * width);
            std::generate(v.begin(), v.end(), [&] { return normal(cpu.rng); });
            return v;
        };
        const int rows = samples + demos;
        goi::Ppo::Batch b{
            samples, draw(rows, c.inputs), draw(rows, c.actions), draw(samples, 1), draw(samples, 1), draw(samples, 1),
            demos};
        // as in training: the net's own actions, from weights a little older
        std::vector<float> value(rows), right_value(rows);
        cpu.act(b.x.data(), samples, b.action.data(), b.logp.data(), value.data());
        for (float &l : b.logp) {
            l += 0.1F * normal(cpu.rng);
        }
        if (taught) {
            b.taught = draw(samples, 2 * c.actions);
        }
        std::vector<float> want(cpu.params.size()), got(cpu.params.size());
        goi::PpoStats s, t;
        const double right = cpu.loss(b, &s, want.data());
        const double loss = gpu.loss(b, &t, got.data());
        std::printf("%s, %d samples, %d demonstrated\n", what, samples, demos);
        expect(std::abs(loss - right) < 1e-5 * std::abs(right), "  loss, relative error", (loss - right) / right);
        // rounding alone switches a few nodes near zero: the processor's own gradient, its inputs off by 3e-7
        goi::Ppo::Batch nudged = b;
        for (float &x : nudged.x) {
            x *= 1.0F + 3e-7F * normal(cpu.rng);
        }
        std::vector<float> rounded(want.size());
        cpu.loss(nudged, nullptr, rounded.data());
        expect(apart(rounded, want) < 1e-3, "  the processor's own rounding", apart(rounded, want));
        expect(apart(got, want) < 1e-5 + 2 * apart(rounded, want), "  gradient, relative error", apart(got, want));
        cpu.values(b.x.data(), rows, right_value.data());
        gpu.values(b.x.data(), rows, value.data());
        gpu.values(b.x.data(), 0, value.data()); // as when no world needs a value
        expect(apart(value, right_value) < 1e-5, "  values, relative error", apart(value, right_value));
    }
};
} // namespace

int main() {
    Pair small({.inputs = 5, .actions = 2, .hidden = 24, .entropy = 0.01F});
    small.compare("small net", 9000, 100, false); // the last piece is part full
    Pair full({.inputs = 256, .actions = 2, .hidden = 512, .entropy = 0.01F});
    full.compare("full net", 3000, 0, false);
    full.compare("full net", 131072, 0, false);
    full.compare("full net", 40000, 3000, false); // fewer rows than the memory holds
    full.compare("full net under a teacher", 20000, 0, true);
    return failures == 0 ? 0 : 1;
}
