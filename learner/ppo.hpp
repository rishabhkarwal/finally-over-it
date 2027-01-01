#pragma once

// PPO on the CPU: Gaussian policy and value MLPs over BLAS, the reference later GPU learners are checked against

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <numbers>
#include <numeric>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include "blocks.hpp"
#include "half.hpp"
#include "sparse.hpp"

#ifdef __APPLE__
#include <Accelerate/Accelerate.h>
#else
// some distributions ship a cblas.h with no C++ guard
extern "C" {
#include <cblas.h>
}
#endif

namespace goi {

struct PpoConfig {
    int inputs;
    int actions;
    int hidden = 256;
    int epochs = 4;
    int minibatch = 16384;
    float learning_rate = 3e-4F;
    float gamma = 0.995F;
    float lambda = 0.95F;
    float clip = 0.2F;
    float entropy = 1e-3F;
    float smooth = 0.0F; // how much of an action's noise carries over to the next, below 1
    float value_weight = 0.5F;
    float max_grad_norm = 0.5F;
    float target_kl = 0.03F;
    float limit = 4.0F; // the env clamps actions here, so a mean far past it leaves noise nothing to try
#ifdef __APPLE__
    // Accelerate's matrix unit is faster: 43,300 actions/s against 34,000 on an M1 Max
    bool halves = false;
#else
    bool halves = true; // multiply in half precision where the processor can; weights and updates stay in 32 bits
#endif
    float bound = 0.0F; // weight of the pull that brings such a mean back
};

// two ReLU layers and a linear head; the parameters live in one flat array owned by the caller
struct Mlp {
    int in;
    int hidden;
    int out;
#ifdef __APPLE__
    float skip_below = 0.0F; // Accelerate's matrix unit is left to multiply the zeros
#else
    // skip the zeros of a layer with a smaller share of its values on than this:
    //   ms for 512³   7%   31%   45%   60%   BLAS
    //   AVX-512      0.54  1.29  1.72  2.17  2.56
    //   AVX2         0.56  1.34  1.80  2.31  2.48
    //   NEON         1.59  4.08  5.58  7.13  6.84
    float skip_below = 0.5F;
#endif
    bool halves = false;

    struct Work {
        std::vector<float> h1, h2, y, d1, d2;
        sparse::Scratch scratch;
        half::Scratch halves;
    };

    [[nodiscard]] std::size_t size() const {
        return area(in + 1, hidden) + area(hidden + 1, hidden) + area(hidden + 1, out);
    }

    void init(float *p, std::mt19937_64 &rng, float head_gain) const {
        const auto layer = [&](int from, int to, float gain) {
            std::normal_distribution<float> normal(0.0F, gain / std::sqrt(static_cast<float>(from)));
            std::generate_n(p, area(from, to), [&] { return normal(rng); });
            std::fill_n(p + area(from, to), to, 0.0F);
            p += area(from + 1, to);
        };
        layer(in, hidden, std::numbers::sqrt2_v<float>);
        layer(hidden, hidden, std::numbers::sqrt2_v<float>);
        layer(hidden, out, head_gain);
    }

    void forward(const float *p, const float *x, int n, Work &w) const {
        const float *second = p + area(in + 1, hidden);
        affine(p, x, n, in, hidden, w.h1, w);
        relu(w.h1);
        affine(second, w.h1.data(), n, hidden, hidden, w.h2, w);
        relu(w.h2);
        affine(second + area(hidden + 1, hidden), w.h2.data(), n, hidden, out, w.y, w);
    }

    // adds the gradient of a loss whose derivative by the outputs is dy
    void backward(const float *p, const float *x, const float *dy, int n, Work &w, float *grad) const {
        const std::size_t second = area(in + 1, hidden);
        const std::size_t head = second + area(hidden + 1, hidden);
        add_layer_grad(w.h2.data(), dy, n, hidden, out, grad + head, w);
        pull_back(p + head, dy, n, hidden, out, w.h2, w.d2, w);
        add_layer_grad(w.h1.data(), w.d2.data(), n, hidden, hidden, grad + second, w);
        pull_back(p + second, w.d2.data(), n, hidden, hidden, w.h1, w.d1, w);
        add_layer_grad(x, w.d1.data(), n, in, hidden, grad, w);
    }

    // writes a smaller net's numbers into this one's; the weights from added inputs and nodes to its nodes become 0
    // Adam's variances take their layer's mean there instead: from 0, every added weight would jump 3 learning rates
    void graft(const Mlp &small, const float *from, float *to, bool variances = false) const {
        const auto layer = [&](int old_in, int old_out, int now_in, int now_out) {
            const std::size_t olds = area(old_in + 1, old_out);
            const float fresh = variances ? std::accumulate(from, from + olds, 0.0F) / static_cast<float>(olds) : 0.0F;
            if (variances) {
                std::fill_n(to, area(now_in + 1, now_out), fresh);
            }
            for (int i = 0; i < now_in; i++) {
                float *row = to + area(i, now_out);
                i < old_in ? std::copy_n(from + area(i, old_out), old_out, row) : std::fill_n(row, old_out, fresh);
            }
            std::copy_n(from + area(old_in, old_out), old_out, to + area(now_in, now_out)); // the biases
            from += olds;
            to += area(now_in + 1, now_out);
        };
        layer(small.in, small.hidden, in, hidden);
        layer(small.hidden, small.hidden, hidden, hidden);
        layer(small.hidden, small.out, hidden, out);
    }

  private:
    static std::size_t area(int a, int b) { return static_cast<std::size_t>(a) * b; }
    static void relu(std::vector<float> &h) {
        for (float &v : h) {
            v = std::max(v, 0.0F);
        }
    }
    void add_product(const float *x, const float *w, int n, int from, int to, float *y, Work &work) const {
        halves ? half::add_product(x, w, n, from, to, y, work.halves)
               : sparse::add_product(x, w, n, from, to, y, work.scratch);
    }
    // whether our own product beats BLAS for n × width values and `other` columns; the head is too narrow
    [[nodiscard]] bool skips(const float *x, int n, int width, int other) const {
        const auto all = static_cast<std::ptrdiff_t>(area(n, width));
        return std::min(width, other) >= sparse::COLUMNS / 2 &&
               (halves ||
                static_cast<float>(all - std::count(x, x + all, 0.0F)) < skip_below * static_cast<float>(all));
    }
    void affine(const float *p, const float *x, int n, int from, int to, std::vector<float> &y, Work &work) const {
        y.resize(area(n, to));
        for (int i = 0; i < n; i++) {
            std::copy_n(p + area(from, to), to, y.data() + area(i, to));
        }
        if (skips(x, n, from, to)) {
            add_product(x, p, n, from, to, y.data(), work);
            return;
        }
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, n, to, from, 1.0F, x, from, p, to, 1.0F, y.data(), to);
    }
    void add_layer_grad(const float *x, const float *dy, int n, int from, int to, float *grad, Work &work) const {
        if (skips(dy, n, to, from)) {
            sparse::Scratch &scratch = work.scratch;
            scratch.sum.assign(area(to, from), 0.0F);
            add_product(sparse::flip(dy, n, to, scratch.left), x, to, n, from, scratch.sum.data(), work);
            const float *sum = sparse::flip(scratch.sum.data(), to, from, scratch.right);
            cblas_saxpy(static_cast<int>(area(from, to)), 1.0F, sum, 1, grad, 1);
        } else {
            cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, from, to, n, 1.0F, x, from, dy, to, 1.0F, grad, to);
        }
        // row by row through BLAS: the compiler cannot vectorise this loop while grad may alias dy
        for (int i = 0; i < n; i++) {
            cblas_saxpy(to, 1.0F, dy + area(i, to), 1, grad + area(from, to), 1);
        }
    }
    void pull_back(const float *p, const float *dy, int n, int from, int to, const std::vector<float> &h,
                   std::vector<float> &dx, Work &work) const {
        if (skips(dy, n, to, from)) {
            dx.assign(area(n, from), 0.0F);
            add_product(dy, sparse::flip(p, from, to, work.scratch.right), n, to, from, dx.data(), work);
        } else {
            dx.resize(area(n, from));
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, n, from, to, 1.0F, dy, to, p, to, 0.0F, dx.data(),
                        from);
        }
        // a product, because a choice here compiles to a branch the CPU mispredicts for half the units
        std::transform(dx.begin(), dx.end(), h.begin(), dx.begin(),
                       [](float d, float v) { return d * static_cast<float>(v > 0.0F); });
    }
};

// steps × envs samples, step-major; `next_value` is what follows a step inside its episode, 0 when it ended for good
struct Rollout {
    int steps;
    int envs;
    std::vector<float> x, action, logp, value, reward, next_value;
    std::vector<float> eager; // times the entropy bonus of each sample
    std::vector<std::uint8_t> done;

    Rollout(int step_count, int env_count, const PpoConfig &c) : steps(step_count), envs(env_count) {
        const std::size_t n = static_cast<std::size_t>(steps) * envs;
        x.resize(n * c.inputs);
        action.resize(n * c.actions);
        for (auto *v : {&logp, &value, &reward, &next_value}) {
            v->resize(n);
        }
        eager.assign(n, 1.0F);
        done.resize(n);
    }
};

struct PpoStats {
    float policy_loss = 0;
    float value_loss = 0;
    float kl = 0;
    float clipped = 0;
    float log_std = 0;
    int updates = 0;
};

class Ppo {
  public:
    PpoConfig config;
    Mlp policy;
    Mlp critic;
    std::vector<float> params; // policy (means, then spreads), then critic
    std::mt19937_64 rng;

    Ppo(const PpoConfig &c, std::uint64_t seed)
        : config(c), policy{c.inputs, c.hidden, 2 * c.actions}, critic{c.inputs, c.hidden, 1}, rng(seed),
          seen_(c.inputs, 0.0), mean_(c.inputs, 0.0), square_(c.inputs, 1.0) {
        policy.halves = critic.halves = c.halves && half::READY;
        params.resize(policy.size() + critic.size());
        policy.init(params.data(), rng, 0.01F);
        critic.init(params.data() + policy.size(), rng, 1.0F);
        moment_.resize(params.size());
        variance_.resize(params.size());
    }

    virtual ~Ppo() = default;

    // running mean and spread of the raw inputs, kept with the network since it only makes sense with them
    void observe(const float *raw, int n) {
        const auto inputs = static_cast<std::size_t>(config.inputs);
        // each block's sum, then sum of squares, added up in order so the core count does not change the bits
        std::vector<double> part(static_cast<std::size_t>((n + BLOCK - 1) / BLOCK) * 2 * inputs);
        in_blocks(n, [&](int from, int to, int) {
            double *sum = &part[static_cast<std::size_t>(from / BLOCK) * 2 * inputs];
            double *squares = sum + inputs;
            for (std::size_t i = from; i < static_cast<std::size_t>(to); i++) {
                for (std::size_t k = 0; k < inputs; k++) {
                    const double q = raw[i * inputs + k];
                    sum[k] += q;
                    squares[k] += q * q;
                }
            }
        });
        for (std::size_t k = 2 * inputs; k < part.size(); k++) {
            part[k % (2 * inputs)] += part[k];
        }
        const std::span<const double> all(part);
        absorb(all.first(inputs), all.subspan(inputs, inputs), n);
    }

    // takes in n samples from each input's sum and sum of squares
    void absorb(std::span<const double> sum, std::span<const double> squares, int n) {
        if (teacher_ != nullptr) {
            return;
        }
        for (std::size_t k = 0; k < sum.size(); k++) {
            seen_[k] += n;
            const double share = n / seen_[k];
            mean_[k] += (sum[k] / n - mean_[k]) * share;
            square_[k] += (squares[k] / n - square_[k]) * share;
        }
    }
    // each input's mean, and one over its spread
    std::pair<std::vector<float>, std::vector<float>> scaling() const {
        std::vector<float> centre(mean_.size()), scale(mean_.size());
        for (std::size_t k = 0; k < centre.size(); k++) {
            centre[k] = static_cast<float>(mean_[k]);
            const double spread = std::max(square_[k] - mean_[k] * mean_[k], 0.0);
            scale[k] = static_cast<float>(1.0 / std::sqrt(spread + 1e-4));
        }
        return {centre, scale};
    }

    void normalise(const float *raw, int n, float *x) const {
        const auto inputs = static_cast<std::size_t>(config.inputs);
        const auto [centre, scale] = scaling();
        const float *middle = centre.data();
        const float *by = scale.data();
        in_blocks(n, [=](int from, int to, int) {
            for (std::size_t i = from; i < static_cast<std::size_t>(to); i++) {
                for (std::size_t k = 0; k < inputs; k++) {
                    x[i * inputs + k] = std::clamp((raw[i * inputs + k] - middle[k]) * by[k], -10.0F, 10.0F);
                }
            }
        });
    }

    // a known climb to copy: its raw inputs and actions join every minibatch, pulling the policy's mean towards them
    void demonstrate(std::vector<float> raw, std::vector<float> action, float weight) {
        demo_raw_ = std::move(raw);
        demo_action_ = std::move(action);
        demo_weight_ = weight;
    }

    // learn from another net's answers instead of the reward; it reads this net's inputs, so their scaling is shared
    // and holds still; the teacher must outlive this net
    void learn_from(const Ppo &teacher) {
        check(teacher.config.inputs == config.inputs && teacher.config.actions == config.actions,
              "the teacher sees other inputs");
        seen_ = teacher.seen_;
        mean_ = teacher.mean_;
        square_ = teacher.square_;
        teacher_ = &teacher;
    }

    // samples actions for n normalised inputs, or takes the mean when `greedy`
    void act(const float *x, int n, float *action, float *logp, float *value, bool greedy = false,
             float *noise = nullptr) {
        outputs_.resize(static_cast<std::size_t>(n) * policy.out);
        answer(policy, params.data(), x, n, outputs_.data());
        sample(outputs_.data(), n, action, logp, greedy, rng, noise);
        values(x, n, value);
    }
    // draws actions from n rows of policy outputs
    // `noise` holds two numbers an action: the noise carried over, and what to add to the action before playing it
    // the action itself holds only the fresh draw, since that is all the policy chose at this step
    void sample(const float *outputs, int n, float *action, float *logp, bool greedy, std::mt19937_64 &random,
                float *noise = nullptr) const {
        std::normal_distribution<float> normal;
        const float fresh = std::sqrt(1 - config.smooth * config.smooth);
        for (int i = 0; i < n; i++) {
            const float *y = outputs + static_cast<std::size_t>(i) * policy.out;
            float lp = 0;
            for (int a = 0; a < config.actions; a++) {
                const float z = greedy ? 0.0F : normal(random);
                const float spread = log_std(y[config.actions + a]);
                if (noise != nullptr) {
                    float *carried = noise + static_cast<std::ptrdiff_t>(i * config.actions + a) * 2;
                    carried[0] = config.smooth * carried[0] + fresh * z;
                    carried[1] = (carried[0] - z) * std::exp(spread);
                }
                action[i * config.actions + a] = y[a] + z * std::exp(spread);
                lp -= 0.5F * z * z + spread + HALF_LOG_TWO_PI;
            }
            logp[i] = lp;
        }
    }
    void values(const float *x, int n, float *value) { answer(critic, params.data() + policy.size(), x, n, value); }

    // generalised advantage estimates, and the returns the critic learns
    void advantages(const Rollout &r, std::vector<float> &advantage, std::vector<float> &target) const {
        advantage.resize(r.value.size());
        target.resize(r.value.size());
        for (int t = r.steps - 1; t >= 0; t--) {
            for (int e = 0; e < r.envs; e++) {
                const int i = t * r.envs + e;
                const float later = t + 1 == r.steps || r.done[i] != 0 ? 0.0F : advantage[i + r.envs];
                const float delta = r.reward[i] + config.gamma * r.next_value[i] - r.value[i];
                advantage[i] = delta + config.gamma * config.lambda * later;
                target[i] = advantage[i] + r.value[i];
            }
        }
    }

    PpoStats update(const Rollout &r) {
        const int n = r.steps * r.envs;
        std::vector<float> advantage, target;
        advantages(r, advantage, target);
        std::vector<int> order(n);
        std::iota(order.begin(), order.end(), 0);
        PpoStats total;
        std::vector<float> grad(params.size());
        const std::vector<float> demo = demo_inputs();
        for (int epoch = 0; epoch < config.epochs; epoch++) {
            std::shuffle(order.begin(), order.end(), rng);
            for (int at = 0; at + config.minibatch <= n; at += config.minibatch) {
                gather(r, advantage, target, std::span(order).subspan(at, config.minibatch));
                append(demo);
                if (teacher_ != nullptr) {
                    batch_.taught.resize(static_cast<std::size_t>(batch_.n) * policy.out);
                    answer(teacher_->policy, teacher_->params.data(), batch_.x.data(), batch_.n, batch_.taught.data());
                }
                std::fill(grad.begin(), grad.end(), 0.0F);
                PpoStats s;
                loss(batch_, &s, grad.data());
                // the policy has moved too far from the data to trust this rollout further
                if (teacher_ == nullptr && s.kl > config.target_kl) {
                    return mean_of(total);
                }
                adam(grad);
                add(total, s);
            }
        }
        return mean_of(total);
    }

    struct Batch {
        int n; // samples; the rows after them are the demonstration, with inputs and actions only
        std::vector<float> x, action, logp, advantage, target;
        int demos = 0;
        std::vector<float> taught{}; // the teacher's outputs, if there is one
        std::vector<float> eager{};  // times the entropy bonus of each sample; empty is 1
    };
    struct Loss {
        float policy, value, kl, clipped, entropy;
    };
    // one sample of a batch of n: losses, then d/dy and d/dvalue; no allocation, so a GPU kernel can run it
    static Loss sample_loss(const PpoConfig &c, int n, const float *y, float value, const float *action, float logp,
                            float advantage, float target, float eager, float *dy, float &dvalue) {
        float lp = 0;
        float entropy = 0;
        for (int a = 0; a < c.actions; a++) {
            const float spread = log_std(y[c.actions + a]);
            const float z = (action[a] - y[a]) * std::exp(-spread);
            lp -= 0.5F * z * z + spread + HALF_LOG_TWO_PI;
            entropy += spread;
        }
        const float log_ratio = lp - logp;
        const float ratio = std::exp(log_ratio);
        const float free = ratio * advantage;
        const float held = std::clamp(ratio, 1.0F - c.clip, 1.0F + c.clip) * advantage;
        const float dlp = free <= held ? -free : 0.0F;
        const auto count = static_cast<float>(n);
        for (int a = 0; a < c.actions; a++) {
            const float inverse = std::exp(-log_std(y[c.actions + a]));
            const float z = (action[a] - y[a]) * inverse;
            const float bend = std::tanh(y[c.actions + a]);
            dy[a] = dlp * z * inverse / count;
            dy[c.actions + a] =
                (dlp * (z * z - 1.0F) - c.entropy * eager) * SPREAD_REACH * (1.0F - bend * bend) / count;
        }
        float outside = 0;
        for (int a = 0; a < c.actions; a++) {
            const float past = y[a] - std::clamp(y[a], -c.limit, c.limit);
            outside += 0.5F * c.bound * past * past;
            dy[a] += c.bound * past / count;
        }
        const float error = value - target;
        dvalue = c.value_weight * error / count;
        // the plain bonus is taken off the mean, so that the log shows the spread itself
        const float extra = c.entropy * (eager - 1.0F) * entropy;
        return {outside - std::min(free, held) - extra, 0.5F * error * error, ratio - 1.0F - log_ratio,
                std::abs(ratio - 1.0F) > c.clip ? 1.0F : 0.0F, entropy};
    }

    // one sample of a batch of n under a teacher: how far its action distribution is from ours, instead of the policy
    // loss; the critic learns as before
    static Loss taught_loss(const PpoConfig &c, int n, const float *y, float value, const float *teacher, float target,
                            float *dy, float &dvalue) {
        const auto count = static_cast<float>(n);
        float kl = 0;
        float entropy = 0;
        for (int a = 0; a < c.actions; a++) {
            const float spread = log_std(y[c.actions + a]);
            const float wanted = log_std(teacher[c.actions + a]);
            const float inverse = std::exp(-spread);
            const float gap = (y[a] - std::clamp(teacher[a], -c.limit, c.limit)) * inverse;
            const float ratio = std::exp(wanted - spread);
            const float square = ratio * ratio + gap * gap;
            const float bend = std::tanh(y[c.actions + a]);
            kl += spread - wanted + 0.5F * (square - 1.0F);
            entropy += spread;
            dy[a] = gap * inverse / count;
            dy[c.actions + a] = (1.0F - square) * SPREAD_REACH * (1.0F - bend * bend) / count;
        }
        const float error = value - target;
        dvalue = c.value_weight * error / count;
        return {kl, 0.5F * error * error, kl, 0.0F, entropy};
    }

    // one demonstrated action: half the squared distance of the mean, whatever the spread
    static float demo_loss(const PpoConfig &c, float weight, const float *y, const float *action, float *dy) {
        float loss = 0;
        for (int a = 0; a < c.actions; a++) {
            const float gap = y[a] - action[a];
            loss += 0.5F * weight * gap * gap;
            dy[a] = weight * gap;
            dy[c.actions + a] = 0;
        }
        return loss;
    }

    // the mean loss over a batch, and its gradient if `grad` is given
    virtual double loss(const Batch &b, PpoStats *stats, float *grad) {
        return mean_loss(b, learn(b, 0, b.n + b.demos, grad), stats);
    }

    // written beside the target and renamed, so a crash never leaves half a checkpoint
    void save(const std::string &path) {
        const std::string part = path + ".part";
        {
            const File f = open(part, "wb");
            each([&](void *p, std::size_t bytes) { check(std::fwrite(p, 1, bytes, f.get()) == bytes, part); });
            check(std::fflush(f.get()) == 0, part);
        }
        check(std::rename(part.c_str(), path.c_str()) == 0, path);
    }
    static int width_of(const std::string &path) {
        const File f = open(path, "rb");
        Header h{};
        check(std::fread(&h, sizeof h, 1, f.get()) == 1, path);
        return h.hidden;
    }
    // a net with fewer inputs or narrower layers also loads: what this one has more of starts with no effect
    void load(const std::string &path) {
        const File f = open(path, "rb");
        const auto read = [&](void *p, std::size_t bytes) { check(std::fread(p, 1, bytes, f.get()) == bytes, path); };
        Header h{};
        read(&h, sizeof h);
        check((h.version == 2 || h.version == 3) && h.actions == config.actions && h.inputs > 0 &&
                  h.inputs <= config.inputs && h.hidden > 0 && h.hidden <= config.hidden,
              path + ": a checkpoint of another network");
        const auto inputs = static_cast<std::size_t>(h.inputs);
        read(&step_, sizeof step_);
        // version 2 kept one count for all inputs
        read(seen_.data(), (h.version == 2 ? 1 : inputs) * sizeof(double));
        if (h.version == 2) {
            std::fill_n(seen_.begin(), inputs, seen_[0]);
        }
        read(mean_.data(), inputs * sizeof(double));
        read(square_.data(), inputs * sizeof(double));
        const Mlp small_policy{h.inputs, h.hidden, policy.out};
        const Mlp small_critic{h.inputs, h.hidden, 1};
        std::vector<float> small(small_policy.size() + small_critic.size());
        for (auto *v : {&params, &moment_, &variance_}) {
            read(small.data(), small.size() * sizeof(float));
            if (v != &params) {
                std::fill(v->begin(), v->end(), 0.0F);
            }
            policy.graft(small_policy, small.data(), v->data(), v == &variance_);
            critic.graft(small_critic, small.data() + small_policy.size(), v->data() + policy.size(), v == &variance_);
        }
        check(std::fgetc(f.get()) == EOF, path + ": longer than its network");
    }

  protected:
    static constexpr float HALF_LOG_TWO_PI = 0.918938533F;
    // spread per state (e^-3 to e^0.5), so precise stretches do not stop exploration at hard ones
    static constexpr float SPREAD_CENTRE = -1.25F;
    static constexpr float SPREAD_REACH = 1.75F;
    static float log_std(float y) { return SPREAD_CENTRE + SPREAD_REACH * std::tanh(y); }

    struct Close {
        void operator()(std::FILE *f) const { std::fclose(f); }
    };
    using File = std::unique_ptr<std::FILE, Close>;
    struct Header {
        std::int32_t version, inputs, actions, hidden;
    };

    std::vector<double> seen_, mean_, square_; // samples behind each input's mean and mean square
    std::vector<float> moment_, variance_;
    std::int64_t step_ = 0;
    Header header_{3, config.inputs, config.actions, config.hidden};
    // one core's scratch
    struct Worker {
        Mlp::Work policy, critic;
        std::vector<float> dpolicy, dvalue;
    };
    struct Sum {
        double policy = 0, value = 0, kl = 0, clipped = 0, entropy = 0, copied = 0;
        void add(const Sum &s) {
            policy += s.policy;
            value += s.value;
            kl += s.kl;
            clipped += s.clipped;
            entropy += s.entropy;
            copied += s.copied;
        }
    };
    // the losses and gradient of one part of a batch
    struct Part {
        Sum sum;
        std::vector<float> grad;
    };
    static constexpr int PARTS = 32;
    std::vector<Worker> crew_;
    std::vector<Part> parts_;
    std::vector<float> outputs_;
    Batch batch_;
    std::vector<float> demo_raw_, demo_action_;
    float demo_weight_ = 0;
    const Ppo *teacher_ = nullptr;

    // losses of rows from..to and their derivatives by the outputs; every pointer but the batch's is at row `from`
    void score(const Batch &b, int from, int to, const float *y, const float *value, float *dy, float *dvalue,
               Sum &sum) const {
        for (int i = from; i < to; i++, y += policy.out, dy += policy.out, value++, dvalue++) {
            const auto at = static_cast<std::size_t>(i);
            const float *action = &b.action[at * config.actions];
            if (i >= b.n) {
                sum.copied += demo_loss(config, demo_weight_ / static_cast<float>(b.demos), y, action, dy);
                *dvalue = 0.0F;
                continue;
            }
            const Loss s =
                b.taught.empty()
                    ? sample_loss(config, b.n, y, *value, action, b.logp[at], b.advantage[at], b.target[at],
                                  b.eager.empty() ? 1.0F : b.eager[at], dy, *dvalue)
                    : taught_loss(config, b.n, y, *value, &b.taught[at * policy.out], b.target[at], dy, *dvalue);
            sum.add({s.policy, s.value, s.kl, s.clipped, s.entropy});
        }
    }
    double mean_loss(const Batch &b, const Sum &sum, PpoStats *stats) const {
        if (stats != nullptr) {
            *stats = {static_cast<float>(sum.policy / b.n),
                      static_cast<float>(sum.value / b.n),
                      static_cast<float>(sum.kl / b.n),
                      static_cast<float>(sum.clipped / b.n),
                      static_cast<float>(sum.entropy / b.n / config.actions),
                      1};
        }
        const double spread = b.taught.empty() ? config.entropy * sum.entropy : 0.0;
        return (sum.policy + config.value_weight * sum.value - spread) / b.n + sum.copied;
    }

    // the summed losses of rows start..end on the processor; adds their gradient if `grad` is given
    Sum learn(const Batch &b, int start, int end, float *grad) {
        const int rows = end - start;
        if (rows == 0) {
            return {};
        }
        hire(crew_for(rows));
        // a fixed split, summed in order: the same batch gives the same bits whichever core takes which part
        const int size = BLOCK * ((rows + BLOCK * PARTS - 1) / (BLOCK * PARTS));
        parts_.resize((rows + size - 1) / size);
        const auto learn_block = [&](int from, int to, Worker &w, Part &part) {
            const float *x = &b.x[static_cast<std::size_t>(from) * config.inputs];
            const int samples = std::clamp(b.n - from, 0, to - from); // the demonstration has no value to learn
            policy.forward(params.data(), x, to - from, w.policy);
            if (samples > 0) {
                critic.forward(params.data() + policy.size(), x, samples, w.critic);
            }
            w.dpolicy.resize(static_cast<std::size_t>(to - from) * policy.out);
            w.dvalue.resize(to - from);
            score(b, from, to, w.policy.y.data(), w.critic.y.data(), w.dpolicy.data(), w.dvalue.data(), part.sum);
            if (grad != nullptr) {
                policy.backward(params.data(), x, w.dpolicy.data(), to - from, w.policy, part.grad.data());
                if (samples > 0) {
                    critic.backward(params.data() + policy.size(), x, w.dvalue.data(), samples, w.critic,
                                    part.grad.data() + policy.size());
                }
            }
        };
        const auto learn_part = [&](int first, int last, int worker) {
            Part &part = parts_[static_cast<std::size_t>(first / size)];
            part.sum = {};
            part.grad.assign(grad != nullptr ? params.size() : 0, 0.0F);
            for (int from = first; from < last; from += BLOCK) {
                learn_block(start + from, start + std::min(last, from + BLOCK), crew_[static_cast<std::size_t>(worker)],
                            part);
            }
        };
        in_blocks(rows, learn_part, size);
        Sum sum;
        for (const Part &part : parts_) {
            sum.add(part.sum);
            if (grad != nullptr) {
                cblas_saxpy(static_cast<int>(params.size()), 1.0F, part.grad.data(), 1, grad, 1);
            }
        }
        return sum;
    }
    void hire(int count) {
        if (crew_.size() < static_cast<std::size_t>(count)) {
            crew_.resize(count);
        }
    }
    // a net's outputs for n rows
    virtual void answer(const Mlp &net, const float *p, const float *x, int n, float *y) {
        hire(crew_for(n));
        in_blocks(n, [&](int from, int to, int worker) {
            Mlp::Work &w = crew_[static_cast<std::size_t>(worker)].policy;
            net.forward(p, x + static_cast<std::size_t>(from) * net.in, to - from, w);
            std::copy_n(w.y.data(), static_cast<std::size_t>(to - from) * net.out,
                        y + static_cast<std::size_t>(from) * net.out);
        });
    }

    static void check(bool ok, const std::string &what) {
        if (!ok) {
            throw std::runtime_error("ppo checkpoint " + what);
        }
    }
    static File open(const std::string &path, const char *mode) {
        File f(std::fopen(path.c_str(), mode));
        check(f != nullptr, path + ": cannot open");
        return f;
    }
    // every number a run needs to go on, in file order
    template <class F> void each(const F &f) {
        f(&header_, sizeof header_);
        f(&step_, sizeof step_);
        for (auto *v : {&seen_, &mean_, &square_}) {
            f(v->data(), v->size() * sizeof(double));
        }
        for (auto *v : {&params, &moment_, &variance_}) {
            f(v->data(), v->size() * sizeof(float));
        }
    }
    [[nodiscard]] std::vector<float> demo_inputs() const {
        std::vector<float> x(demo_raw_.size());
        normalise(demo_raw_.data(), static_cast<int>(x.size()) / config.inputs, x.data());
        return x;
    }
    void append(const std::vector<float> &demo) {
        batch_.demos = static_cast<int>(demo.size()) / config.inputs;
        batch_.x.insert(batch_.x.end(), demo.begin(), demo.end());
        batch_.action.insert(batch_.action.end(), demo_action_.begin(), demo_action_.end());
    }
    static void add(PpoStats &total, const PpoStats &s) {
        total.policy_loss += s.policy_loss;
        total.value_loss += s.value_loss;
        total.kl += s.kl;
        total.clipped += s.clipped;
        total.log_std += s.log_std;
        total.updates++;
    }
    static PpoStats mean_of(PpoStats s) {
        const auto n = static_cast<float>(std::max(s.updates, 1));
        return {s.policy_loss / n, s.value_loss / n, s.kl / n, s.clipped / n, s.log_std / n, s.updates};
    }

    void gather(const Rollout &r, const std::vector<float> &advantage, const std::vector<float> &target,
                std::span<const int> pick) {
        const int n = static_cast<int>(pick.size());
        batch_.n = n;
        batch_.x.resize(static_cast<std::size_t>(n) * config.inputs);
        batch_.action.resize(static_cast<std::size_t>(n) * config.actions);
        for (auto *v : {&batch_.logp, &batch_.advantage, &batch_.target, &batch_.eager}) {
            v->resize(n);
        }
        const auto [mean, scale] = spread_of(advantage, pick);
        in_blocks(n, [&, mean = mean, scale = scale](int first, int last, int) {
            for (int i = first; i < last; i++) {
                const auto from = static_cast<std::size_t>(pick[i]);
                std::copy_n(&r.x[from * config.inputs], config.inputs,
                            &batch_.x[static_cast<std::size_t>(i) * config.inputs]);
                std::copy_n(&r.action[from * config.actions], config.actions,
                            &batch_.action[static_cast<std::size_t>(i) * config.actions]);
                batch_.logp[i] = r.logp[from];
                batch_.target[i] = target[from];
                batch_.eager[i] = r.eager[from];
                batch_.advantage[i] = static_cast<float>((advantage[from] - mean) * scale);
            }
        });
    }
    // the mean of the picked advantages, and one over their standard deviation
    static std::pair<double, double> spread_of(const std::vector<float> &advantage, std::span<const int> pick) {
        double sum = 0;
        double squares = 0;
        for (const int i : pick) {
            sum += advantage[i];
            squares += double(advantage[i]) * advantage[i];
        }
        const auto n = static_cast<double>(pick.size());
        const double mean = sum / n;
        return {mean, 1.0 / std::sqrt(std::max(squares / n - mean * mean, 0.0) + 1e-8)};
    }

    void adam(std::vector<float> &grad) {
        double norm = 0;
        for (const float g : grad) {
            norm += double(g) * g;
        }
        const AdamStep step = next_step(std::sqrt(norm));
        for (std::size_t i = 0; i < params.size(); i++) {
            step.apply(params[i], moment_[i], variance_[i], grad[i]);
        }
    }
    struct AdamStep {
        float rate, shrink, first, second;
        void apply(float &p, float &moment, float &variance, float grad) const {
            const float g = grad * shrink;
            moment += 0.1F * (g - moment);
            variance += 0.001F * (g * g - variance);
            p -= rate * (moment / first) / (std::sqrt(variance / second) + 1e-5F);
        }
    };
    // counts a step and clips by the gradient's norm
    AdamStep next_step(double norm) {
        if (!std::isfinite(norm)) {
            throw std::runtime_error("ppo: the gradient is not finite");
        }
        step_++;
        const auto steps = static_cast<float>(step_);
        return {config.learning_rate, static_cast<float>(std::min(1.0, config.max_grad_norm / (norm + 1e-6))),
                1.0F - std::pow(0.9F, steps), 1.0F - std::pow(0.999F, steps)};
    }
};

} // namespace goi
