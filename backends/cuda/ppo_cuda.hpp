// the learner on an NVIDIA card: goi::Ppo's network, losses and checkpoints, with the matrix work in cuBLAS
// host copies of the weights are only current after pull(), which save() calls
#pragma once
#include <deque>
#include <cublas_v2.h>
#pragma clang force_cuda_host_device begin
#include "ppo.hpp"
#pragma clang force_cuda_host_device end
#define CB(x)                                                                                                          \
    do {                                                                                                               \
        cublasStatus_t e = (x);                                                                                        \
        if (e != CUBLAS_STATUS_SUCCESS) {                                                                              \
            std::printf("%s:%d %s: %s\n", __FILE__, __LINE__, #x, cublasGetStatusString(e));                           \
            std::exit(1);                                                                                              \
        }                                                                                                              \
    } while (0)

template <class F> __global__ void each_kernel(int n, F f) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        f(i);
    }
}
template <class F> void each_of(int n, F f, cudaStream_t line = nullptr) {
    each_kernel<<<(n + 255) / 256, 256, 0, line>>>(n, f);
    CK(cudaGetLastError());
}

template <class T> struct Buffer {
    T *p = nullptr;
    size_t n = 0;
    Buffer() = default;
    Buffer(const Buffer &) = delete;
    Buffer &operator=(const Buffer &) = delete;
    ~Buffer() { cudaFree(p); }
    T *room(size_t count) {
        if (count > n) {
            CK(cudaFree(p));
            CK(cudaMalloc(&p, count * sizeof(T)));
            n = count;
        }
        return p;
    }
    T *put(const T *from, size_t count) {
        room(count);
        CK(cudaMemcpy(p, from, count * sizeof(T), cudaMemcpyHostToDevice));
        return p;
    }
    void get(T *to, size_t count) const { CK(cudaMemcpy(to, p, count * sizeof(T), cudaMemcpyDeviceToHost)); }
    // on a stream; `to` is only filled once the stream is waited for
    void get(T *to, size_t count, cudaStream_t line) const {
        CK(cudaMemcpyAsync(to, p, count * sizeof(T), cudaMemcpyDeviceToHost, line));
    }
};

// eight numbers read or written at once
template <class R> struct alignas(16) Eight {
    R v[8];
};

// R: what inputs, activations and their gradients are kept in; weights, their gradients and every sum stay in 32 bits
// memory bounds the update, so 16 bits make it faster; float is for checking against the CPU
template <class R> class PpoCudaOf : public goi::Ppo {
  public:
    PpoCudaOf(const goi::PpoConfig &c, uint64_t seed) : Ppo(c, seed) {
        CB(cublasCreate(&main_.blas));
        push();
    }
    ~PpoCudaOf() { cublasDestroy(main_.blas); }
    PpoCudaOf(const PpoCudaOf &) = delete;
    PpoCudaOf &operator=(const PpoCudaOf &) = delete;

    void act(const float *x, int n, float *action, float *logp, float *value, bool greedy = false,
             float *noise = nullptr) {
        lay(x, n, x_);
        forward(main_, policy, q_.p, x_.p, n, pw_), forward(main_, critic, q_.p + policy.size(), x_.p, n, cw_);
        out_.resize(size_t(n) * policy.out);
        pw_.y.get(out_.data(), out_.size()), cw_.y.get(value, size_t(n));
        sample(out_.data(), n, action, logp, greedy, rng, noise);
    }
    void values(const float *x, int n, float *value) {
        lay(x, n, x_);
        forward(main_, critic, q_.p + policy.size(), x_.p, n, cw_), cw_.y.get(value, size_t(n));
    }
    // a rollout in which `parts` threads act at once: the scaling holds still from open to close
    void open(const goi::Rollout &r, int parts) {
        const auto [centre, scale] = scaling();
        centre_.put(centre.data(), centre.size()), scale_.put(scale.data(), scale.size());
        rx_.room(size_t(r.steps) * r.envs * wide(config.inputs)), held_ = true;
        while (int(actors_.size()) < parts) {
            actors_.emplace_back(rng());
        }
        for (Actor &a : actors_) {
            a.sum.assign(size_t(config.inputs), 0.0), a.squares = a.sum, a.seen = 0;
        }
    }
    void close() {
        for (const Actor &a : actors_) {
            if (a.seen) {
                absorb(a.sum, a.squares, a.seen);
            }
        }
    }
    // one step of worlds [from, from + n) from raw device inputs, `stride` floats a world; the scaled inputs stay there
    void act_on(int part, const float *raw, int stride, int step, int from, int n, goi::Rollout &r,
                float *noise = nullptr) {
        Actor &actor = actors_[size_t(part)];
        const int inputs = config.inputs;
        raw += size_t(from) * stride;
        constexpr int ROWS = 128;
        const int groups = (n + ROWS - 1) / ROWS, tasks = groups * inputs;
        double *sums = actor.sums.room(size_t(tasks) * 2);
        each_of(
            tasks,
            [=] __device__(int i) {
                const int k = i % inputs, first = i / inputs * ROWS;
                double sum = 0, squares = 0;
                for (int t = first; t < n && t < first + ROWS; ++t) {
                    const double q = raw[size_t(t) * stride + k];
                    sum += q, squares += q * q;
                }
                sums[i] = sum, sums[tasks + i] = squares;
            },
            actor.line);
        const size_t at = size_t(step) * r.envs + from;
        const int row = wide(inputs);
        R *x = rx_.p + at * row;
        scaled(raw, stride, n, x, actor.line);
        forward(actor, policy, q_.p, x, n, actor.pw), forward(actor, critic, q_.p + policy.size(), x, n, actor.cw);
        actor.out.resize(size_t(n) * policy.out), actor.parts.resize(size_t(tasks) * 2);
        actor.sums.get(actor.parts.data(), actor.parts.size(), actor.line);
        actor.pw.y.get(actor.out.data(), actor.out.size(), actor.line),
            actor.cw.y.get(&r.value[at], size_t(n), actor.line);
        CK(cudaStreamSynchronize(actor.line));
        for (int i = 0; i < tasks; ++i) {
            actor.sum[size_t(i % inputs)] += actor.parts[size_t(i)],
                actor.squares[size_t(i % inputs)] += actor.parts[size_t(tasks + i)];
        }
        actor.seen += n;
        sample(actor.out.data(), n, &r.action[at * config.actions], &r.logp[at], false, actor.rng, noise);
    }
    // the critic on the raw inputs of worlds [from, from + n)
    void values_on(int part, const float *raw, int stride, int from, int n, float *value) {
        Actor &a = actors_[size_t(part)];
        scaled(raw + size_t(from) * stride, stride, n, a.x.room(size_t(n) * wide(config.inputs)), a.line);
        forward(a, critic, q_.p + policy.size(), a.x.p, n, a.cw), a.cw.y.get(value, size_t(n), a.line);
        CK(cudaStreamSynchronize(a.line));
    }
    void learn_from(const PpoCudaOf &teacher) { Ppo::learn_from(teacher), teacher_ = &teacher; }
    // the gradient of one batch, for checking against the CPU's
    goi::PpoStats gradient(const Batch &b, std::vector<float> &grad) {
        const size_t n = size_t(b.n);
        lay(b.x.data(), b.n + b.demos, x_), a_.put(b.action.data(), b.action.size());
        l_.put(b.logp.data(), n), v_.put(b.advantage.data(), n), t_.put(b.target.data(), n);
        e_.put((b.eager.empty() ? std::vector<float>(n, 1.0f) : b.eager).data(), n);
        if (!b.taught.empty()) {
            k_.put(b.taught.data(), b.taught.size());
        }
        const goi::PpoStats s = loss_gradient(b.n, b.demos, !b.taught.empty());
        grad.resize(params.size()), g_.get(grad.data(), grad.size());
        return s;
    }

    goi::PpoStats update(const goi::Rollout &r) {
        const int n = r.steps * r.envs, m = config.minibatch, row = wide(config.inputs), actions = config.actions;
        std::vector<float> advantage, target;
        advantages(r, advantage, target);
        if (!std::exchange(held_, false)) {
            lay(r.x.data(), n, rx_);
        }
        const R *rx = rx_.p;
        const float *ra = ra_.put(r.action.data(), r.action.size()), *rl = rl_.put(r.logp.data(), r.logp.size());
        const float *rv = rv_.put(advantage.data(), advantage.size()), *rt = rt_.put(target.data(), target.size());
        const float *re = re_.put(r.eager.data(), r.eager.size());
        const int out = policy.out;
        const bool taught = teacher_;
        const float *rk = taught ? rk_.room(size_t(n) * out) : nullptr;
        float *k_out = taught ? k_.room(size_t(m) * out) : nullptr;
        for (int from = 0; taught && from < n; from += m) {
            const int some = std::min(m, n - from);
            forward(main_, teacher_->policy, teacher_->q_.p, rx + size_t(from) * row, some, taught_work_);
            CK(cudaMemcpy(rk_.p + size_t(from) * out, taught_work_.y.p, size_t(some) * out * sizeof(float),
                          cudaMemcpyDeviceToDevice));
        }
        // the demonstration waits after the picked samples and never moves
        const std::vector<float> demo = demo_inputs();
        const int demos = int(demo.size()) / config.inputs;
        R *x = x_.room(size_t(m + demos) * row);
        float *a = a_.room(size_t(m + demos) * actions);
        if (demos) {
            Buffer<R> laid;
            const R *from = lay(demo.data(), demos, laid);
            CK(cudaMemcpy(x + size_t(m) * row, from, size_t(demos) * row * sizeof(R), cudaMemcpyDeviceToDevice));
            CK(cudaMemcpy(a + size_t(m) * actions, demo_action_.data(), demo_action_.size() * sizeof(float),
                          cudaMemcpyHostToDevice));
        }
        float *l = l_.room(m), *v = v_.room(m), *t = t_.room(m), *e = e_.room(m);
        std::vector<int> order(n);
        std::iota(order.begin(), order.end(), 0);
        goi::PpoStats total;
        for (int epoch = 0; epoch < config.epochs; epoch++) {
            std::shuffle(order.begin(), order.end(), rng);
            const int *pick = pick_.put(order.data(), order.size());
            for (int at = 0; at + m <= n; at += m) {
                const auto [mean, scale] = spread_of(advantage, std::span(order).subspan(at, m));
                const float centre = float(mean), stretch = float(scale);
                each_of(m, [=] __device__(int i) {
                    const size_t from = size_t(pick[at + i]);
                    for (int k = 0; k < actions; ++k) {
                        a[i * actions + k] = ra[from * actions + k];
                    }
                    for (int k = 0; taught && k < out; ++k) {
                        k_out[i * out + k] = rk[from * out + k];
                    }
                    l[i] = rl[from], t[i] = rt[from], e[i] = re[from], v[i] = (rv[from] - centre) * stretch;
                });
                const Eight<R> *all = reinterpret_cast<const Eight<R> *>(rx);
                Eight<R> *some = reinterpret_cast<Eight<R> *>(x);
                const int groups = row / 8;
                each_of(m * groups,
                        [=] __device__(int i) { some[i] = all[size_t(pick[at + i / groups]) * groups + i % groups]; });
                const goi::PpoStats s = loss_gradient(m, demos, taught);
                if (!taught && s.kl > config.target_kl) {
                    return mean_of(total);
                }
                float norm;
                CB(cublasSnrm2(main_.blas, int(params.size()), g_.p, 1, &norm));
                const AdamStep step = next_step(norm);
                float *p = p_.p, *m1 = m_.p, *m2 = s_.p, *g = g_.p;
                R *q = q_.p;
                each_of(int(params.size()),
                        [=] __device__(int i) { step.apply(p[i], m1[i], m2[i], g[i]), q[i] = R(p[i]); });
                add(total, s);
            }
        }
        return mean_of(total);
    }

    void preload(const goi::Rollout &r) { lay(r.x.data(), r.steps * r.envs, rx_), held_ = true; }
    void save(const std::string &path) { pull(), Ppo::save(path); }
    void load(const std::string &path) { Ppo::load(path), push(); }
    void pull() {
        p_.get(params.data(), params.size()), m_.get(moment_.data(), params.size()),
            s_.get(variance_.data(), params.size());
    }
    void push() {
        const float *p = p_.put(params.data(), params.size());
        R *q = q_.room(params.size());
        each_of(int(params.size()), [=] __device__(int i) { q[i] = R(p[i]); });
        m_.put(moment_.data(), params.size()), s_.put(variance_.data(), params.size());
    }

  private:
    struct Work {
        Buffer<R> h1, h2, d1, d2;
        Buffer<float> y;
    };
    struct Lane {
        cublasHandle_t blas = nullptr;
        cudaStream_t line = nullptr;
    };
    // what one part of a rollout needs to act beside the others
    struct Actor : Lane {
        Buffer<double> sums;
        Buffer<R> x;
        Work pw, cw;
        std::vector<double> parts, sum, squares;
        std::vector<float> out;
        std::mt19937_64 rng;
        int seen = 0;
        explicit Actor(uint64_t seed) : rng(seed) {
            CB(cublasCreate(&this->blas));
            CK(cudaStreamCreate(&this->line));
            CB(cublasSetStream(this->blas, this->line));
        }
        ~Actor() { cublasDestroy(this->blas), cudaStreamDestroy(this->line); }
    };
    Lane main_;
    std::deque<Actor> actors_;
    Buffer<float> packed_, p_, m_, s_, g_, a_, l_, v_, t_, e_, ra_, rl_, rv_, rt_, re_, k_, rk_, sample_, one_, centre_,
        scale_;
    Buffer<R> q_, x_, rx_, dp_, dv_; // q_: the weights as the products read them
    bool held_ = false;              // rx_ already holds the rollout's inputs
    Buffer<int> pick_;
    Work pw_, cw_, taught_work_;
    const PpoCudaOf *teacher_ = nullptr;
    std::vector<float> out_;

    // inputs end in a column of ones, so one product covers weights and bias; rows are padded to 8 floats
    static constexpr int wide(int columns) { return (columns + 8) / 8 * 8; }
    void scaled(const float *raw, int stride, int n, R *x, cudaStream_t line) const {
        const int inputs = config.inputs, row = wide(inputs);
        const float *centre = centre_.p, *scale = scale_.p;
        each_of(
            n * row,
            [=] __device__(int i) {
                const int k = i % row;
                x[i] = R(k < inputs
                             ? fminf(fmaxf((raw[size_t(i / row) * stride + k] - centre[k]) * scale[k], -10.0f), 10.0f)
                         : k == inputs ? 1.0f
                                       : 0.0f);
            },
            line);
    }
    // packed inputs from the host, already scaled
    R *lay(const float *x, int n, Buffer<R> &to) {
        const int inputs = config.inputs, row = wide(inputs);
        const float *from = packed_.put(x, size_t(n) * inputs);
        R *y = to.room(size_t(n) * row);
        each_of(n * row, [=] __device__(int i) {
            y[i] = R(i % row < inputs ? from[size_t(i / row) * inputs + i % row] : i % row == inputs ? 1.0f : 0.0f);
        });
        return y;
    }
    R *hidden(const Lane &lane, Buffer<R> &h, int n, int H) {
        const int row = wide(H);
        if (h.n >= size_t(n) * row) {
            return h.p;
        }
        // the products below never write past column H, so the ones stay
        R *p = h.room(size_t(n) * row);
        each_of(n * row, [=] __device__(int i) { p[i] = R(i % row == H ? 1.0f : 0.0f); }, lane.line);
        return p;
    }
    // cuBLAS is column-major, so a row-major table of n rows of k is a k by n matrix
    template <class T> static constexpr cudaDataType KIND = sizeof(T) == 2 ? CUDA_R_16F : CUDA_R_32F;
    template <class T>
    void gemm(const Lane &lane, cublasOperation_t ta, cublasOperation_t tb, int m, int n, int k, const R *a, int la,
              const R *b, int lb, T *c, int lc, float times = 1.0f) {
        const float zero = 0.0f;
        CB(cublasGemmEx(lane.blas, ta, tb, m, n, k, &times, a, KIND<R>, la, b, KIND<R>, lb, &zero, c, KIND<T>, lc,
                        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
    }
    // clears x wherever the unit's output h is not positive, and pulls an overflow of 16 bits back to their largest value
    static void mask(const Lane &lane, const R *h, R *x, int n) {
        const Eight<R> *from = reinterpret_cast<const Eight<R> *>(h);
        Eight<R> *to = reinterpret_cast<Eight<R> *>(x);
        const R most = sizeof(R) == 2 ? R(65504.0f) : R(3.4e38f);
        each_of(
            n / 8,
            [=] __device__(int i) {
                const Eight<R> on = from[i];
                Eight<R> e = to[i];
                for (int k = 0; k < 8; ++k) {
                    const R x = e.v[k] > most ? most : e.v[k] < -most ? -most : e.v[k];
                    e.v[k] = on.v[k] > R(0) ? x : R(0);
                }
                to[i] = e;
            },
            lane.line);
    }
    void forward(const Lane &lane, const goi::Mlp &net, const R *p, const R *x, int n, Work &w) {
        const int H = net.hidden, row = wide(H);
        const R *second = p + size_t(net.in + 1) * H, *head = second + size_t(H + 1) * H;
        R *h1 = hidden(lane, w.h1, n, H), *h2 = hidden(lane, w.h2, n, H);
        gemm(lane, CUBLAS_OP_N, CUBLAS_OP_N, H, n, net.in + 1, p, H, x, wide(net.in), h1, row),
            mask(lane, h1, h1, n * row);
        gemm(lane, CUBLAS_OP_N, CUBLAS_OP_N, H, n, H + 1, second, H, h1, row, h2, row), mask(lane, h2, h2, n * row);
        gemm(lane, CUBLAS_OP_N, CUBLAS_OP_N, net.out, n, H + 1, head, net.out, h2, row, w.y.room(size_t(n) * net.out),
             net.out);
    }
    void pull_back(const R *p, const R *dy, int ly, int n, int to, const R *h, R *dx) {
        const int H = config.hidden, row = wide(H);
        gemm(main_, CUBLAS_OP_T, CUBLAS_OP_N, H, n, to, p, to, dy, ly, dx, row);
        mask(main_, h, dx, n * row);
    }
    void backward(const goi::Mlp &net, const R *p, const R *x, const R *dy, int n, Work &w, float *grad) {
        const int H = net.hidden, row = wide(H), out = net.out;
        const size_t second = size_t(net.in + 1) * H, head = second + size_t(H + 1) * H;
        const float mean = 1.0f / float(n); // dy comes in n times too large, which keeps it in the range of 16 bits
        R *d1 = w.d1.room(size_t(n) * row), *d2 = w.d2.room(size_t(n) * row);
        gemm(main_, CUBLAS_OP_N, CUBLAS_OP_T, out, H + 1, n, dy, out, w.h2.p, row, grad + head, out, mean),
            pull_back(p + head, dy, out, n, out, w.h2.p, d2);
        gemm(main_, CUBLAS_OP_N, CUBLAS_OP_T, H, H + 1, n, d2, row, w.h1.p, row, grad + second, H, mean),
            pull_back(p + second, d2, row, n, H, w.h1.p, d1);
        gemm(main_, CUBLAS_OP_N, CUBLAS_OP_T, H, net.in + 1, n, d1, row, x, wide(net.in), grad, H, mean);
    }
    // the batch waits in x_, a_, l_, v_, t_ and e_, a teacher's outputs in k_; the gradient goes to g_
    goi::PpoStats loss_gradient(int n, int demos, bool taught) {
        if (one_.n < size_t(n)) {
            one_.put(std::vector<float>(size_t(n), 1.0f).data(), size_t(n));
        }
        forward(main_, policy, q_.p, x_.p, n + demos, pw_), forward(main_, critic, q_.p + policy.size(), x_.p, n, cw_);
        const goi::PpoConfig c = config;
        const int out = policy.out;
        if (out > 8) {
            throw std::runtime_error("at most 4 actions fit the loss kernel");
        }
        const float *y = pw_.y.p, *value = cw_.y.p, *a = a_.p, *l = l_.p, *v = v_.p, *t = t_.p, *e = e_.p,
                    *wanted = k_.p;
        R *dy = dp_.room(size_t(n + demos) * out), *dv = dv_.room(n);
        float *stats = sample_.room(size_t(n + 1) * 5);
        each_of(n, [=] __device__(int i) {
            const auto kept = [](float d, int rows) { return R(fminf(fmaxf(d * float(rows), -6e4f), 6e4f)); };
            float slope[8], slopeV;
            const Loss s = taught ? taught_loss(c, n, y + i * out, value[i], wanted + i * out, t[i], slope, slopeV)
                                  : sample_loss(c, n, y + i * out, value[i], a + i * c.actions, l[i], v[i], t[i], e[i],
                                                slope, slopeV);
            for (int k = 0; k < out; ++k) {
                dy[i * out + k] = kept(slope[k], n + demos);
            }
            dv[i] = kept(slopeV, n);
            float *to = stats + i * 5;
            to[0] = s.policy, to[1] = s.value, to[2] = s.kl, to[3] = s.clipped, to[4] = s.entropy;
        });
        const float weight = demo_weight_ / float(std::max(demos, 1));
        each_of(std::max(demos, 1), [=] __device__(int i) {
            if (i >= demos) {
                return;
            }
            const int at = (n + i) * out;
            float slope[8];
            demo_loss(c, weight * float(n + demos), y + at, a + (n + i) * c.actions, slope);
            for (int k = 0; k < out; ++k) {
                dy[at + k] = R(fminf(fmaxf(slope[k], -6e4f), 6e4f));
            }
        });
        float *g = g_.room(params.size());
        backward(policy, q_.p, x_.p, dy, n + demos, pw_, g),
            backward(critic, q_.p + policy.size(), x_.p, dv, n, cw_, g + policy.size());
        const float mean = 1.0f / float(n), zero = 0.0f;
        CB(cublasSgemv(main_.blas, CUBLAS_OP_N, 5, n, &mean, stats, 5, one_.p, 1, &zero, stats + size_t(n) * 5, 1));
        float got[5];
        CK(cudaMemcpy(got, stats + size_t(n) * 5, sizeof got, cudaMemcpyDeviceToHost));
        return {got[0], got[1], got[2], got[3], got[4] / float(c.actions), 1};
    }
};
using PpoCuda = PpoCudaOf<_Float16>;
