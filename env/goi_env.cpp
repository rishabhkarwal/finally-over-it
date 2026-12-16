// C ABI over a batch of games for the learner; each call runs the games split across threads

#include <cstdio>
#include <exception>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "env.hpp"
#include "goi_env.h"

struct GoiEnv {
    std::string dir, curves;
    int threads = 1;
    std::vector<std::unique_ptr<goi::Game>> games;
    std::string error;
};

namespace {

// runs f(i) for i < n, game i on thread i % threads; keeps the first error, since a throw in a thread aborts
template <class F> bool parallel(GoiEnv &e, int n, F f) {
    e.error.clear();
    std::mutex m;
    std::vector<std::thread> pool;
    pool.reserve(static_cast<std::size_t>(e.threads));
    for (int w = 0; w < e.threads; w++) {
        pool.emplace_back([&, w] {
            for (int i = w; i < n; i += e.threads) {
                try {
                    f(i);
                } catch (const std::exception &x) {
                    const std::lock_guard<std::mutex> lock(m);
                    e.error = e.error.empty() ? x.what() : e.error;
                }
            }
        });
    }
    for (std::thread &t : pool) {
        t.join();
    }
    return e.error.empty();
}

} // namespace

extern "C" {

int goi_env_obs_size() {
    return goi::OBS;
}

const char *goi_env_error(const GoiEnv *e) {
    return e->error.c_str();
}

void goi_env_destroy(GoiEnv *e) {
    delete e;
}

// `dir` is a frame recording, `curves` the mouse curves; null on failure, with the reason on stderr
GoiEnv *goi_env_create(const char *dir, const char *curves, int n, int threads) {
    if (n < 1) {
        std::fprintf(stderr, "goi_env_create: %d games; need at least 1\n", n);
        return nullptr;
    }
    auto e = std::make_unique<GoiEnv>();
    e->dir = dir;
    e->curves = curves;
    e->threads = threads < 1 ? 1 : threads;
    e->games.resize(static_cast<std::size_t>(n));
    try {
        // the first game runs Box2D's one-time static setup before any thread can race on it
        e->games[0] = goi::start_level(e->dir, e->curves);
    } catch (const std::exception &x) {
        std::fprintf(stderr, "goi_env_create: %s\n", x.what());
        return nullptr;
    }
    if (!parallel(*e, n, [&](int i) {
            if (i > 0) {
                e->games[i] = goi::start_level(e->dir, e->curves);
            }
        })) {
        std::fprintf(stderr, "goi_env_create: %s\n", e->error.c_str());
        return nullptr;
    }
    return e.release();
}

// game i restarts the level if reset[i], else holds actions[2i], actions[2i+1] for hold[i] frames; obs is n * OBS
int goi_env_step(GoiEnv *e, const float *actions, const int *hold, const unsigned char *reset, float *obs) {
    const int n = static_cast<int>(e->games.size());
    return parallel(*e, n,
                    [&](int i) {
                        if (reset[i] != 0) {
                            e->games[i] = goi::start_level(e->dir, e->curves);
                        } else {
                            const auto k = 2 * static_cast<std::size_t>(i);
                            goi::step(*e->games[i], actions[k], actions[k + 1], hold[i]);
                        }
                        goi::observe(*e->games[i], obs + static_cast<std::ptrdiff_t>(i) * goi::OBS);
                    })
               ? 0
               : -1;
}

} // extern "C"
