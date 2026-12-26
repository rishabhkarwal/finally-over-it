// C ABI over a batch of games for the learner; each call steps the games on a persistent thread pool

#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "env.hpp"
#include "goi_env.h"

namespace {

// threads live as long as the env; games come from an atomic counter, so a slow reset does not stall one thread
class Pool {
  public:
    explicit Pool(int threads) {
        workers.reserve(static_cast<std::size_t>(threads));
        for (int w = 0; w < threads; w++) {
            workers.emplace_back([this] { work(); });
        }
    }
    Pool(const Pool &) = delete;
    Pool &operator=(const Pool &) = delete;
    ~Pool() {
        {
            const std::lock_guard<std::mutex> lock(m);
            stop = true;
        }
        go.notify_all();
        for (std::thread &t : workers) {
            t.join();
        }
    }

    // runs job(i) for every i < n and returns the first error message, empty if none
    std::string run(int n, const std::function<void(int)> &f) {
        std::unique_lock<std::mutex> lock(m);
        job = &f;
        count = n;
        next = 0;
        error.clear();
        busy = static_cast<int>(workers.size());
        generation++;
        go.notify_all();
        done.wait(lock, [this] { return busy == 0; });
        return error;
    }

  private:
    void work() {
        long seen = 0;
        std::unique_lock<std::mutex> lock(m);
        while (true) {
            go.wait(lock, [&] { return stop || generation != seen; });
            if (stop) {
                return;
            }
            seen = generation;
            lock.unlock();
            for (int i = next++; i < count; i = next++) {
                try {
                    (*job)(i);
                } catch (const std::exception &x) {
                    const std::lock_guard<std::mutex> elock(m);
                    error = error.empty() ? x.what() : error;
                }
            }
            lock.lock();
            if (--busy == 0) {
                done.notify_one();
            }
        }
    }

    std::vector<std::thread> workers;
    std::mutex m;
    std::condition_variable go, done;
    const std::function<void(int)> *job = nullptr;
    int count = 0, busy = 0;
    long generation = 0;
    std::atomic<int> next{0};
    std::string error;
    bool stop = false;
};

} // namespace

constexpr long LONGEST = 480L * 120; // frames a game may last before its reset

struct GoiEnv {
    std::string dir, curves;
    goi::LevelHand hand;
    std::vector<std::unique_ptr<goi::Game>> games;
    std::unique_ptr<Pool> pool;
    std::string error;

    std::unique_ptr<goi::Game> start() const {
        auto g = goi::start_level(dir, curves);
        g->hand = hand.hand();
        return g;
    }
    bool parallel(int n, const std::function<void(int)> &f) {
        error = pool->run(n, f);
        return error.empty();
    }
};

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

// a frame recording, the mouse curves and the hand's animation; null on failure, with the reason on stderr
GoiEnv *goi_env_create(const char *dir, const char *curves, const char *hand, int n, int threads) {
    if (n < 1) {
        std::fprintf(stderr, "goi_env_create: %d games; need at least 1\n", n);
        return nullptr;
    }
    auto e = std::make_unique<GoiEnv>();
    e->dir = dir;
    e->curves = curves;
    e->pool = std::make_unique<Pool>(threads < 1 ? 1 : threads);
    e->games.resize(static_cast<std::size_t>(n));
    try {
        // the first game runs Box2D's one-time static setup before any thread can race on it
        e->games[0] = goi::start_level(e->dir, e->curves);
        e->hand = goi::level_hand(hand, *e->games[0], LONGEST), e->games[0]->hand = e->hand.hand();
    } catch (const std::exception &x) {
        std::fprintf(stderr, "goi_env_create: %s\n", x.what());
        return nullptr;
    }
    if (!e->parallel(n, [&](int i) {
            if (i > 0) {
                e->games[i] = e->start();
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
    return e->parallel(n,
                       [&](int i) {
                           if (reset[i] != 0) {
                               e->games[i] = e->start();
                           } else {
                               if (e->games[i]->frame + hold[i] >= static_cast<long>(e->hand.breath.size())) {
                                   throw std::runtime_error("game " + std::to_string(i) +
                                                            " needs a reset: 480 s played");
                               }
                               const auto k = 2 * static_cast<std::size_t>(i);
                               goi::step(*e->games[i], actions[k], actions[k + 1], hold[i]);
                           }
                           goi::observe(*e->games[i], obs + static_cast<std::ptrdiff_t>(i) * goi::OBS);
                       })
               ? 0
               : -1;
}

} // extern "C"
