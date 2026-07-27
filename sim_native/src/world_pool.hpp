// N independent worlds and controllers stepped on a persistent thread pool with no Python per step
//
// each world is its own b2World, so agents can't collide and there's no shared broadphase to pay for
// step runs control.tick, world.step and control.after_step per world, then fills 85 obs dims each
#pragma once
#include "goi_world.hpp"
#include "control.hpp"
#include "sensors.hpp"
#include <memory>
#include <vector>
#include <thread>
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <functional>

namespace goi {

class ThreadPool {
public:
    explicit ThreadPool(int n) : stop_(false) {
        if (n < 1) n = 1;
        for (int i = 0; i < n; ++i)
            workers_.emplace_back([this] { worker(); });
    }
    ~ThreadPool() {
        { std::unique_lock<std::mutex> lk(m_); stop_ = true; } cv_.notify_all();
        for (auto& t : workers_) t.join();
    }
    // run fn(i) for i in [0, count) across the pool and wait for all
    void parallel_for(int count, const std::function<void(int)>& fn) {
        fn_ = &fn; next_.store(0); remaining_.store(count); total_ = count;
        { std::unique_lock<std::mutex> lk(m_); gen_++; } cv_.notify_all();
        std::unique_lock<std::mutex> lk(done_m_);
        done_cv_.wait(lk, [this] { return remaining_.load() == 0; });
    }
    int size() const { return (int)workers_.size(); }
private:
    void worker() {
        uint64_t seen = 0;
        for (;;) {
            { std::unique_lock<std::mutex> lk(m_);
              cv_.wait(lk, [this, &seen] { return stop_ || gen_ != seen; });
              if (stop_) return; seen = gen_; }
            for (;;) {
                int i = next_.fetch_add(1);
                if (i >= total_) break;
                (*fn_)(i);
                if (remaining_.fetch_sub(1) == 1) {
                    std::unique_lock<std::mutex> lk(done_m_); done_cv_.notify_one();
                }
            }
        }
    }
    std::vector<std::thread> workers_;
    std::mutex m_, done_m_;
    std::condition_variable cv_, done_cv_;
    bool stop_;
    uint64_t gen_ = 0;
    const std::function<void(int)>* fn_ = nullptr;
    std::atomic<int> next_{0}, remaining_{0};
    int total_ = 0;
};

class WorldPool {
public:
    WorldPool(const std::string& spec_path, int n, int threads = -1)
        : spec_path_(spec_path) {
        if (threads <= 0) threads = (int)std::thread::hardware_concurrency();
        pool_ = std::make_unique<ThreadPool>(threads);
        worlds_.reserve(n);
        ctls_.reserve(n);
        for (int i = 0; i < n; ++i) {
            worlds_.push_back(std::make_unique<GOIWorld>(spec_path));
            ctls_.push_back(std::make_unique<HammerControl>(worlds_.back().get(), spec_path));
        }
        n_ = n;
    }

    // canonical placed rig pose as (dx, dy, angle) from the pot, in rig order; a reset translates it, matching backend._place_rig after the settle
    struct RigOffset { int role; float dx, dy, angle; };

    // place world i's rig with the pot at (px, py), the cursor on the tip and motors off; call snap_all and settle after
    void place(int i, float px, float py) {
        static const RigOffset OFF[7] = {
            {5,  0.000000000f,  0.000000000f, -0.001560324f}, // Player
            {3,  0.032236900f,  0.353165390f,  0.000000000f}, // Hub
            {2,  0.032236900f,  0.353165620f, -0.653677118f}, // Slider
            {10, -0.257493100f, 0.575106500f,  2.487915501f}, // Handle
            {9,  0.674020000f, -0.136132480f,  2.489490224f}, // PoleMiddle
            {11, 1.564100000f, -0.772900000f,  2.507881055f}, // Tip
            {13, 1.564100000f, -0.772900000f,  0.000000000f}, // Cursor
        };
        GOIWorld& w = *worlds_[i];
        for (const auto& o : OFF) {
            b2Body* b = w.bodies[o.role];
            b->SetTransform(b2Vec2(px + o.dx, py + o.dy), o.angle);
            b->SetLinearVelocity(b2Vec2(0.0f, 0.0f));
            b->SetAngularVelocity(0.0f);
        }
    }

    // reset all worlds to their targets with SimBackend's cadence: snap(reset=True), 30-tick settle, snap(reset=False); the caller runs the outer settle
    void reset_place(const float* px, const float* py) {
        pool_->parallel_for(n_, [&](int i) {
            place(i, px[i], py[i]);
            ctls_[i]->snap_cursor_to_hammer(true);
        });
        std::vector<float> a(2 * n_, 0.0f), o((size_t)OBS_PHYS * n_);
        for (int t = 0; t < 30; ++t) step(a.data(), o.data());
        pool_->parallel_for(n_, [&](int i) { ctls_[i]->snap_cursor_to_hammer(false); });
    }

    // reset only world i with the full cadence, for per-env auto-reset
    void reset_place_one(int i, float px, float py) {
        place(i, px, py);
        ctls_[i]->snap_cursor_to_hammer(true);
        for (int t = 0; t < 30; ++t) {
            ctls_[i]->tick(0.0, 0.0);
            worlds_[i]->step();
            ctls_[i]->after_step();
        }
        ctls_[i]->snap_cursor_to_hammer(false);
        for (int t = 0; t < 30; ++t) {  // outer settle to the first-obs state
            ctls_[i]->tick(0.0, 0.0);
            worlds_[i]->step();
            ctls_[i]->after_step();
        }
    }

    int n() const { return n_; }
    int obs_dim() const { return OBS_PHYS; }
    GOIWorld& world(int i) { return *worlds_[i]; }
    HammerControl& ctl(int i) { return *ctls_[i]; }

    // snap and reset control for all worlds; calibrate the offsets on world 0 and share them, as SimBackend does
    void snap_all(bool reset_state = true) {
        pool_->parallel_for(n_, [&](int i) { ctls_[i]->snap_cursor_to_hammer(reset_state); });
    }
    void calibrate(double game_angle_deg, double game_ext) {
        ctls_[0]->calibrate_offsets(game_angle_deg, game_ext);
        double a = ctls_[0]->angle_offset_deg, e = ctls_[0]->ext_offset;
        for (int i = 1; i < n_; ++i) { ctls_[i]->angle_offset_deg = a; ctls_[i]->ext_offset = e; }
    }

    // one physics step for all worlds, actions[N*2] to obs[N*OBS_PHYS]
    void step(const float* actions, float* obs) {
        pool_->parallel_for(n_, [&](int i) {
            double dx = actions[2 * i + 0];
            double dy = actions[2 * i + 1];
            ctls_[i]->tick(dx, dy);
            worlds_[i]->step();
            ctls_[i]->after_step();
            fill_obs(*worlds_[i], *ctls_[i], obs + (size_t)i * OBS_PHYS);
        });
    }

    // fill obs for all worlds without stepping
    void observe(float* obs) {
        pool_->parallel_for(n_, [&](int i) {
            fill_obs(*worlds_[i], *ctls_[i], obs + (size_t)i * OBS_PHYS);
        });
    }

    // viewer state, 11 floats per world, read-only:
    // [pot_x, pot_y, pot_angle, tip_x, tip_y, handle_x, handle_y, polemid_x, polemid_y, polemid_angle, pot_grounded]
    void render_state(float* out) {
        for (int i = 0; i < n_; ++i) {
            GOIWorld& w = *worlds_[i];
            b2Vec2 pp = w.pot->GetPosition();
            b2Vec2 tp = w.tip->GetPosition();
            b2Body* handle = w.bodies[10];
            b2Body* polemid = w.bodies[9];
            b2Vec2 hp = handle->GetPosition();
            b2Vec2 mp = polemid->GetPosition();
            float* o = out + (size_t)i * 11;
            o[0] = pp.x; o[1] = pp.y; o[2] = w.pot->GetAngle();
            o[3] = tp.x; o[4] = tp.y;
            o[5] = hp.x; o[6] = hp.y;
            o[7] = mp.x; o[8] = mp.y; o[9] = polemid->GetAngle();
            o[10] = pot_grounded(w) ? 1.0f : 0.0f;
        }
    }

private:
    std::string spec_path_;
    int n_ = 0;
    std::vector<std::unique_ptr<GOIWorld>> worlds_;
    std::vector<std::unique_ptr<HammerControl>> ctls_;
    std::unique_ptr<ThreadPool> pool_;
};

}  // namespace goi
