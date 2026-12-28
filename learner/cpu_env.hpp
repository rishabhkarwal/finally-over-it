// many worlds on the processor's threads, with the same interface as metal/metal_env.hpp
#pragma once
#include <algorithm>
#include <atomic>
#include <thread>
#include <utility>
#include <vector>
#include "captures.hpp"

struct Env {
    int n, each; // worlds in all and in each part

    Env(const Captures &c, int count)
        : n(count), each(count), level_(c.lv), frame_level_(c.fl), world_(size_t(count)), frame_(size_t(count)),
          view_(size_t(count)), overflow_(size_t(count)), mouse_(size_t(count)), hand_(size_t(count) * HAND) {
        // the captures outlive this
        level_.shapes = c.shapes.data(), level_.proxy = c.proxy.data(), level_.collide = c.collide.data(),
        level_.nodes = c.nodes.data(), level_.nodeCount = int(c.nodes.size());
        frame_level_.collider = c.collider.data(), frame_level_.info = c.info.data(),
        frame_level_.craneX = c.crane.data(), frame_level_.craneFrames = int(c.crane.size()),
        frame_level_.hand = {c.hand.data(), c.breath.data(), c.fl.hand.from};
    }
    b2Vec2 *mouse() { return mouse_.data(); }
    float *hands() { return hand_.data(); } // HAND floats a world, copied into its view
    const View *views() const { return view_.data(); }
    const float *raw() const { return view_[0].v; }
    const uint32 *overflow() const { return overflow_.data(); } // not 0: the world must be restored
    int parts() const { return 1; }

    void step(int, int frames) { step(frames); }
    void step(int frames) {
        std::atomic<int> next = 0;
        const auto work = [&] {
            for (int t = next++; t < n; t = next++) {
                step_one(size_t(t), frames);
            }
        };
        std::vector<std::jthread> crew;
        for (unsigned k = 1; k < std::thread::hardware_concurrency(); ++k) {
            crew.emplace_back(work);
        }
        work();
    }
    void restore(const std::vector<std::pair<int, const Start *>> &list) {
        for (const auto &[t, s] : list) {
            const size_t i = size_t(t);
            world_[i] = s->w, frame_[i] = s->f, view_[i] = s->v;
            std::copy_n(&s->v.v[FIRST_HAND], HAND, &hand_[i * HAND]);
        }
    }
    void save(const std::vector<std::pair<int, Start *>> &list) const {
        for (const auto &[t, s] : list) {
            const size_t i = size_t(t);
            *s = {world_[i], frame_[i], view_[i]};
        }
    }

  private:
    void step_one(size_t i, int frames) {
        World &w = world_[i];
        Frame &f = frame_[i];
        for (int k = 0; k < frames; ++k) {
            step_frame<true>(level_, frame_level_, w, f, mouse_[i].x, mouse_[i].y);
        }
        view(level_, frame_level_, route_.data(), int(route_.size()), w, f, view_[i]);
        std::copy_n(&hand_[i * HAND], HAND, &view_[i].v[FIRST_HAND]);
        overflow_[i] = w.overflow | f.overflow << 16 | view_flags(view_[i]);
    }

    Level level_;
    FrameLevel frame_level_;
    std::vector<RoutePoint> route_ = load_route();
    std::vector<World> world_;
    std::vector<Frame> frame_;
    std::vector<View> view_;
    std::vector<uint32> overflow_;
    std::vector<b2Vec2> mouse_;
    std::vector<float> hand_;
};
