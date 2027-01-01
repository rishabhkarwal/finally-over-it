// steps worlds on the processor's threads, wherever the worlds are stored
#pragma once
#include <algorithm>
#include <memory>
#include <vector>
#include "blocks.hpp"
#include "captures.hpp"
#include "lanes.hpp"

// one entry a world; `hand` has HAND floats a world, copied into its view, and `overflow` is not 0 if it broke
struct Worlds {
    World *world;
    Frame *frame;
    const b2Vec2 *mouse;
    const float *hand;
    View *view;
    uint32 *overflow;
};

class Cores {
  public:
    Cores(const Captures &c, int count) : level_(c.lv), frame_level_(c.fl) {
        // the captures outlive this
        level_.shapes = c.shapes.data(), level_.proxy = c.proxy.data(), level_.collide = c.collide.data(),
        level_.nodes = c.nodes.data(), level_.nodeCount = int(c.nodes.size());
        frame_level_.collider = c.collider.data(), frame_level_.info = c.info.data(),
        frame_level_.craneX = c.crane.data(), frame_level_.craneFrames = int(c.crane.size()),
        frame_level_.hand = {c.hand.data(), c.breath.data(), c.fl.hand.from};
        for (int k = 0; k < goi::crew_for(count, GROUP); ++k) {
            crew_.push_back(std::make_unique<FrameGroup>());
        }
    }
    // a Guard lives on each thread while it steps
    template <class Guard = int> void step(const Worlds &w, int first, int last, int frames) {
        goi::in_blocks(
            last - first,
            [&](int from, int to, int worker) {
                [[maybe_unused]] const Guard guard{};
                step_group(*crew_[size_t(worker)], w, size_t(first) + size_t(from), to - from, frames);
            },
            GROUP);
    }
    // the impacts within one frame of a world whose islands are solved
    void impacts(World &w, Frame &f) const {
        FrameListener l{level_, frame_level_, f};
        solve_toi(level_, w, time_step(w, frame_level_.dt, 300, 30), l);
    }

  private:
    void step_group(FrameGroup &group, const Worlds &w, size_t first, int count, int frames) const {
        for (int k = 0; k < frames; ++k) {
            group.step(level_, frame_level_, &w.world[first], &w.frame[first], &w.mouse[first], count);
        }
        for (size_t i = first; i < first + size_t(count); ++i) {
            view(level_, frame_level_, route_.data(), int(route_.size()), w.world[i], w.frame[i], w.view[i]);
            std::copy_n(&w.hand[i * HAND], HAND, &w.view[i].v[FIRST_HAND]);
            w.overflow[i] = w.world[i].overflow | w.frame[i].overflow << 16 | view_flags(w.view[i]);
        }
    }

    Level level_;
    FrameLevel frame_level_;
    std::vector<RoutePoint> route_ = load_route();
    std::vector<std::unique_ptr<FrameGroup>> crew_;
};

// copies worlds over others, so that a search can branch from the ones it keeps
// a kept world is never written to, so the copies cannot overtake each other
template <class Env> void clone_all(Env &env, const std::vector<int> &parent) {
    goi::in_blocks(env.n, [&](int from, int to, int) {
        for (int t = from; t < to; ++t) {
            if (const int p = parent[size_t(t)]; p != t) {
                env.copy(p, t);
            }
        }
    });
}
