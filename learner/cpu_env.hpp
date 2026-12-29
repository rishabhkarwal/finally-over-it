// many worlds on the processor's threads, with the same interface as metal/metal_env.hpp
#pragma once
#include <algorithm>
#include <memory>
#include <utility>
#include <vector>
#include "blocks.hpp"
#include "captures.hpp"
#include "lanes.hpp"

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
        for (int k = 0; k < goi::crew_for(n, GROUP); ++k) {
            crew_.push_back(std::make_unique<FrameGroup>());
        }
    }
    b2Vec2 *mouse() { return mouse_.data(); }
    float *hands() { return hand_.data(); } // HAND floats a world, copied into its view
    const View *views() const { return view_.data(); }
    const float *raw() const { return view_[0].v; }
    const uint32 *overflow() const { return overflow_.data(); } // not 0: the world must be restored
    int parts() const { return 1; }

    void step(int, int frames) { step(frames); }
    void step(int frames) {
        goi::in_blocks(
            n,
            [&](int from, int to, int worker) { step_group(*crew_[size_t(worker)], size_t(from), to - from, frames); },
            GROUP);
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
    void step_group(FrameGroup &group, size_t first, int count, int frames) {
        for (int k = 0; k < frames; ++k) {
            group.step(level_, frame_level_, &world_[first], &frame_[first], &mouse_[first], count);
        }
        for (size_t i = first; i < first + size_t(count); ++i) {
            view(level_, frame_level_, route_.data(), int(route_.size()), world_[i], frame_[i], view_[i]);
            std::copy_n(&hand_[i * HAND], HAND, &view_[i].v[FIRST_HAND]);
            overflow_[i] = world_[i].overflow | frame_[i].overflow << 16 | view_flags(view_[i]);
        }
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
    std::vector<std::unique_ptr<FrameGroup>> crew_;
};
