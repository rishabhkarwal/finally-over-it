// many worlds on the processor's threads, with the same interface as metal/metal_env.hpp
#pragma once
#include <algorithm>
#include <utility>
#include <vector>
#include "captures.hpp"
#include "cores.hpp"

struct Env {
    int n, each; // worlds in all and in each part

    Env(const Captures &c, int count)
        : n(count), each(count), cores_(c, count), world_(size_t(count)), frame_(size_t(count)), view_(size_t(count)),
          overflow_(size_t(count)), mouse_(size_t(count)), hand_(size_t(count) * HAND) {}
    b2Vec2 *mouse() { return mouse_.data(); }
    float *hands() { return hand_.data(); } // HAND floats a world, copied into its view
    const View *views() const { return view_.data(); }
    const float *raw() const { return view_[0].v; }
    const uint32 *overflow() const { return overflow_.data(); } // not 0: the world must be restored
    int parts() const { return 1; }

    void step(int, int frames) { step(frames); }
    void step(int frames) {
        cores_.step({world_.data(), frame_.data(), mouse_.data(), hand_.data(), view_.data(), overflow_.data()}, 0, n,
                    frames);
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
    // the physics alone: the views come with the next step
    void copy(int from, int to) {
        world_[size_t(to)] = world_[size_t(from)], frame_[size_t(to)] = frame_[size_t(from)];
    }

  private:
    Cores cores_;
    std::vector<World> world_;
    std::vector<Frame> frame_;
    std::vector<View> view_;
    std::vector<uint32> overflow_;
    std::vector<b2Vec2> mouse_;
    std::vector<float> hand_;
};
