// what an action is paid: ground no human was quicker over, time, falls and the win
#pragma once
#include <array>
#include <cstdint>
#include <memory>
#include <utility>
#include "paths.hpp"
#include "settings.hpp"

struct Reward {
    enum : std::uint8_t { GROUND, TIME, SPLIT, POSE, FALL, WIN, KINDS };
    using Sums = std::array<double, KINDS>;
    // one world's try; the times are human seconds
    struct Try {
        float last = 0, best = 0; // left from where it is, and from the furthest it has been
        float from = 0;           // left where this split began
        float split = 0, ahead = 0;
        float owed = 0; // held back so that no step pays too much
        float pose = 0; // the potential it is at
        float off = 0;  // m from the nearest path
        float slow = 0; // 1 where the net is never as quick as the quickest human, 0 where it always is
    };
    struct Paid {
        float total;
        int split = -1; // the split this action ended, counted from the top, or -1
        bool matched = false;
    };
    const float second, gamma; // of an action
    float pace_pay, fast_pay, fall_pay, win_pay, most_pay, split, wide, cost, slow_cost;
    std::unique_ptr<Paths> map;

    // `gamma` is that of an action, not the setting
    Reward(const Settings &s, float second, float gamma)
        : second(second), gamma(gamma), pace_pay(s.pace_pay), fast_pay(s.fast_pay), fall_pay(s.fall_pay),
          win_pay(s.win_pay), most_pay(s.most_pay), split(float(s.split) / 120), wide(s.wide),
          cost(s.time_cost * second), slow_cost(s.slow_cost),
          map(s.paths.empty() ? nullptr : std::make_unique<Paths>(s.paths)) {}

    // for the time of one action
    float charge(const Try &t) const { return cost * (1 + slow_cost * t.slow); }
    // a fall worth 0 would beat being stuck, whose value is below 0
    float hopeless(const Try &t) const { return -charge(t) / (1 - gamma); }

    // a start says nothing of the way there, so it takes the nearest path; one that sees none is paid for no ground
    Try begin(float x, float y, float vx, float vy) const {
        Try t;
        if (map) {
            const Place at = map->at(x, y, vx, vy, 0.0f);
            t.last = t.best = t.from = at.left, t.off = at.off;
        }
        return t;
    }
    // where the human seconds left are known already
    static Try begin(float left) {
        Try t;
        t.last = t.best = t.from = left;
        return t;
    }
    // human seconds of new ground, fewer the further it is from every path; the win brings all that were left
    float climbed(Try &t, float x, float y, float vx, float vy, bool won) const {
        if (won) {
            return t.last = 0, std::exchange(t.best, 0.0f);
        }
        const Place at = map->at(x, y, vx, vy, t.last);
        t.last = at.left, t.off = at.off;
        const float gained = std::max(t.best - at.left, 0.0f);
        t.best -= gained;
        return gained * std::clamp(2 - at.off / wide, 0.0f, 1.0f);
    }
    // `ground` is the pay for new ground and `human` the seconds a human took over it, 0 where that is not known
    // `pose` is the potential after the action; `over` says that the world restarts
    Paid pay(Try &t, float ground, float human, float pose, bool won, bool fell, bool over, Sums &sums) const {
        Paid paid{};
        float saved = 0;
        t.split += human, t.ahead += human - second;
        if (t.split >= split) {
            paid.split = int(t.from / split), paid.matched = t.ahead >= 0;
            saved = fast_pay * std::max(t.ahead, 0.0f), t.ahead = t.split = 0, t.from = t.best;
        }
        t.owed += ground + saved;
        const float now = map && !over ? std::min(t.owed, most_pay) : t.owed;
        t.owed -= now;
        // a potential adds up to nothing over a whole try, so it can hurry learning but not change what is best
        const float shaped = (won || fell ? 0.0f : gamma * pose) - t.pose;
        t.pose = pose;
        const float time = charge(t), end = won ? win_pay : fell ? -fall_pay : 0.0f;
        paid.total = now - time + shaped + end;
        sums[GROUND] += double(ground), sums[SPLIT] += double(saved), sums[TIME] -= double(time);
        sums[POSE] += double(shaped), sums[won ? WIN : FALL] += double(end);
        return paid;
    }
};
