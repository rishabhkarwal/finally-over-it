// a person's hand between the policy and the mouse: it acts late and turns no faster than it can
#pragma once
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include "settings.hpp"
#include "view.hpp"

// speed: 5 to 8 a step gives the world record's fastest swings (37 m/s at the 99th percentile), above 12 gains nothing
constexpr float HAND_SPEED = 12.0f;
// how far the hand moves for one mouse unit: an 800 DPI mouse at the top of the game's slider, 338.7 / (800 x 2.4)
constexpr float HAND_MM = 0.176f;
// the most HUMAN_MM may be at HAND_SPEED: above it the hand beats the middle professional's fastest 1%, 1.12 m/s
constexpr float HAND_MM_MOST = 0.75f;
// how fast a push can change, m/s3: gives the fastest turns of the middle one of 74 professionals
constexpr float HAND_JERK = 200.0f;
// acceleration, m/s2: the middle professional's fastest 1%
constexpr float HAND_ACCEL = 15.2f;
// acceleration across the way the hand moves, m/s2: their fastest 0.1%, since shooters seldom curve
constexpr float HAND_SIDEWAYS = 5.5f;
// m/s; a slower hand has no direction to curve from, as in the measurements of the professionals
constexpr float HAND_STILL = 0.005f;
// the finest move a hand can choose, mm: the coarse end of the published 0.018 to 0.036
constexpr float HAND_FINEST = 0.036f;

inline b2Vec2 at_most(b2Vec2 v, float most) {
    const float size = std::hypot(v.x, v.y);
    return size > most ? (most / size) * v : v;
}

struct HumanHand {
    int delay = -1;     // actions from seeing to moving, at most HAND_DELAY; below 0 the policy moves the mouse itself
    float ease = 1.0f;  // times a person's limits, for a net that is still learning to live with them
    float mm = HAND_MM; // of hand for one mouse unit
    float top = HAND_SPEED; // speed, mouse units a step before ease

    // the mouse for this action of `hold` steps, given what the policy wants now
    // `state` is the view's HAND floats: the moves on their way, next one first, then the hand's speed and the last
    // change of it, all in HAND_SPEEDs
    b2Vec2 move(float *state, b2Vec2 want, int hold) const {
        if (delay < 0) {
            return want;
        }
        want = (1.0f / HAND_SPEED) * at_most(want, ease * top);
        if (delay > 0) {
            const b2Vec2 due(state[0], state[1]);
            std::copy_n(state + 2, 2 * HAND_DELAY - 2, state);
            state[2 * delay - 2] = want.x, state[2 * delay - 1] = want.y;
            want = due;
        }
        float *speed = state + HAND - 4, *change = speed + 2;
        // HAND_SPEEDs for 1 m/s, then what 1 m/s2 adds in one action at this ease
        const float dt = float(hold) / 120.0f, metre = 1000 / (120 * mm * HAND_SPEED), scale = ease * dt * metre;
        const float turn = HAND_JERK * dt * scale, sideways = HAND_SIDEWAYS * scale;
        const b2Vec2 now(speed[0], speed[1]), last(change[0], change[1]), left = want - now;
        // the most the speed may change by and still settle on what is wanted
        const b2Vec2 aim = at_most(left, std::sqrt(2.0f * turn * std::hypot(left.x, left.y)));
        b2Vec2 push = last + at_most(aim - last, turn);
        if (const float fast = std::hypot(now.x, now.y); fast > HAND_STILL * metre) {
            const b2Vec2 across(-now.y / fast, now.x / fast);
            const float side = b2Dot(across, push);
            push += (std::clamp(side, -sideways, sideways) - side) * across;
        }
        const b2Vec2 next = at_most(now + at_most(push, HAND_ACCEL * scale), ease * top / HAND_SPEED);
        speed[0] = next.x, speed[1] = next.y, change[0] = next.x - now.x, change[1] = next.y - now.y;
        // whole finest moves an action, so the hand is always on a grid
        const float finest = HAND_FINEST / (ease * mm * float(hold));
        return finest * b2Vec2(std::round(HAND_SPEED * next.x / finest), std::round(HAND_SPEED * next.y / finest));
    }
};

// HUMAN is the delay in actions; HUMAN_EASE loosens the limits, 1 is a person; HUMAN_MM is the hand's way for one
// mouse unit: twice the game's sensitivity is half the mm; HUMAN_SPEED is its top speed
inline HumanHand human_hand(const Settings &s) {
    if (s.human < -1 || s.human > HAND_DELAY) {
        throw std::runtime_error("HUMAN is the delay in actions, 0 to " + std::to_string(HAND_DELAY) +
                                 ", or -1 for none");
    }
    if (!(s.human_ease > 0.0f && s.human_mm > 0.0f && s.human_speed > 0.0f) ||
        s.human_mm * s.human_speed > HAND_MM_MOST * HAND_SPEED) {
        throw std::runtime_error("HUMAN_EASE, HUMAN_MM and HUMAN_SPEED are above 0, the last two at most " +
                                 std::to_string(HAND_MM_MOST * HAND_SPEED) + " multiplied");
    }
    if (s.human < 0 && (s.human_ease != 1.0f || s.human_mm != HAND_MM || s.human_speed != HAND_SPEED)) {
        throw std::runtime_error("HUMAN_EASE, HUMAN_MM and HUMAN_SPEED need HUMAN");
    }
    return {s.human, s.human_ease, s.human_mm, s.human_speed};
}
