// a person's hand between the policy and the mouse: it acts late and turns no faster than it can
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include "view.hpp"

// speed: 5 to 8 a step gives the world record's fastest swings (37 m/s at the 99th percentile), above 12 gains nothing
constexpr float HAND_SPEED = 12.0f;
// how far the hand moves for one mouse unit; a player picks this with the sensitivity, then keeps it for the run
constexpr float HAND_MM = 0.25f;
// how fast a push can change, m/s3: gives the fastest turns of the middle one of 74 professionals
constexpr float HAND_JERK = 200.0f;

inline b2Vec2 at_most(b2Vec2 v, float most) {
    const float size = std::hypot(v.x, v.y);
    return size > most ? (most / size) * v : v;
}

struct HumanHand {
    int delay = -1;    // actions from seeing to moving, at most HAND_DELAY; below 0 the policy moves the mouse itself
    float ease = 1.0f; // times a person's limits, for a net that is still learning to live with them

    // the mouse for this action of `hold` steps, given what the policy wants now
    // `state` is the view's HAND floats: the moves on their way, next one first, then the hand's speed and the last
    // change of it, all in HAND_SPEEDs
    b2Vec2 move(float *state, b2Vec2 want, int hold) const {
        if (delay < 0) {
            return want;
        }
        want = (1.0f / HAND_SPEED) * at_most(want, ease * HAND_SPEED);
        if (delay > 0) {
            const b2Vec2 due(state[0], state[1]);
            std::copy_n(state + 2, 2 * HAND_DELAY - 2, state);
            state[2 * delay - 2] = want.x, state[2 * delay - 1] = want.y;
            want = due;
        }
        float *speed = state + HAND - 4, *change = speed + 2;
        const float dt = float(hold) / 120.0f, turn = ease * HAND_JERK * dt * dt * 1000 / (120 * HAND_MM * HAND_SPEED);
        const b2Vec2 now(speed[0], speed[1]), last(change[0], change[1]), left = want - now;
        // the most the speed may change by and still settle on what is wanted
        const b2Vec2 aim = at_most(left, std::sqrt(2.0f * turn * std::hypot(left.x, left.y)));
        const b2Vec2 next = at_most(now + last + at_most(aim - last, turn), ease);
        speed[0] = next.x, speed[1] = next.y, change[0] = next.x - now.x, change[1] = next.y - now.y;
        return HAND_SPEED * next;
    }
};

// HUMAN=<delay in actions> plays through the hand; HUMAN_EASE=<times> loosens its limits, 1 for a person's own
inline HumanHand human_hand() {
    HumanHand hand;
    if (const char *delay = std::getenv("HUMAN")) {
        hand.delay = std::stoi(delay);
        if (hand.delay < 0 || hand.delay > HAND_DELAY) {
            throw std::runtime_error("HUMAN is the delay in actions, 0 to " + std::to_string(HAND_DELAY));
        }
    }
    if (const char *ease = std::getenv("HUMAN_EASE")) {
        hand.ease = std::stof(ease);
        if (!(hand.ease > 0.0f) || hand.delay < 0) {
            throw std::runtime_error("HUMAN_EASE is above 0 and needs HUMAN");
        }
    }
    return hand;
}
