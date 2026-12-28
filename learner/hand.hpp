// a person's hand between the policy and the mouse: it acts late, turns no faster than it can, and slips
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <random>
#include <stdexcept>
#include <string>
#include "view.hpp"

// at 30 actions a second, from the world record's traced hammer and our simulator:
//   speed  5 to 8 gives the record's fastest swings (37 m/s at the 99th percentile); above 12 the hammer gains nothing
//   turn   100 of the record's 101 swing reversals take 100 ms or more, so 3 actions from full speed to full speed back
// a video cannot show these two, so they are the usual figures for people, not measurements:
//   delay  5 actions, 167 ms, to react to what is seen
//   slip   a tenth of the movement, in size and in direction, kept up for about 100 ms
constexpr float HAND_SPEED = 12.0f, HAND_TURN = 2.0f * HAND_SPEED / 3.0f, SLIP = 0.1f, SLIP_KEPT = 0.7f;

inline b2Vec2 at_most(b2Vec2 v, float most) {
    const float size = std::hypot(v.x, v.y);
    return size > most ? (most / size) * v : v;
}

// `state` is the view's HAND floats: the moves on their way, next one first, then the hand's speed, in HAND_SPEEDs
struct Hand {
    std::minstd_rand rng;
    b2Vec2 slip{0.0f, 0.0f};
    explicit Hand(unsigned seed) : rng(seed) {}

    // the mouse for this action, given what the policy wants now; `delay` is in actions, at most HAND_DELAY
    b2Vec2 move(float *state, b2Vec2 want, int delay) {
        want = at_most(want, HAND_SPEED);
        if (delay > 0) {
            const b2Vec2 due = HAND_SPEED * b2Vec2(state[0], state[1]);
            std::copy_n(state + 2, HAND - 4, state);
            state[2 * delay - 2] = want.x / HAND_SPEED, state[2 * delay - 1] = want.y / HAND_SPEED;
            want = due;
        }
        float *speed = state + HAND - 2;
        const b2Vec2 now = HAND_SPEED * b2Vec2(speed[0], speed[1]), next = now + at_most(want - now, HAND_TURN);
        speed[0] = next.x / HAND_SPEED, speed[1] = next.y / HAND_SPEED;
        std::normal_distribution<float> draw(0.0f, SLIP * std::sqrt(1.0f - SLIP_KEPT * SLIP_KEPT));
        slip.x = SLIP_KEPT * slip.x + draw(rng), slip.y = SLIP_KEPT * slip.y + draw(rng);
        return at_most(next + slip.x * next + slip.y * b2Vec2(-next.y, next.x), HAND_SPEED);
    }
};

// HUMAN=<delay in actions> plays through the hand; unset, the policy moves the mouse itself
inline int human_delay() {
    const char *human = std::getenv("HUMAN");
    const int delay = human != nullptr ? std::stoi(human) : -1;
    if (human != nullptr && (delay < 0 || delay > HAND_DELAY)) {
        throw std::runtime_error("HUMAN is the delay in actions, 0 to " + std::to_string(HAND_DELAY));
    }
    return delay;
}
