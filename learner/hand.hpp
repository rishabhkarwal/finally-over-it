// a person's hand between the policy and the mouse: it acts late and turns no faster than it can
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include "view.hpp"

// at 30 actions a second, from the world record's traced hammer and our simulator:
//   speed  5 to 8 gives the record's fastest swings (37 m/s at the 99th percentile); above 12 the hammer gains nothing
//   turn   100 of the record's 101 swing reversals take 100 ms or more, so 3 actions from full speed to full speed back
//   delay  5 actions, 167 ms, to react to what is seen: the usual figure for people, as a video cannot show it
constexpr float HAND_SPEED = 12.0f, HAND_TURN = 2.0f * HAND_SPEED / 3.0f;

inline b2Vec2 at_most(b2Vec2 v, float most) {
    const float size = std::hypot(v.x, v.y);
    return size > most ? (most / size) * v : v;
}

// the mouse for this action, given what the policy wants now; `delay` is in actions, at most HAND_DELAY
// `state` is the view's HAND floats: the moves on their way, next one first, then the hand's speed, in HAND_SPEEDs
inline b2Vec2 hand_move(float *state, b2Vec2 want, int delay) {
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
    return next;
}

// HUMAN=<delay in actions> plays through the hand; unset, the policy moves the mouse itself
inline int human_delay() {
    const char *human = std::getenv("HUMAN");
    const int delay = human != nullptr ? std::stoi(human) : -1;
    if (human != nullptr && (delay < 0 || delay > HAND_DELAY)) {
        throw std::runtime_error("HUMAN is the delay in actions, 0 to " + std::to_string(HAND_DELAY));
    }
    return delay;
}
