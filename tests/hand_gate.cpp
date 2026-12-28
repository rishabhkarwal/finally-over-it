// the hand acts exactly `delay` actions late, needs 3 actions to reverse and never beats its speed
#include <cstdio>
#include <Box2D/Dynamics/Contacts/b2Contact.h>
#include "hand.hpp"

namespace {
int failed = 0;
void check(bool ok, const char *what) {
    if (!ok) {
        std::fprintf(stderr, "hand_gate: %s\n", what), failed = 1;
    }
}
} // namespace

int main() {
    for (int delay = 0; delay <= HAND_DELAY; ++delay) {
        float state[HAND] = {};
        const float *speed = state + HAND - 2;
        for (int s = 0; s < delay; ++s) {
            const b2Vec2 m = hand_move(state, b2Vec2(48.0f, 0.0f), delay);
            check(m.x == 0.0f && m.y == 0.0f, "moved before the delay was over");
        }
        for (int s = 0; s < 6; ++s) {
            hand_move(state, b2Vec2(48.0f, 0.0f), delay);
        }
        check(std::fabs(speed[0] - 1.0f) < 1e-5f, "did not reach full speed");
        for (int s = 0; s < delay + 3; ++s) {
            check(speed[0] > -0.99f, "reversed in under 3 actions"), hand_move(state, b2Vec2(-48.0f, 0.0f), delay);
        }
        check(std::fabs(speed[0] + 1.0f) < 1e-5f, "did not reverse in 3 actions");
    }
    float state[HAND] = {};
    for (int s = 0; s < 1000; ++s) {
        const float angle = float(s * s);
        const b2Vec2 m = hand_move(state, 48.0f * b2Vec2(std::cos(angle), std::sin(angle)), s % (HAND_DELAY + 1));
        check(std::hypot(m.x, m.y) <= HAND_SPEED * 1.00001f, "moved faster than the hand can");
    }
    std::printf("delays 0 to %d exact\n", HAND_DELAY);
    return failed;
}
