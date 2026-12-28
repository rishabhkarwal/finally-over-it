// the hand acts exactly `delay` actions late, needs 3 actions to reverse, never beats its speed, and slips by a tenth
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
        Hand hand(1);
        float state[HAND] = {};
        const float *speed = state + HAND - 2;
        for (int s = 0; s < delay; ++s) {
            const b2Vec2 m = hand.move(state, b2Vec2(48.0f, 0.0f), delay);
            check(m.x == 0.0f && m.y == 0.0f, "moved before the delay was over");
        }
        for (int s = 0; s < 6; ++s) {
            hand.move(state, b2Vec2(48.0f, 0.0f), delay);
        }
        check(std::fabs(speed[0] - 1.0f) < 1e-5f, "did not reach full speed");
        for (int s = 0; s < delay + 3; ++s) {
            check(speed[0] > -0.99f, "reversed in under 3 actions"), hand.move(state, b2Vec2(-48.0f, 0.0f), delay);
        }
        check(std::fabs(speed[0] + 1.0f) < 1e-5f, "did not reverse in 3 actions");
    }
    Hand hand(1);
    float state[HAND] = {};
    double sum = 0, squares = 0;
    constexpr int DRAWS = 200000;
    for (int s = 0; s < DRAWS; ++s) {
        const b2Vec2 m = hand.move(state, b2Vec2(6.0f, 0.0f), 0);
        check(std::hypot(m.x, m.y) <= HAND_SPEED * 1.00001f, "moved faster than the hand can");
        sum += double(m.y) / 6, squares += double(m.y) / 6 * double(m.y) / 6;
    }
    const double mean = sum / DRAWS, spread = std::sqrt(squares / DRAWS - mean * mean);
    check(std::fabs(mean) < 0.003 && std::fabs(spread - double(SLIP)) < 0.003, "slips by the wrong amount");
    std::printf("delays 0 to %d exact; sideways slip %.4f of the movement\n", HAND_DELAY, spread);
    return failed;
}
