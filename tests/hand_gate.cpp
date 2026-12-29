// the hand acts exactly `delay` actions late, never beats its speed and turns no faster than professional mouse users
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
// the shortest time from one turn to the next, in ms, averaged over two strokes of `from` to `to` mm
double fastest(int hold, double from, double to) {
    double best = INFINITY;
    for (int every = 1; every * hold <= 48; ++every) {
        for (int p = 0; p <= 40; ++p) {
            const float push = HAND_SPEED * std::pow(1.1f, float(-p));
            float state[HAND] = {};
            double at = 0, turned = 0, before = 0; // where the hand turned last, and the turn before that
            float went = 0.0f;
            int since = 0, last = 0;
            for (int s = 0; s < 40 * every; ++s, ++since) {
                const float sign = s / every % 2 == 0 ? 1.0f : -1.0f;
                const float x = HumanHand{0}.move(state, b2Vec2(sign * push, 0.0f), hold).x;
                if (x * went < 0.0f) {
                    const double size = std::min(std::fabs(at - turned), std::fabs(turned - before));
                    if (s > 20 * every && size >= from && size < to) {
                        best = std::min(best, (since + last) * hold / 0.24);
                    }
                    before = turned, turned = at, last = since, since = 0;
                }
                went = x, at += double(x) * hold * double(HAND_MM);
            }
        }
    }
    return best;
}
} // namespace

int main() {
    for (int delay = 0; delay <= HAND_DELAY; ++delay) {
        const HumanHand hand{delay};
        float state[HAND] = {};
        for (int s = 0; s < delay; ++s) {
            const b2Vec2 m = hand.move(state, b2Vec2(48.0f, 0.0f), 4);
            check(m.x == 0.0f && m.y == 0.0f, "moved before the delay was over");
        }
        check(hand.move(state, b2Vec2(48.0f, 0.0f), 4).x > 0.0f, "still waiting after the delay");
        b2Vec2 m(0.0f, 0.0f);
        for (int s = 0; s < 12; ++s) {
            m = hand.move(state, b2Vec2(48.0f, 0.0f), 4);
        }
        check(std::fabs(m.x - HAND_SPEED) < 1e-3f, "did not settle at full speed");
    }
    float state[HAND] = {};
    for (int s = 0; s < 1000; ++s) {
        const float angle = float(s * s);
        const b2Vec2 m =
            HumanHand{s % (HAND_DELAY + 1)}.move(state, 48.0f * b2Vec2(std::cos(angle), std::sin(angle)), 4);
        check(std::hypot(m.x, m.y) <= HAND_SPEED * 1.00001f, "moved faster than the hand can");
    }
    // stroke from (mm, to twice that), then the fastest 1% of turns (ms) of the quickest and slowest tenth of 74 players
    const double people[][3] = {{3, 47, 78}, {6, 62, 100}, {12, 78, 125}, {25, 94, 156}, {50, 135, 203}};
    for (const int hold : {2, 4}) {
        std::printf("%d steps an action, fastest turns:", hold);
        for (const auto &[from, quickest, slowest] : people) {
            const double ms = fastest(hold, from, 2 * from);
            std::printf(" %.0f", ms);
            check(ms >= quickest && ms <= slowest, "turns unlike a professional");
        }
        std::puts(" ms");
    }
    return failed;
}
