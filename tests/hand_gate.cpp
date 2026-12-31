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
// the most (sideways, whole) acceleration in m/s2 while the policy asks for full-speed circles and sudden turns
std::pair<double, double> hardest(int hold, float mm) {
    double side = 0, all = 0;
    const double unit = hold * double(mm), second = hold / 120.0; // mm an action for one mouse unit
    for (int rate = 1; rate <= 40; ++rate) {                      // radians a second, then sudden turns
        float state[HAND] = {};
        b2Vec2 was(0.0f, 0.0f);
        for (int s = 0; s < 400; ++s) {
            const float angle = rate > 30 ? float(s * s) / float(rate) : float(rate * s * second);
            const b2Vec2 m = HumanHand{0, 1.0f, mm}.move(state, 48.0f * b2Vec2(std::cos(angle), std::sin(angle)), hold);
            const double grid = double(HAND_FINEST) / unit;
            check(std::fabs(std::remainder(m.x, grid)) < 1e-4, "moved finer than a hand can");
            const double to_ms2 = unit / second / second / 1000;
            all = std::max(all, double(std::hypot(m.x - was.x, m.y - was.y)) * to_ms2);
            const double speed = std::hypot(was.x, was.y);
            if (speed * unit / second > 50) { // mm/s; below it the grid hides the direction
                side = std::max(side, std::fabs(double(b2Cross(was, m))) / speed * to_ms2);
            }
            was = m;
        }
    }
    return {side, all};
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
        check(std::fabs(m.x - HAND_SPEED) < HAND_FINEST / HAND_MM / 4, "did not settle at full speed");
        const HumanHand quick{delay, 1.0f, HAND_MM, 2 * HAND_SPEED};
        for (int t = 0; t < 30; ++t) {
            m = quick.move(state, b2Vec2(48.0f, 0.0f), 4);
        }
        check(std::fabs(m.x - 2 * HAND_SPEED) < HAND_FINEST / HAND_MM / 4, "did not settle at a higher top speed");
    }
    float state[HAND] = {};
    for (int s = 0; s < 1000; ++s) {
        const float angle = float(s * s);
        const b2Vec2 m =
            HumanHand{s % (HAND_DELAY + 1)}.move(state, 48.0f * b2Vec2(std::cos(angle), std::sin(angle)), 4);
        check(std::hypot(m.x, m.y) <= HAND_SPEED + HAND_FINEST / HAND_MM / 4, "moved faster than the hand can");
    }
    // stroke from (mm, to twice that), then the fastest 1% of turns (ms) of the quickest and slowest tenth of 74 players
    // above 50 mm the game's own speed cap makes the hand slower than 73 of the 74, so only too quick is wrong there
    const double people[][3] = {{3, 47, 78}, {6, 62, 100}, {12, 78, 125}, {25, 94, 156}, {50, 135, INFINITY}};
    for (const int hold : {2, 4}) {
        std::printf("%d steps an action, fastest turns:", hold);
        for (const auto &[from, quickest, slowest] : people) {
            const double ms = fastest(hold, from, 2 * from);
            std::printf(" %.0f", ms);
            check(ms >= quickest && ms <= slowest, "turns unlike a professional");
        }
        std::puts(" ms");
        for (const float mm : {0.1f, HAND_MM, HAND_MM_MOST}) {
            const auto [side, all] = hardest(hold, mm);
            std::printf("  %.2f mm a unit: %.1f m/s2 sideways, %.1f in all\n", double(mm), side, all);
            // rounding both moves to the finest one adds a little on top, and turns the direction by up to 3 degrees
            const double slack = std::sqrt(2.0) * 1e-3 * double(HAND_FINEST) / std::pow(hold / 120.0, 2);
            check(side <= double(HAND_SIDEWAYS) + 0.05 * double(HAND_ACCEL) + slack,
                  "curved harder than a professional");
            check(all <= double(HAND_ACCEL) + slack, "pushed harder than a professional");
        }
    }
    return failed;
}
