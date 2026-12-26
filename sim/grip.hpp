#pragma once

#include "player_control.hpp"

#include <cmath>

// whether the pot or the hammer tip holds on to the terrain it touches, or slides along it
namespace goi {

struct GripRule {
    float hold_radius; // a contact this close to where it was last caught still holds
    float slip_ratio;  // tangent against normal impulse at which a held contact breaks away
    float slip_speed;  // and the least speed for that
};

constexpr GripRule POT_GRIP{0.07f, 6.0f, 2.0f};
constexpr GripRule HAMMER_GRIP{0.03f, 5.0f, 0.3f};

struct Grip {
    bool holds;
    float strain;
};

// adds one contact point, given the `count` points where this collider was last caught
inline void add_contact(Grip &g, const GripRule &rule, const Vec2 *caught, int count, Vec2 at, float normal_impulse,
                        float tangent_impulse) {
    if (count == 0) {
        return;
    }
    const double ratio = (1.0 + double(std::fabs(tangent_impulse))) / (1.0 + double(std::fabs(normal_impulse)));
    g.strain = mono::max(mono::r4(ratio), g.strain);
    for (int i = 0; i < count && !g.holds; ++i) {
        g.holds = mono::magnitude(mono::sub(caught[i], at)) < rule.hold_radius;
    }
}

inline bool slides(const Grip &g, const GripRule &rule, float speed) {
    return !g.holds || (g.strain > rule.slip_ratio && speed > rule.slip_speed);
}

} // namespace goi
