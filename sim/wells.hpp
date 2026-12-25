#pragma once

// the zero-gravity zone's constants and pull, with no engine types, so the GPU worlds share them

#include "player_control.hpp"

namespace goi {

// GravityControl.gravityWells in order, as world positions from the level1 scene
constexpr Vec2 GRAVITY_WELLS[5] = {{0x1.fc766cp+5F, 0x1.a7ee2cp+8F},
                                   {0x1.4b6e68p+6F, 0x1.b93af8p+8F},
                                   {0x1.266666p+6F, 0x1.87c51ep+8F},
                                   {0x1.4edcd2p+5F, 0x1.9587c6p+8F},
                                   {0x1.50766cp+5F, 0x1.bd07c6p+8F}};

// the Teleporter transforms' world x, right then left; each sends the player to the other's
constexpr float TELEPORTER_X[2] = {0x1.9dc74cp+6F, 0x1.68b6ccp+4F};

// one well's pull on a body: 2500f / gvec.sqrMagnitude * gvec.normalized
inline Vec2 well_force(Vec2 well, Vec2 body) {
    const Vec2 gvec = mono::sub(well, body);
    return mono::mul(mono::normalized(gvec), mono::r4(2500.0 / static_cast<double>(mono::sqr_magnitude(gvec))));
}

} // namespace goi
