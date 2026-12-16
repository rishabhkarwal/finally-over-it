#pragma once

// the agent's view of one game: reset to the level start, step with a held mouse delta, observe internal state

#include <array>
#include <memory>
#include <string>

#include "level_start.hpp"

namespace goi {

// player xy, then per chain body: xy relative to the player, angle, velocity, angular velocity, then PlayerControl
constexpr int OBS = 2 + CHAIN * 6 + 9;

// one mouse delta held for `hold` frames, each a whole game frame
inline void step(Game &g, float mouse_x, float mouse_y, int hold) {
    for (int k = 0; k < hold; k++) {
        fixed_update(g, mouse_x, mouse_y);
        physics_step(g);
        contact_callbacks(g, nullptr);
        late_update(g);
    }
}

inline void observe(const Game &g, float *out) {
    const b2Vec2 p = g.body[1]->GetPosition();
    *out++ = p.x;
    *out++ = p.y;
    for (const b2Body *b : g.body) {
        *out++ = b->GetPosition().x - p.x;
        *out++ = b->GetPosition().y - p.y;
        *out++ = b->GetAngle();
        *out++ = b->GetLinearVelocity().x;
        *out++ = b->GetLinearVelocity().y;
        *out++ = b->GetAngularVelocity();
    }
    // PlayerControl's state carried between frames, which the next FixedUpdate reads
    const PlayerControl &c = g.pc;
    for (const float v : {static_cast<float>(c.mouse_snap), static_cast<float>(c.inputs_to_skip), c.pause_input_timer,
                          c.mouse_velocity_average, c.old_angle, c.old_mouse.x, c.old_mouse.y, c.mw.x, c.mw.y}) {
        *out++ = v;
    }
}

} // namespace goi
