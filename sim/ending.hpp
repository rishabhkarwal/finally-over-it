#pragma once

// the ending above the mountain: GravityControl's zero-gravity zone with its wells, and the two Teleporters

#include <Box2D/Box2D.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

#include "contacts.hpp"
#include "player_control.hpp"
#include "transform.hpp"

namespace goi {

// GravityControl.gravityWells in order, as world positions from the level1 scene
constexpr std::array<Vec2, 5> GRAVITY_WELLS = {{{0x1.fc766cp+5F, 0x1.a7ee2cp+8F},
                                                {0x1.4b6e68p+6F, 0x1.b93af8p+8F},
                                                {0x1.266666p+6F, 0x1.87c51ep+8F},
                                                {0x1.4edcd2p+5F, 0x1.9587c6p+8F},
                                                {0x1.50766cp+5F, 0x1.bd07c6p+8F}}};

// the Teleporter transforms' world x, right then left; each sends the player to the other's
constexpr std::array<float, 2> TELEPORTER_X = {0x1.9dc74cp+6F, 0x1.68b6ccp+4F};

struct Teleporter {
    const ContactCollider *collider = nullptr;
    bool should_teleport = false;
    bool should_enable = false;
    bool enabled = true;
};

struct Ending {
    const ContactCollider *zone = nullptr;
    float zone_top = 0.0F;
    std::array<Teleporter, 2> teleporters{};
    // GravityControl.creditsUp: the pot or the tip left through the zone's top
    bool won = false;
};

// finds the three triggers by the lower corner of their boxes, since ids differ between recordings
inline Ending find_ending(const b2World &w, const ContactListener &listener) {
    Ending e;
    for (const b2Body *b = w.GetBodyList(); b != nullptr; b = b->GetNext()) {
        for (const b2Fixture *f = b->GetFixtureList(); f != nullptr; f = f->GetNext()) {
            if (!f->IsSensor() || b->GetType() != b2_staticBody) {
                continue;
            }
            b2AABB box;
            f->GetShape()->ComputeAABB(&box, b->GetTransform(), 0);
            const auto corner = [&](float x, float y) {
                return std::abs(box.lowerBound.x - x) < 0.01F && std::abs(box.lowerBound.y - y) < 0.01F;
            };
            if (corner(-11.169F, 357.890F)) {
                e.zone = listener.of(f);
                // Bounds.max.y through Collider2D::GetBounds: center + extents in float32
                e.zone_top =
                    (box.lowerBound.y + box.upperBound.y) * 0.5F + (box.upperBound.y - box.lowerBound.y) * 0.5F;
            } else if (corner(102.435F, 365.690F)) {
                e.teleporters[0].collider = listener.of(f);
            } else if (corner(21.535F, 368.294F)) {
                e.teleporters[1].collider = listener.of(f);
            }
        }
    }
    if (e.zone == nullptr || e.teleporters[0].collider == nullptr || e.teleporters[1].collider == nullptr) {
        throw std::runtime_error("the world lacks the zero-gravity zone or a teleporter");
    }
    return e;
}

// Physics2D.gravity's setter: only a gravity that is not zero wakes the sleeping bodies it acts on
inline void set_gravity(b2World &w, b2Vec2 gravity) {
    w.SetGravity(gravity);
    if (gravity.x == 0.0F && gravity.y == 0.0F) {
        return;
    }
    for (b2Body *b = w.GetBodyList(); b != nullptr; b = b->GetNext()) {
        if (b->GetType() == b2_dynamicBody && b->GetGravityScale() != 0.0F && !b->IsAwake()) {
            b->SetAwake(true);
        }
    }
}

// one well's pull on a body: 2500f / gvec.sqrMagnitude * gvec.normalized
inline Vec2 well_force(Vec2 well, Vec2 body) {
    const Vec2 gvec = mono::sub(well, body);
    return mono::mul(mono::normalized(gvec), mono::r4(2500.0 / static_cast<double>(mono::sqr_magnitude(gvec))));
}

// GravityControl's OnTrigger messages; each collider of a body pulls it again
inline void zone_message(Ending &e, b2World &w, std::uint32_t state, const ContactCollider &other) {
    b2Body *b = other.rb_body;
    if (state == 1) {
        set_gravity(w, {0.0F, 0.0F});
    } else if (b == nullptr) {
        return;
    } else if (state != 2) {
        for (std::size_t i = 0; i < GRAVITY_WELLS.size() && !e.won; ++i) {
            const Vec2 f = well_force(GRAVITY_WELLS[i], {b->GetPosition().x, b->GetPosition().y});
            b->ApplyForceToCenter({f.x, f.y}, true);
        }
    } else if (!(static_cast<double>(b->GetPosition().y) > static_cast<double>(e.zone_top) - 5.0)) {
        set_gravity(w, {0.0F, -30.0F});
    } else if (!e.won) {
        set_gravity(w, {0.0F, 1.2F});
        e.won = true;
    }
}

// SendContactCallbacks' trigger items; no script gets both kinds, so they run apart from the collisions
inline void send_trigger_callbacks(const std::vector<ContactEvent> &events, Ending &e, b2World &w,
                                   const b2Body *player) {
    for (const ContactEvent &ev : events) {
        if (ev.state == 0 || !ev.trigger) {
            continue;
        }
        for (const auto &[self, other] : {std::pair{ev.col_a, ev.col_b}, std::pair{ev.col_b, ev.col_a}}) {
            if (self == e.zone) {
                zone_message(e, w, ev.state, *other);
            }
            for (Teleporter &t : e.teleporters) {
                // only the collider on the Player object itself counts, not those on its children
                if (self == t.collider && other->rb_body == player && other->go == other->rb_go) {
                    t.should_teleport |= ev.state == 1 && t.enabled;
                    t.should_enable |= ev.state == 2;
                }
            }
        }
    }
}

// Teleporter.LateUpdate on both: Player and Cursor keep their offset; true when they moved
inline bool teleport(Ending &e, Hierarchy &h) {
    bool moved = false;
    for (std::size_t i = 0; i < e.teleporters.size(); ++i) {
        Teleporter &t = e.teleporters.at(i);
        t.enabled |= t.should_enable;
        t.should_enable = false;
        if (!t.should_teleport) {
            continue;
        }
        e.teleporters.at(1 - i).enabled = false;
        const F4 player = h.local[1].pos, cursor = h.local[0].pos;
        const float x = TELEPORTER_X.at(1 - i);
        set_position(h, 1, {x, player.y, player.z, 0.0F});
        set_position(
            h, 0,
            {x + (cursor.x - player.x), player.y + (cursor.y - player.y), player.z + (cursor.z - player.z), 0.0F});
        t.should_teleport = false;
        t.enabled = false;
        t.should_enable = true;
        moved = true;
    }
    return moved;
}

} // namespace goi
