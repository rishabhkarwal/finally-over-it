// native sensors, a port of sim/backend.py's ray fans and obs scalars
//
// fills the 85 physics dims of the 89-dim obs; Python adds the 4 goal dims after index 13
//   [px, py, vx, vy, sin(ang), cos(ang), angvel, ext, ext_vel, tip_x, tip_y, touch, grnd]  13
//   + terrain[32] + normals[32] + tip_rays[8]                                                72
#pragma once
#include <Box2D/Box2D.h>
#include "goi_world.hpp"
#include "control.hpp"
#include <cmath>
#include <cstdint>

namespace goi {

// constants from sim/backend.py
static constexpr int   TERRAIN_RAYS = 32;
static constexpr float TERRAIN_RANGE = 12.0f;
static constexpr int   TIP_RAYS = 8;
static constexpr float TIP_RANGE = 3.0f;
static constexpr float POT_GROUND_RANGE = 1.4f;
static constexpr double FOVEA_HALF_DEG = 45.0;
static constexpr int   FOVEA_RAYS = 22;
static constexpr double S_DEG2RAD = M_PI / 180.0;
static constexpr double S_RAD2DEG = 180.0 / M_PI;

static constexpr int OBS_SCALARS = 13;
static constexpr int OBS_PHYS = OBS_SCALARS + 2 * TERRAIN_RAYS + TIP_RAYS;  // 85

// foveated ray offset in radians from the terrain heading, as HarmonyPatches.cs RayOffset(i)
inline double ray_offset(int i) {
    double half = FOVEA_HALF_DEG * S_DEG2RAD;
    if (i < FOVEA_RAYS)
        return -half + (2.0 * half * i) / (FOVEA_RAYS - 1);
    int rear = TERRAIN_RAYS - FOVEA_RAYS;
    int j = i - FOVEA_RAYS;
    double sweep = (2.0 * M_PI) - (2.0 * half);
    return half + sweep * ((j + 0.5) / rear);
}

// closest static fixture along a ray, casting past dynamic rig fixtures, as backend._ClosestStaticRayCast
struct ClosestStaticRayCast : public b2RayCastCallback {
    bool hit = false;
    float fraction = 1.0f;
    b2Vec2 normal{0.0f, 1.0f};
    float ReportFixture(b2Fixture* fixture, const b2Vec2& /*point*/,
                        const b2Vec2& n, float frac) override {
        if (fixture->GetBody()->GetType() != b2_staticBody)
            return -1.0f;  // skip dynamic without clipping
        if (frac < fraction || !hit) {
            hit = true; fraction = frac; normal = n;
        }
        return frac;  // clip to the closest static hit so far
    }
};

// cast one ray from origin at an absolute angle over max_range
inline ClosestStaticRayCast cast_static(b2World* world, b2Vec2 origin,
                                        double angle, float range) {
    b2Vec2 p2(origin.x + (float)(std::cos(angle)) * range,
              origin.y + (float)(std::sin(angle)) * range);
    ClosestStaticRayCast cb;
    // skip zero or NaN rays: b2DynamicTree::RayCast asserts on them, and pybox2d, with asserts off, reports no hit
    b2Vec2 d = p2 - origin;
    float len2 = d.x * d.x + d.y * d.y;
    if (std::isfinite(origin.x) && std::isfinite(origin.y) &&
        std::isfinite(len2) && len2 > 0.0f) {
        world->RayCast(&cb, origin, p2);
    }
    return cb;
}

// hammer_touching: any tip fixture touching a static fixture
inline bool hammer_touching(GOIWorld& w) {
    b2Body* tip = w.tip;
    for (b2ContactEdge* ce = tip->GetContactList(); ce; ce = ce->next) {
        b2Contact* c = ce->contact;
        if (!c->IsTouching()) continue;
        b2Fixture* fa = c->GetFixtureA();
        b2Fixture* fb = c->GetFixtureB();
        b2Body* other = (fa->GetBody() == tip) ? fb->GetBody() : fa->GetBody();
        // count only static contacts; every rig body is dynamic, so this also drops rig-on-rig contacts
        if (other->GetType() != b2_staticBody) continue;
        return true;
    }
    return false;
}

inline bool pot_grounded(GOIWorld& w) {
    b2Vec2 o = w.pot->GetPosition();
    auto cb = cast_static(w.world, o, -M_PI / 2.0, POT_GROUND_RANGE);
    return cb.hit;
}

// fill one world's 85 physics dims into out[0..84], with ctl's offsets so angle, ext and the ray fan match the game
inline void fill_obs(GOIWorld& w, HammerControl& ctl, float* out) {
    b2Body* pot = w.pot;
    b2Vec2 pp = pot->GetPosition();
    b2Vec2 pv = pot->GetLinearVelocity();
    double base_ang_deg = (double)w.hj->GetJointAngle() * S_RAD2DEG + ctl.angle_offset_deg;
    double base_ang = base_ang_deg * S_DEG2RAD;
    double angle_rad = base_ang_deg * S_DEG2RAD;  // hammer_angle in rad

    double ext = (double)w.sj->GetJointTranslation() + ctl.ext_offset;
    double ext_vel = (double)w.sj->GetJointSpeed();
    double angvel = (double)w.hj->GetJointSpeed() * S_RAD2DEG;
    b2Vec2 tp = w.tip->GetPosition();

    int k = 0;
    out[k++] = pp.x; out[k++] = pp.y; out[k++] = pv.x; out[k++] = pv.y;
    out[k++] = (float)std::sin(angle_rad);
    out[k++] = (float)std::cos(angle_rad);
    out[k++] = (float)angvel;
    out[k++] = (float)ext;
    out[k++] = (float)ext_vel;
    out[k++] = tp.x; out[k++] = tp.y;
    bool touch = hammer_touching(w);
    bool grnd = pot_grounded(w);
    out[k++] = touch ? 1.0f : 0.0f;
    out[k++] = grnd ? 1.0f : 0.0f;

    // terrain fan of 32 from the pot
    b2Vec2 o = pp;
    for (int i = 0; i < TERRAIN_RAYS; ++i) {
        double ang = base_ang + ray_offset(i);
        auto cb = cast_static(w.world, o, ang, TERRAIN_RANGE);
        out[k + i] = cb.hit ? cb.fraction : 1.0f;                 // terrain
        out[k + TERRAIN_RAYS + i] = cb.hit ? (cb.normal.y + 1.0f) * 0.5f : 0.5f;  // normal
    }
    k += 2 * TERRAIN_RAYS;
    // 8 tip rays from the tip, evenly spaced from the base heading
    b2Vec2 to = tp;
    for (int i = 0; i < TIP_RAYS; ++i) {
        double ang = base_ang + (2.0 * M_PI * i) / TIP_RAYS;
        auto cb = cast_static(w.world, to, ang, TIP_RANGE);
        out[k + i] = cb.hit ? cb.fraction : 1.0f;
    }
}

}  // namespace goi
