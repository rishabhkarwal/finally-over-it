// what the policy sees: body directions, terrain rays and the way ahead; and progress for the reward
#pragma once
#include "frame_world.hpp"

struct RoutePoint {
    float32 x, y, s;
}; // the game's own level spline as a polyline; s is the length up to here
// inputs are only ever added at the end, so a net saved with fewer still loads
constexpr int POT_RAYS = 24, TIP_RAYS = 16, RAYS = POT_RAYS + TIP_RAYS, AHEAD = 3, FIRST_RAY = 2 + CHAIN_BODIES * 7 + 9,
              FIRST_GRIP = FIRST_RAY + RAYS + 2 * AHEAD, FIRST_NORMAL = FIRST_GRIP + 4 * SCRIPTS + 2, HAND_DELAY = 4,
              HAND = 2 * HAND_DELAY + 4, // the human hand's state, 0 without one; see learner/hand.hpp
    FIRST_HAND = FIRST_NORMAL + 2 * RAYS, FIRST_PLACE = FIRST_HAND + HAND, WAVES = 6,
              FIRST_FAR = FIRST_PLACE + 2 * 4 * WAVES;
// -DFAR_SIGHT adds two denser, longer fans after the older inputs, so that a net without them still loads
#ifdef FAR_SIGHT
constexpr int FAR_POT_RAYS = 48, FAR_TIP_RAYS = 32;
#else
constexpr int FAR_POT_RAYS = 0, FAR_TIP_RAYS = 0;
#endif
constexpr int FAR_RAYS = FAR_POT_RAYS + FAR_TIP_RAYS, ALL_RAYS = RAYS + FAR_RAYS,
              FIRST_FAR_NORMAL = FIRST_FAR + FAR_RAYS, VIEW = FIRST_FAR + 3 * FAR_RAYS;
struct View {
    float32 v[VIEW];
    float32 progress, offRoute; // offRoute is -1 once the game is won
};
constexpr int VIEW_STRIDE = VIEW + 2;   // floats from one view to the next
constexpr uint32 NOT_FINITE = 1u << 31; // an overflow flag: the view holds a NaN or an infinity
inline uint32 view_flags(const View &y) {
    for (int k = 0; k < VIEW; ++k) {
        if (!b2IsValid(y.v[k])) {
            return NOT_FINITE;
        }
    }
    return b2IsValid(y.progress) ? 0u : NOT_FINITE;
}

struct Hit {
    float32 far;   // as a fraction of the ray's length, 1 for no terrain
    b2Vec2 normal; // of the surface; 0 for no terrain, or when the ray starts inside it
};
// how far a ray from p along d gets before terrain; terrain bodies never move
inline Hit ray(const Level &lv, b2Vec2 p, b2Vec2 d) {
    float32 best = 1.0f;
    b2Vec2 normal(0.0f, 0.0f);
    const float32 at[2] = {p.x, p.y}, along[2] = {d.x, d.y}, inverse[2] = {1.0f / d.x, 1.0f / d.y};
    for (int i = 0; i < lv.nodeCount;) {
        const TerrainNode node = lv.nodes[i];
        float32 in = 0.0f, out = best;
        const float32 low[2] = {node.box.lowerBound.x, node.box.lowerBound.y},
                      high[2] = {node.box.upperBound.x, node.box.upperBound.y};
        for (int k = 0; k < 2; ++k) {
            if (along[k] == 0.0f) {
                if (at[k] < low[k] || at[k] > high[k]) {
                    in = 2.0f;
                }
                continue;
            }
            const float32 a = (low[k] - at[k]) * inverse[k], b = (high[k] - at[k]) * inverse[k];
            in = b2Max(in, b2Min(a, b)), out = b2Min(out, b2Max(a, b));
        }
        if (in > out) {
            i = node.next;
            continue;
        }
        ++i;
        if (node.id < 0 || lv.proxy[node.id].sensor || lv.proxy[node.id].circle) {
            continue;
        }
        const b2PolygonShape *s = static_cast<const b2PolygonShape *>(shape_of(lv, node.id));
        in = 0.0f, out = best;
        b2Vec2 face(0.0f, 0.0f);
        for (int k = 0; k < s->m_count; ++k) {
            const b2Vec2 n = s->m_normals[k], v = s->m_vertices[k];
            const float32 gap = n.x * (v.x - p.x) + n.y * (v.y - p.y), speed = n.x * d.x + n.y * d.y;
            if (speed == 0.0f) {
                if (gap < 0.0f) {
                    in = 2.0f;
                }
            } else if (speed < 0.0f) {
                const float32 enters = gap / speed;
                if (enters > in) {
                    in = enters, face = n;
                }
            } else {
                out = b2Min(out, gap / speed);
            }
        }
        if (in <= out) {
            best = in, normal = face;
        }
    }
    return {best, normal};
}

constexpr int TIP_AT = 2 + (CHAIN_BODIES - 1) * 7;
// fills in ray k of all the fans, for a view that already holds the bodies
inline void fan_ray(const Level &lv, View &y, int k) {
    const bool distant = k >= RAYS;
    const int own = distant ? k - RAYS : k, pots = distant ? FAR_POT_RAYS : POT_RAYS;
    const bool pot = own < pots;
    // the fans turn by a fixed angle, so no trig is needed: 1/24 and 1/16 of a circle, or 1/48 and 1/32
    const float32 c = distant ? (pot ? 0.991444861f : 0.980785280f)
                      : pot   ? 0.965925826f
                              : 0.923879533f,
                  s = distant ? (pot ? 0.130526192f : 0.195090322f)
                      : pot   ? 0.258819045f
                              : 0.382683432f;
    b2Vec2 d(distant ? (pot ? 40.0f : 12.0f) : pot ? 12.0f : 4.0f, 0.0f);
    for (int q = pot ? 0 : pots; q < own; ++q) {
        d = b2Vec2(d.x * c - d.y * s, d.x * s + d.y * c);
    }
    const Hit hit = ray(lv, b2Vec2(y.v[0] + (pot ? 0.0f : y.v[TIP_AT]), y.v[1] + (pot ? 0.0f : y.v[TIP_AT + 1])), d);
    y.v[(distant ? FIRST_FAR : FIRST_RAY) + own] = hit.far;
    const int normal = (distant ? FIRST_FAR_NORMAL : FIRST_NORMAL) + 2 * own;
    y.v[normal] = hit.normal.x, y.v[normal + 1] = hit.normal.y;
}

inline b2Vec2 on_route(const RoutePoint *route, int points, float32 s) {
    int k = 0;
    while (k < points - 2 && route[k + 1].s < s) {
        ++k;
    }
    const RoutePoint a = route[k], b = route[k + 1];
    const float32 u = b2Min((s - a.s) / (b.s - a.s), 1.0f);
    return b2Vec2(a.x + (b.x - a.x) * u, a.y + (b.y - a.y) * u);
}

// a triangle wave between -1 and 1; exact arithmetic only, so every backend agrees on its bits
inline float32 wave(float32 turns) {
    return 4.0f * b2Abs(turns - floorf(turns) - 0.5f) - 1.0f;
}

// everything but the rays, which are left at full length with no surface
inline void view_bodies(const FrameLevel &fl, const RoutePoint *route, int points, const World &w, const Frame &f,
                        View &out) {
    const b2Vec2 p = w.b[fl.chain[1]].xf.p;
    int at = 0;
    out.v[at++] = p.x, out.v[at++] = p.y;
    for (int k = 0; k < CHAIN_BODIES; ++k) {
        const WBody &b = w.b[fl.chain[k]];
        out.v[at++] = b.xf.p.x - p.x, out.v[at++] = b.xf.p.y - p.y, out.v[at++] = b.xf.q.c, out.v[at++] = b.xf.q.s,
        out.v[at++] = b.v.x, out.v[at++] = b.v.y, out.v[at++] = b.w;
    }
    out.v[at++] = float32(f.pc.tip_snapped), out.v[at++] = float32(f.pc.moves_to_skip), out.v[at++] = f.pc.wait,
    out.v[at++] = f.pc.hand_speed, out.v[at++] = f.pc.last_drive;
    out.v[at++] = f.pc.mouse.x, out.v[at++] = f.pc.mouse.y;
    out.v[at++] = f.pc.anchor.x, out.v[at++] = f.pc.anchor.y;
    for (int k = 0; k < RAYS; ++k) {
        out.v[at++] = 1.0f;
    }
    float32 nearest = b2_maxFloat, s = 0.0f;
    for (int k = 0; k + 1 < points; ++k) {
        const RoutePoint a = route[k], b = route[k + 1];
        const float32 ex = b.x - a.x, ey = b.y - a.y,
                      u = b2Clamp(((p.x - a.x) * ex + (p.y - a.y) * ey) / (ex * ex + ey * ey), 0.0f, 1.0f);
        const float32 gx = a.x + ex * u - p.x, gy = a.y + ey * u - p.y, far = gx * gx + gy * gy;
        if (far < nearest) {
            nearest = far, s = a.s + (b.s - a.s) * u;
        }
    }
    out.progress = s, out.offRoute = w.ending & WON ? -1.0f : b2Sqrt(nearest);
    for (int k = 0; k < AHEAD; ++k) {
        const b2Vec2 q = on_route(route, points, s + float32(4 << k));
        out.v[at++] = q.x - p.x, out.v[at++] = q.y - p.y;
    }
    // the pot's grip and the hammer's: sliding, touching, and where it caught hold, from its own body
    for (int k = 0; k < SCRIPTS; ++k) {
        const Script &g = f.script[k];
        const b2Vec2 own = w.b[fl.script[k].rb].xf.p;
        const int n = first_point(g, g.keys);
        float32 x = 0.0f, y = 0.0f;
        for (int q = 0; q < n; ++q) {
            x += g.point[q].x - own.x, y += g.point[q].y - own.y;
        }
        const float32 count = float32(b2Max(n, 1));
        out.v[at++] = float32(g.slide), out.v[at++] = g.keys ? 1.0f : 0.0f;
        out.v[at++] = x / count, out.v[at++] = y / count;
    }
    const b2Vec2 far = on_route(route, points, s + 32.0f);
    out.v[at++] = far.x - p.x, out.v[at++] = far.y - p.y;
    while (at < FIRST_PLACE) {
        out.v[at++] = 0.0f;
    }
    // where the pot and the hammer's tip are: scaled over the whole mountain, 1 m of the plain position is under 0.01
    const b2Vec2 tip = w.b[fl.chain[CHAIN_BODIES - 1]].xf.p;
    const float32 place[4] = {p.x, p.y, tip.x, tip.y};
    for (int k = 0; k < 4; ++k) {
        float32 turns = place[k] * 0.5f; // wavelengths of 2 m to 64 m
        for (int q = 0; q < WAVES; ++q, turns *= 0.5f) {
            out.v[at++] = wave(turns), out.v[at++] = wave(turns + 0.25f);
        }
    }
    while (at < VIEW) {
        out.v[at] = at < FIRST_FAR_NORMAL ? 1.0f : 0.0f, ++at;
    }
}
inline void view(const Level &lv, const FrameLevel &fl, const RoutePoint *route, int points, const World &w,
                 const Frame &f, View &out) {
    view_bodies(fl, route, points, w, f, out);
    for (int k = 0; k < ALL_RAYS; ++k) {
        fan_ray(lv, out, k);
    }
}
