// what the policy sees: body directions, terrain rays and the way ahead; and progress for the reward
#pragma once
#include "frame_world.hpp"

struct RoutePoint {
    float32 x, y, s;
}; // the game's own level spline as a polyline; s is the length up to here
constexpr int POT_RAYS = 24, TIP_RAYS = 16, AHEAD = 3,
              VIEW = 2 + CHAIN_BODIES * 7 + 9 + POT_RAYS + TIP_RAYS + 2 * AHEAD;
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

// how far a ray from p along d gets before terrain, as a fraction of its length; terrain bodies never move
inline float32 ray(const Level &lv, b2Vec2 p, b2Vec2 d) {
    float32 best = 1.0f;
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
        for (int k = 0; k < s->m_count; ++k) {
            const b2Vec2 n = s->m_normals[k], v = s->m_vertices[k];
            const float32 gap = n.x * (v.x - p.x) + n.y * (v.y - p.y), speed = n.x * d.x + n.y * d.y;
            if (speed == 0.0f) {
                if (gap < 0.0f) {
                    in = 2.0f;
                }
            } else if (speed < 0.0f) {
                in = b2Max(in, gap / speed);
            } else {
                out = b2Min(out, gap / speed);
            }
        }
        if (in <= out) {
            best = in;
        }
    }
    return best;
}

constexpr int RAYS = POT_RAYS + TIP_RAYS, FIRST_RAY = 2 + CHAIN_BODIES * 7 + 9, TIP_AT = 2 + (CHAIN_BODIES - 1) * 7;
// ray k of the two fans, for a view that already holds the bodies
inline float32 fan_ray(const Level &lv, const View &y, int k) {
    // the fans turn by a fixed angle, so no trig is needed: 1/24 and 1/16 of a circle
    const bool pot = k < POT_RAYS;
    const float32 c = pot ? 0.965925826f : 0.923879533f, s = pot ? 0.258819045f : 0.382683432f;
    b2Vec2 d(pot ? 12.0f : 4.0f, 0.0f);
    for (int q = pot ? 0 : POT_RAYS; q < k; ++q) {
        d = b2Vec2(d.x * c - d.y * s, d.x * s + d.y * c);
    }
    return ray(lv, b2Vec2(y.v[0] + (pot ? 0.0f : y.v[TIP_AT]), y.v[1] + (pot ? 0.0f : y.v[TIP_AT + 1])), d);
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

// everything but the rays, which are left at full length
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
    out.v[at++] = float32(f.pc.mouse_snap), out.v[at++] = float32(f.pc.inputs_to_skip),
    out.v[at++] = f.pc.pause_input_timer, out.v[at++] = f.pc.mouse_velocity_average, out.v[at++] = f.pc.old_angle;
    out.v[at++] = f.pc.old_mouse.x, out.v[at++] = f.pc.old_mouse.y, out.v[at++] = f.pc.mw.x, out.v[at++] = f.pc.mw.y;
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
}
inline void view(const Level &lv, const FrameLevel &fl, const RoutePoint *route, int points, const World &w,
                 const Frame &f, View &out) {
    view_bodies(fl, route, points, w, f, out);
    for (int k = 0; k < RAYS; ++k) {
        out.v[FIRST_RAY + k] = fan_ray(lv, out, k);
    }
}
