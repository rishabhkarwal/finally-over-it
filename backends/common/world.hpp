// b2World::Step on one compact world with no allocation, so the same source runs on the CPU and the GPU
// bodies keep the game's body list order; terrain, shapes and constant body data live once in a shared Level
// altered from Box2D 2.3.0, copyright (c) 2006-2011 Erin Catto; zlib licence in third_party/box2d/License.txt
#pragma once
#include "full.hpp"
#ifndef LAP
#define LAP(k)
#endif
#include "narrow.hpp"
#include "terrain.hpp"
#include <Box2D/Dynamics/b2TimeStep.h>

constexpr int WB = 16, WP = 31, WC = 224, WJ = 8, MAX_PAIRS = 224, MAX_SOLID = 64;

struct ProxyInfo {
    int body, mover, leaf; // mover: index into World::fat, or -1 for terrain, which has a leaf in the tree
    uint32 circle, sensor;
    float32 radius, friction, restitution;
};
enum : uint32 { BODY_BULLET = 16 };
struct LevelBody {
    uint32 bits, movers; // movers: mask of its fixtures in World::fat
    b2Vec2 localCenter;
    float32 gravityScale, linearDamping, angularDamping, m, i;
};
struct Level {
    const char *shapes; // SHAPE_BYTES for each proxy id
    const ProxyInfo *proxy;
    const uint32 *collide; // for each proxy id, the mask of movers it may touch
    const TerrainNode *nodes;
    int nodeCount;
    b2Vec2 gravity;
    int mover[WP]; // proxy ids, increasing
    LevelBody body[WB];
};

struct WBody {
    b2Vec2 c0, c;
    float32 a0, a, alpha0;
    b2Vec2 v;
    float32 w;
    b2Vec2 force;
    float32 torque, sleepTime;
    b2Transform xf;
};
enum : uint8 { C_TOUCHING = 1, C_ENABLED = 2, C_SENSOR = 4, C_TOI = 8, C_ISLAND = 16 };
constexpr int C_EDGE = 5; // flags from this bit up: the low bits of the edge that last kept two polygons apart
struct WContact {
    uint16 a, b; // proxy ids
    uint8 bodyA, bodyB, flags, toiCount;
    float32 friction, restitution, toi;
    b2Manifold m;
};
// CUDA works on worlds where they are stored, which only inlined code can do
#ifdef __CUDA__
#define WORLD_INLINE inline __attribute__((always_inline))
#define OWN_LOAD(type, x) (*const_cast<const volatile type *>(&(x))) // never merged with a load from the level
#else
#define WORLD_INLINE inline
#define OWN_LOAD(type, x) (x)
#endif

struct World {
    WBody b[WB];
    b2AABB fat[WP];
    float32 friction[WP], restitution[WP];
    FJoint j[WJ]; // bits hold world body indices
    float32 invDt0;
    uint32 awake, moved; // masks of bodies and of movers
    uint32 overflow;     // a fixed capacity was too small: the world is no longer the game's
    int nc;
    uint8 jorder[WJ]; // world list order
    // contacts from oldest to newest, the reverse of the world list; past nc come the free slots
    uint8 order[WC];
    WContact c[WC];
    uint32 ending; // the zero-gravity zone's and the teleporters' state; 0 at the level start
};
// each teleporter, right then left, has three bits of its own from TELEPORTER_BITS up
enum : uint32 { NO_GRAVITY = 1, UP_GRAVITY = 2, WON = 4, TELEPORTER_OFF = 1, SHOULD_TELEPORT = 2, SHOULD_ENABLE = 4 };
constexpr int TELEPORTER_BITS = 3;
inline b2Vec2 gravity_of(const Level &lv, const World &w) {
    if (w.ending & NO_GRAVITY) {
        return b2Vec2(0.0f, 0.0f);
    }
    return w.ending & UP_GRAVITY ? b2Vec2(0.0f, 1.2f) : lv.gravity;
}

// each side loads for itself: a choice between addresses would lose track of where the world is stored
inline float32 friction_of(const World &w, const ProxyInfo &p) {
    if (p.mover >= 0) {
        return OWN_LOAD(float32, w.friction[p.mover]);
    }
    return p.friction;
}
inline float32 restitution_of(const World &w, const ProxyInfo &p) {
    if (p.mover >= 0) {
        return OWN_LOAD(float32, w.restitution[p.mover]);
    }
    return p.restitution;
}
inline b2AABB fat_box(const Level &lv, const World &w, int proxy) {
    if (lv.proxy[proxy].mover >= 0) {
        const b2AABB &own = w.fat[lv.proxy[proxy].mover];
        b2AABB box;
        box.lowerBound.Set(OWN_LOAD(float32, own.lowerBound.x), OWN_LOAD(float32, own.lowerBound.y));
        box.upperBound.Set(OWN_LOAD(float32, own.upperBound.x), OWN_LOAD(float32, own.upperBound.y));
        return box;
    }
    return lv.nodes[lv.proxy[proxy].leaf].box;
}

struct NoListener {
    void begin(const World &, int) {}
    void end(const World &, int) {}
    void pre_solve(const World &, int) {}
    void post_solve(const World &, int, const FContact &) {}
};

inline void set_awake(const Level &lv, World &w, int b) {
    if (w.awake >> b & 1 || !(lv.body[b].bits & BODY_NOT_STATIC)) {
        return;
    }
    w.awake |= 1u << b, w.b[b].sleepTime = 0.0f;
}
inline void transform_body(const Level &lv, WBody &b, int k) {
    b.xf = body_transform({b.c, b.a}, lv.body[k].localCenter);
}
inline const b2Shape *shape_of(const Level &lv, int proxy) {
    return reinterpret_cast<const b2Shape *>(lv.shapes + size_t(proxy) * SHAPE_BYTES);
}

inline b2AABB shape_box(const Level &lv, int proxy, const b2Transform &xf) {
    b2Vec2 lower, upper;
    const b2Shape *s = shape_of(lv, proxy);
    if (lv.proxy[proxy].circle) {
        lower = upper = xf.p + b2Mul(xf.q, static_cast<const b2CircleShape *>(s)->m_p);
    } else {
        const b2PolygonShape *p = static_cast<const b2PolygonShape *>(s);
        lower = upper = b2Mul(xf, p->m_vertices[0]);
        for (int k = 1; k < p->m_count; ++k) {
            b2Vec2 v = b2Mul(xf, p->m_vertices[k]);
            lower = b2Min(lower, v), upper = b2Max(upper, v);
        }
    }
    b2Vec2 r(lv.proxy[proxy].radius, lv.proxy[proxy].radius);
    b2AABB box;
    box.lowerBound = lower - r, box.upperBound = upper + r;
    return box;
}

inline void synchronize_fixtures(const Level &lv, World &w, int b, const b2Transform &xf1) {
    const b2Transform xf2 = w.b[b].xf;
    b2Vec2 d = b2_aabbMultiplier * (xf2.p - xf1.p);
    for (uint32 left = lv.body[b].movers; left; left &= left - 1) {
        int k = __builtin_ctz(left);
        b2AABB box = shape_box(lv, lv.mover[k], xf1);
        box.Combine(shape_box(lv, lv.mover[k], xf2));
        if (w.fat[k].Contains(box)) {
            continue;
        }
        b2Vec2 r(b2_aabbExtension, b2_aabbExtension);
        box.lowerBound = box.lowerBound - r, box.upperBound = box.upperBound + r;
        if (d.x < 0.0f) {
            box.lowerBound.x += d.x;
        } else {
            box.upperBound.x += d.x;
        }
        if (d.y < 0.0f) {
            box.lowerBound.y += d.y;
        } else {
            box.upperBound.y += d.y;
        }
        w.fat[k] = box, w.moved |= 1u << k;
    }
}
inline void synchronize_solved(const Level &lv, World &w, int b) {
    synchronize_fixtures(lv, w, b, body_transform({w.b[b].c0, w.b[b].a0}, lv.body[b].localCenter));
}

// whether edge i of p holds every corner of q more than room away, as b2FindMaxSeparation sums; xf takes p to q
inline bool edge_clears(const b2PolygonShape *p, const b2PolygonShape *q, const b2Transform &xf, int i, float32 room) {
    const b2Vec2 n = b2Mul(xf.q, p->m_normals[i]), v = b2Mul(xf, p->m_vertices[i]);
    const int count = q->m_count;
    for (int k = 0; k < count; ++k) {
        if (b2Dot(n, q->m_vertices[k] - v) <= room) {
            return false;
        }
    }
    return true;
}
// one edge clear of the other polygon means b2CollidePolygons finds no points; the last such edge usually still is
inline bool hint_clears(const Level &lv, const World &w, const WContact &c) {
    const b2PolygonShape *p = static_cast<const b2PolygonShape *>(shape_of(lv, c.a)),
                         *q = static_cast<const b2PolygonShape *>(shape_of(lv, c.b));
    int edge = c.flags >> C_EDGE;
    const int count = p->m_count;
    const bool flip = edge >= count;
    if (flip) {
        edge -= count;
    }
    const b2PolygonShape *own = flip ? q : p, *other = flip ? p : q;
    if (edge >= own->m_count) {
        return false;
    }
    const b2Transform xf = b2MulT(w.b[flip ? c.bodyA : c.bodyB].xf, w.b[flip ? c.bodyB : c.bodyA].xf);
    return edge_clears(own, other, xf, edge, lv.proxy[c.a].radius + lv.proxy[c.b].radius);
}
inline bool find_clear_edge(const Level &lv, const World &w, WContact &c) {
    const b2PolygonShape *p = static_cast<const b2PolygonShape *>(shape_of(lv, c.a)),
                         *q = static_cast<const b2PolygonShape *>(shape_of(lv, c.b));
    const b2Transform xfA = w.b[c.bodyA].xf, xfB = w.b[c.bodyB].xf, there = b2MulT(xfB, xfA), back = b2MulT(xfA, xfB);
    const float32 room = lv.proxy[c.a].radius + lv.proxy[c.b].radius;
    const int count = p->m_count, all = count + q->m_count;
    for (int k = 0; k < all; ++k) {
        const bool flip = k >= count;
        if (!edge_clears(flip ? q : p, flip ? p : q, flip ? back : there, flip ? k - count : k, room)) {
            continue;
        }
        c.flags = uint8((c.flags & ((1 << C_EDGE) - 1)) | (k & 7) << C_EDGE);
        return true;
    }
    return false;
}

inline void find_manifold(const Level &lv, const World &w, WContact &c) {
    const b2Shape *sA = shape_of(lv, c.a), *sB = shape_of(lv, c.b);
    const b2Transform xfA = w.b[c.bodyA].xf, xfB = w.b[c.bodyB].xf;
    int count = c.m.pointCount;
    uint32 key[2] = {c.m.points[0].id.key, c.m.points[1].id.key};
    float32 normal[2] = {c.m.points[0].normalImpulse, c.m.points[1].normalImpulse};
    float32 tangent[2] = {c.m.points[0].tangentImpulse, c.m.points[1].tangentImpulse};
    if (!lv.proxy[c.b].circle) {
        b2CollidePolygons(&c.m, static_cast<const b2PolygonShape *>(sA), xfA, static_cast<const b2PolygonShape *>(sB),
                          xfB);
    } else if (!lv.proxy[c.a].circle) {
        b2CollidePolygonAndCircle(&c.m, static_cast<const b2PolygonShape *>(sA), xfA,
                                  static_cast<const b2CircleShape *>(sB), xfB);
    } else {
        b2CollideCircles(&c.m, static_cast<const b2CircleShape *>(sA), xfA, static_cast<const b2CircleShape *>(sB),
                         xfB);
    }
    for (int i = 0; i < c.m.pointCount; ++i) {
        b2ManifoldPoint &p = c.m.points[i];
        p.normalImpulse = p.tangentImpulse = 0.0f;
        for (int k = 0; k < count; ++k) {
            if (key[k] != p.id.key) {
                continue;
            }
            p.normalImpulse = normal[k], p.tangentImpulse = tangent[k];
            break;
        }
    }
}
// known: the contact already holds its new manifold
template <class L> WORLD_INLINE void update_contact(const Level &lv, World &w, int slot, L &l, bool known = false) {
    WContact &c = w.c[slot];
    c.flags |= C_ENABLED;
    bool was = c.flags & C_TOUCHING, touching;
    if (c.flags & C_SENSOR) {
        touching = b2TestOverlap(shape_of(lv, c.a), 0, shape_of(lv, c.b), 0, w.b[c.bodyA].xf, w.b[c.bodyB].xf);
        c.m.pointCount = 0;
    } else {
        if (!known) {
            if (!lv.proxy[c.b].circle && (hint_clears(lv, w, c) || find_clear_edge(lv, w, c))) {
                c.m.pointCount = 0;
            } else {
                find_manifold(lv, w, c);
            }
        }
        touching = c.m.pointCount > 0;
        if (touching != was) {
            set_awake(lv, w, c.bodyA), set_awake(lv, w, c.bodyB);
        }
    }
    c.flags = uint8(touching ? c.flags | C_TOUCHING : c.flags & ~C_TOUCHING);
    if (!was && touching) {
        l.begin(w, slot);
    }
    if (was && !touching) {
        l.end(w, slot);
    }
    if (!(c.flags & C_SENSOR) && touching) {
        l.pre_solve(w, slot);
    }
}

// at counts from the oldest contact
template <class L> inline void destroy_contact(const Level &lv, World &w, int at, L &l) {
    int slot = w.order[at];
    const WContact &c = w.c[slot];
    if (c.flags & C_TOUCHING) {
        l.end(w, slot);
    }
    if (c.m.pointCount > 0 && !(c.flags & C_SENSOR)) {
        set_awake(lv, w, c.bodyA), set_awake(lv, w, c.bodyB);
    }
    for (int k = at + 1; k < w.nc; ++k) {
        w.order[k - 1] = w.order[k];
    }
    w.order[--w.nc] = uint8(slot);
}

inline bool active(const World &w, const WContact &c) {
    return (w.awake >> c.bodyA | w.awake >> c.bodyB) & 1;
}

inline bool boxes_meet(const Level &lv, const World &w, const WContact &c) {
    const b2AABB boxA = fat_box(lv, w, c.a), boxB = fat_box(lv, w, c.b);
    return b2TestOverlap(boxA, boxB);
}
// manifolds need only the transforms, which no callback moves, so they come first, each kind in a loop of its own
template <class L> WORLD_INLINE void collide(const Level &lv, World &w, L &l) {
    uint32 known[WC / 32], meet[WC / 32];
    for (int k = 0; k < WC / 32; ++k) {
        known[k] = meet[k] = 0;
    }
    uint8 left[WC];
    int n = 0, close = 0;
    for (int at = 0; at < w.nc; ++at) {
        const int slot = w.order[at];
        WContact &c = w.c[slot];
        if (!boxes_meet(lv, w, c)) {
            continue;
        }
        meet[slot >> 5] |= 1u << (slot & 31);
        if (!active(w, c) || c.flags & C_SENSOR || lv.proxy[c.b].circle) {
            continue;
        }
        known[slot >> 5] |= 1u << (slot & 31);
        if (hint_clears(lv, w, c)) {
            c.m.pointCount = 0;
        } else {
            left[n++] = uint8(slot);
        }
    }
    for (int k = 0; k < n; ++k) {
        WContact &c = w.c[left[k]];
        if (find_clear_edge(lv, w, c)) {
            c.m.pointCount = 0;
        } else {
            left[close++] = left[k];
        }
    }
    for (int k = 0; k < close; ++k) {
        find_manifold(lv, w, w.c[left[k]]);
    }
    // most pairs stay apart; listing the rest first keeps neighbouring worlds in step
    int busy = 0;
    for (int at = w.nc - 1; at >= 0; --at) {
        const int slot = w.order[at];
        WContact &c = w.c[slot];
        if (known[slot >> 5] >> (slot & 31) & 1 && !c.m.pointCount && !(c.flags & C_TOUCHING)) {
            c.flags |= C_ENABLED;
        } else {
            left[busy++] = uint8(at);
        }
    }
    for (int k = 0;; ++k) {
        while (k < busy && !active(w, w.c[w.order[left[k]]])) {
            ++k;
        }
        if (k >= busy) {
            break;
        }
        const int at = left[k], slot = w.order[at];
        if (meet[slot >> 5] >> (slot & 31) & 1) {
            update_contact(lv, w, slot, l, known[slot >> 5] >> (slot & 31) & 1);
        } else {
            destroy_contact(lv, w, at, l);
        }
    }
}

inline void add_contact(const Level &lv, World &w, int a, int b) {
    if (w.nc == WC) {
        w.overflow |= 1;
        return;
    }
    if (lv.proxy[a].circle && !lv.proxy[b].circle) {
        int t = a;
        a = b, b = t;
    }
    const ProxyInfo &pA = lv.proxy[a], &pB = lv.proxy[b];
    int slot = w.order[w.nc++];
    WContact &c = w.c[slot];
    c.a = uint16(a), c.b = uint16(b), c.bodyA = uint8(pA.body), c.bodyB = uint8(pB.body);
    c.flags = uint8(C_ENABLED | (pA.sensor || pB.sensor ? C_SENSOR : 0)), c.toiCount = 0;
    c.m.pointCount = 0;
    float32 fA = friction_of(w, pA), fB = friction_of(w, pB);
    float32 rA = restitution_of(w, pA), rB = restitution_of(w, pB);
    c.friction = b2MixFriction(fA, fB), c.restitution = b2MixRestitution(rA, rB);
    // game: a sensor wakes the pair only when it is static
    bool staticA = !(lv.body[pA.body].bits & BODY_NOT_STATIC), staticB = !(lv.body[pB.body].bits & BODY_NOT_STATIC);
    if (pA.sensor ? staticA || (pB.sensor && staticB) : !pB.sensor || staticB) {
        set_awake(lv, w, pA.body), set_awake(lv, w, pB.body);
    }
}

inline void find_new_contacts(const Level &lv, World &w) {
    if (!w.moved) {
        return;
    }
    uint32 keys[MAX_PAIRS];
    int n = 0;
    // most boxes found already have a contact, so look each pair up by its id sum; only a crowded place needs a search
    uint8 known[64];
    uint32 crowded[2] = {0, 0};
    for (uint8 &k : known) {
        k = 255;
    }
    for (int q = 0; q < w.nc; ++q) {
        const uint8 slot = w.order[q];
        const uint32 h = (uint32(w.c[slot].a) + w.c[slot].b) & 63;
        if (known[h] == 255) {
            known[h] = slot;
        } else {
            crowded[h >> 5] |= 1u << (h & 31);
        }
    }
    for (uint32 left = w.moved; left; left &= left - 1) {
        int m = __builtin_ctz(left), id = lv.mover[m];
        int hits[MAX_HITS + WP];
        int count = terrain_query(lv.nodes, lv.nodeCount, w.fat[m], hits);
        if (count > MAX_HITS) {
            w.overflow |= 2, count = MAX_HITS;
        }
        for (int o = 0; o < WP; ++o) {
            // two moved boxes meet once, at the lower one
            if (o == m || (o < m && w.moved >> o & 1)) {
                continue;
            }
            if (b2TestOverlap(w.fat[o], w.fat[m])) {
                hits[count++] = lv.mover[o];
            }
        }
        for (int k = 0; k < count; ++k) {
            int other = hits[k];
            if (!(lv.collide[other] >> m & 1)) {
                continue;
            }
            const auto joins = [&](const WContact &c) {
                return (c.a == id && c.b == other) || (c.a == other && c.b == id);
            };
            const uint32 h = uint32(id + other) & 63;
            bool exists = known[h] != 255 && joins(w.c[known[h]]);
            if (crowded[h >> 5] >> (h & 31) & 1) {
                for (int q = 0; q < w.nc && !exists; ++q) {
                    exists = joins(w.c[w.order[q]]);
                }
            }
            if (exists) {
                continue;
            }
            if (n == MAX_PAIRS) {
                w.overflow |= 4;
                break;
            }
            uint32 key = uint32(b2Min(id, other)) << 16 | uint32(b2Max(id, other));
            int at = n++;
            for (; at && keys[at - 1] > key; --at) {
                keys[at] = keys[at - 1];
            }
            keys[at] = key;
        }
    }
    w.moved = 0;
    for (int k = 0; k < n; ++k) {
        add_contact(lv, w, int(keys[k] >> 16), int(keys[k] & 0xffff));
    }
}

// every island of a step, back to back; each static body may stand in several
struct Islands {
    int n;
    uint32 bodies; // mask of moving bodies in any island
    uint8 firstBody[WB + 1], firstContact[WB + 1], firstJoint[WB + 1];
    uint8 body[2 * WB], contact[MAX_SOLID], joint[WJ];
};

inline void build_islands(const Level &lv, World &w, Islands &s) {
    uint8 solid[MAX_SOLID];
    int ns = 0;
    for (int at = w.nc - 1; at >= 0; --at) {
        const WContact &c = w.c[w.order[at]];
        if ((c.flags & (C_ENABLED | C_TOUCHING | C_SENSOR)) != (C_ENABLED | C_TOUCHING)) {
            continue;
        }
        if (ns == MAX_SOLID) {
            w.overflow |= 8;
            break;
        }
        solid[ns++] = w.order[at];
    }
    uint32 seen = 0, usedJoints = 0;
    uint64_t usedContacts = 0;
    int nb = 0, nc = 0, nj = 0;
    s.n = 0;
    for (int seed = 0; seed < WB; ++seed) {
        if (seen >> seed & 1 || !(w.awake >> seed & 1)) {
            continue;
        }
        s.firstBody[s.n] = uint8(nb), s.firstContact[s.n] = uint8(nc), s.firstJoint[s.n] = uint8(nj);
        uint8 stack[WB];
        int depth = 1;
        stack[0] = uint8(seed);
        seen |= 1u << seed;
        uint32 statics = 0;
        while (depth) {
            int b = stack[--depth];
            if (nb == 2 * WB) {
                w.overflow |= 16;
                break;
            }
            s.body[nb++] = uint8(b);
            set_awake(lv, w, b);
            if (!(lv.body[b].bits & BODY_NOT_STATIC)) {
                statics |= 1u << b;
                continue;
            }
            auto reach = [&](int other) {
                if (!(seen >> other & 1)) {
                    seen |= 1u << other, stack[depth++] = uint8(other);
                }
            };
            for (int k = 0; k < ns; ++k) {
                const WContact &c = w.c[solid[k]];
                if (usedContacts >> k & 1 || (c.bodyA != b && c.bodyB != b)) {
                    continue;
                }
                usedContacts |= uint64_t(1) << k, s.contact[nc++] = solid[k];
                reach(c.bodyA == b ? c.bodyB : c.bodyA);
            }
            for (int k = 0; k < WJ; ++k) {
                uint32 bits = w.j[w.jorder[k]].bits;
                int jA = int(bits >> 8 & 255), jB = int(bits >> 16 & 255);
                if (usedJoints >> k & 1 || (jA != b && jB != b)) {
                    continue;
                }
                usedJoints |= 1u << k, s.joint[nj++] = w.jorder[k];
                reach(jA == b ? jB : jA);
            }
        }
        seen &= ~statics; // a static body may join the next island too
        ++s.n;
    }
    s.firstBody[s.n] = uint8(nb), s.firstContact[s.n] = uint8(nc), s.firstJoint[s.n] = uint8(nj);
    s.bodies = seen;
}

inline void pack_body(const Level &lv, const World &w, int b, FBody &f) {
    const WBody &x = w.b[b];
    const LevelBody &l = lv.body[b];
    f.c = x.c, f.a = x.a, f.v = x.v, f.w = x.w, f.force = x.force, f.torque = x.torque, f.sleepTime = x.sleepTime,
    f.xf = x.xf;
    f.localCenter = l.localCenter, f.gravityScale = l.gravityScale, f.linearDamping = l.linearDamping,
    f.angularDamping = l.angularDamping, f.m = l.m, f.i = l.i;
    f.bits = (l.bits & ~uint32(BODY_BULLET)) | (w.awake >> b & 1 ? BODY_AWAKE : 0);
}
inline void unpack_body(World &w, int b, const FBody &f) {
    WBody &x = w.b[b];
    x.c = f.c, x.a = f.a, x.v = f.v, x.w = f.w, x.force = f.force, x.torque = f.torque, x.sleepTime = f.sleepTime,
    x.xf = f.xf;
    if (!(f.bits & BODY_AWAKE)) {
        w.awake &= ~(1u << b);
    }
}
inline void pack_contact(const Level &lv, const WContact &c, uint32 indexA, uint32 indexB, FContact &f) {
    f.bits = indexA | indexB << 8 | uint32(c.m.pointCount) << 16 | uint32(c.m.type) << 20;
    f.localNormal = c.m.localNormal, f.localPoint = c.m.localPoint, f.friction = c.friction,
    f.restitution = c.restitution, f.tangentSpeed = 0.0f;
    f.radiusA = lv.proxy[c.a].radius, f.radiusB = lv.proxy[c.b].radius;
    for (int p = 0; p < 2; ++p) {
        f.p[p] = p < c.m.pointCount
                     ? FPoint{c.m.points[p].localPoint, c.m.points[p].normalImpulse, c.m.points[p].tangentImpulse}
                     : FPoint{b2Vec2(0.0f, 0.0f), 0.0f, 0.0f};
    }
}

inline FJoint pack_joint(const World &w, int k, const uint8 *index) {
    FJoint j = w.j[k];
    j.bits = (j.bits & 0xff0000ff) | uint32(index[j.bits >> 8 & 255]) << 8 | uint32(index[j.bits >> 16 & 255]) << 16;
    return j;
}
inline FHeader pack_header(const Level &lv, const World &w, const Islands &s, int k, const b2TimeStep &step) {
    FHeader h;
    h.nb = s.firstBody[k + 1] - s.firstBody[k], h.nc = s.firstContact[k + 1] - s.firstContact[k],
    h.nj = s.firstJoint[k + 1] - s.firstJoint[k];
    h.velocityIterations = step.velocityIterations, h.positionIterations = step.positionIterations, h.allowSleep = 1;
    h.h = step.dt, h.dtRatio = step.dtRatio, h.gravity = gravity_of(lv, w), h.solved = h.positionSteps = 0;
    return h;
}
template <class W>
inline void pack_island(const Level &lv, const World &w, const Islands &s, int k, const b2TimeStep &step, W &f) {
    f.h = pack_header(lv, w, s, k, step);
    uint8 index[WB];
    for (int q = 0; q < f.h.nb; ++q) {
        int b = s.body[s.firstBody[k] + q];
        index[b] = uint8(q), pack_body(lv, w, b, f.b[q]);
    }
    for (int q = 0; q < f.h.nc; ++q) {
        const WContact &c = w.c[s.contact[s.firstContact[k] + q]];
        pack_contact(lv, c, index[c.bodyA], index[c.bodyB], f.c[q]);
    }
    for (int q = 0; q < f.h.nj; ++q) {
        f.j[q] = pack_joint(w, s.joint[s.firstJoint[k] + q], index);
    }
}
inline void unpack_joint(World &w, int k, const FJoint &f) {
    FJoint &j = w.j[k];
    j.bits = (j.bits & ~LIMIT_STATE) | (f.bits & LIMIT_STATE), j.impulse = f.impulse, j.motorImpulse = f.motorImpulse;
}
template <class L> inline void unpack_contact(World &w, int slot, const FContact &f, L &l) {
    for (uint32 p = 0; p < f.bits >> 24; ++p) {
        w.c[slot].m.points[p].normalImpulse = f.p[p].normalImpulse,
        w.c[slot].m.points[p].tangentImpulse = f.p[p].tangentImpulse;
    }
    l.post_solve(w, slot, f);
}
template <class W, class L> inline void unpack_island(World &w, const Islands &s, int k, const W &f, L &l) {
    for (int q = 0; q < f.h.nb; ++q) {
        unpack_body(w, s.body[s.firstBody[k] + q], f.b[q]);
    }
    for (int q = 0; q < f.h.nj; ++q) {
        unpack_joint(w, s.joint[s.firstJoint[k] + q], f.j[q]);
    }
    for (int q = 0; q < f.h.nc; ++q) {
        unpack_contact(w, s.contact[s.firstContact[k] + q], f.c[q], l);
    }
}

// which solver an island takes; FAST off sends every island down the run-time path
enum Solver { SOLVE_FREE, SOLVE_ARM, SOLVE_CHAIN, SOLVE_ANY, SOLVE_LEAN, SOLVE_PAIR };
inline Solver solver_of(const Islands &s, int k, FullWorld &f) {
    int nb = s.firstBody[k + 1] - s.firstBody[k], nc = s.firstContact[k + 1] - s.firstContact[k],
        nj = s.firstJoint[k + 1] - s.firstJoint[k];
    if (nb > FB || nc > FC || nj > FJ) {
        return SOLVE_ANY;
    }
    // the constant-index solvers read every body, so the missing static one must be empty
    for (int q = nb; q < FB; ++q) {
        __builtin_memset(static_cast<void *>(f.b + q), 0, sizeof(FBody));
    }
    return nj == 0 ? SOLVE_FREE : nj == Arm3::J ? SOLVE_ARM : SOLVE_CHAIN;
}

template <bool FAST, class L>
inline void solve_island(const Level &lv, World &w, const Islands &s, int k, const b2TimeStep &step, L &l) {
    if (FAST) {
        FullWorld f;
        Solver kind = solver_of(s, k, f);
        if (kind != SOLVE_ANY) {
            pack_island(lv, w, s, k, step, f);
            bool done = true;
            if (kind == SOLVE_FREE && full_fits<Free1>(f)) {
                solve_full_host<Free1>(f);
            } else if (kind == SOLVE_ARM && full_fits<Arm3>(f)) {
                solve_full_host<Arm3>(f);
            } else if (kind == SOLVE_CHAIN && full_fits<Chain5>(f)) {
                solve_full_host<Chain5>(f);
            } else if (kind == SOLVE_CHAIN && full_fits<Lean>(f)) {
                solve_full_host<Lean>(f);
            } else if (kind == SOLVE_FREE && full_fits<Pair>(f)) {
                solve_full_host<Pair>(f);
            } else {
                done = false;
            }
            if (done) {
                return unpack_island(w, s, k, f, l);
            }
        }
    }
    AnyWorld f;
    pack_island(lv, w, s, k, step, f);
    solve_any(f);
    unpack_island(w, s, k, f, l);
}

inline b2Sweep sweep_of(const Level &lv, const World &w, int k) {
    const WBody &b = w.b[k];
    b2Sweep s;
    s.localCenter = lv.body[k].localCenter, s.c0 = b.c0, s.c = b.c, s.a0 = b.a0, s.a = b.a, s.alpha0 = b.alpha0;
    return s;
}
inline void set_sweep(World &w, int k, const b2Sweep &s) {
    WBody &b = w.b[k];
    b.c0 = s.c0, b.c = s.c, b.a0 = s.a0, b.a = s.a, b.alpha0 = s.alpha0;
}
// b2Sweep::Advance, leaving the body where it is
inline void advance_sweep(const Level &lv, World &w, int k, float32 alpha) {
    b2Sweep s = sweep_of(lv, w, k);
    s.Advance(alpha);
    set_sweep(w, k, s);
}
inline void advance_body(const Level &lv, World &w, int k, float32 alpha) {
    advance_sweep(lv, w, k, alpha);
    WBody &b = w.b[k];
    b.c = b.c0, b.a = b.a0;
    transform_body(lv, b, k);
}
inline void restore_sweep(const Level &lv, World &w, int k, const b2Sweep &s) {
    set_sweep(w, k, s);
    transform_body(lv, w.b[k], k);
}

// true only when the pair stays clear for the whole sweep whatever b2TimeOfImpact's route, so its answer is 1
inline bool stays_clear(const Level &lv, const World &w, const WContact &c) {
    const b2Shape *shape[2] = {shape_of(lv, c.a), shape_of(lv, c.b)};
    const int proxy[2] = {c.a, c.b}, body[2] = {c.bodyA, c.bodyB};
    b2AABB box[2];
    b2Transform xf[2][2];
    float32 bend[2];
    bool still[2];
    for (int s = 0; s < 2; ++s) {
        const WBody &b = w.b[body[s]];
        const b2Vec2 centre = lv.body[body[s]].localCenter;
        xf[s][0] = body_transform({b.c0, b.a0}, centre), xf[s][1] = body_transform({b.c, b.a}, centre);
        still[s] = b.c0.x == b.c.x && b.c0.y == b.c.y && b.a0 == b.a;
        const bool circle = lv.proxy[proxy[s]].circle;
        const b2Vec2 *v = circle ? &static_cast<const b2CircleShape *>(shape[s])->m_p
                                 : static_cast<const b2PolygonShape *>(shape[s])->m_vertices;
        const int count = circle ? 1 : static_cast<const b2PolygonShape *>(shape[s])->m_count;
        b2Vec2 lower(b2_maxFloat, b2_maxFloat), upper(-b2_maxFloat, -b2_maxFloat);
        float32 far = 0.0f;
        for (int k = 0; k < count; ++k) {
            far = b2Max(far, b2DistanceSquared(v[k], centre));
            for (int e = 0; e <= int(!still[s]); ++e) {
                const b2Vec2 p = b2Mul(xf[s][e], v[k]);
                lower = b2Min(lower, p), upper = b2Max(upper, p);
            }
        }
        // a turning point leaves the chord between its ends by at most r da^2 / 8
        const float32 turn = b.a - b.a0;
        bend[s] = still[s] ? 0.0f : b2Sqrt(far) * b2Min(0.13f * turn * turn, 2.0f);
        box[s].lowerBound = lower, box[s].upperBound = upper;
    }
    // b2TimeOfImpact may use a face up to 2e-5 rad off, which reads short with length: 0.01 on the 1830 m ground
    const b2Vec2 size = box[0].upperBound - box[0].lowerBound + (box[1].upperBound - box[1].lowerBound);
    const float32 skin = lv.proxy[c.a].radius + lv.proxy[c.b].radius,
                  slack = bend[0] + bend[1] + 1e-4f * (size.x + size.y), room = skin + slack + 0.02f;
    // near a corner it may pick another face and read far less than the gap; beside a face only rounding needs room
    const float32 tight = b2Max(b2_linearSlop, skin - 3.0f * b2_linearSlop) + 0.25f * b2_linearSlop + slack + 0.003f,
                  inside = bend[0] + bend[1] + 0.005f;
    const b2Vec2 d1 = box[1].lowerBound - box[0].upperBound, d2 = box[0].lowerBound - box[1].upperBound;
    if (b2Max(b2Max(d1.x, d1.y), b2Max(d2.x, d2.y)) > room) {
        return true;
    }
    for (int s = 0; s < 2; ++s) {
        if (!still[s] || lv.proxy[proxy[s]].circle) {
            continue;
        }
        // the faces of a polygon that does not move, against the other shape's points at both ends
        const b2PolygonShape &face = *static_cast<const b2PolygonShape *>(shape[s]);
        const int o = 1 - s;
        const bool circle = lv.proxy[proxy[o]].circle;
        const b2Vec2 *v = circle ? &static_cast<const b2CircleShape *>(shape[o])->m_p
                                 : static_cast<const b2PolygonShape *>(shape[o])->m_vertices;
        const int count = circle ? 1 : static_cast<const b2PolygonShape *>(shape[o])->m_count;
        for (int q = 0; q < face.m_count; ++q) {
            const b2Vec2 n = face.m_normals[q], from = face.m_vertices[q],
                         to = face.m_vertices[q + 1 < face.m_count ? q + 1 : 0], along(-n.y, n.x);
            bool clear = true;
            for (int k = 0; k < 2 * count && clear; ++k) {
                const b2Vec2 p = b2MulT(xf[s][0], b2Mul(xf[o][k & 1], v[k >> 1]));
                const float32 gap = b2Dot(n, p - from);
                clear = gap > room || (gap > tight && b2Dot(along, p - from) > inside && b2Dot(along, to - p) > inside);
            }
            if (clear) {
                return true;
            }
        }
    }
    return false;
}

// the time of impact of a contact whose bodies both start at alpha0
inline float32 impact_time(const Level &lv, const World &w, const WContact &c, float32 alpha0) {
    b2TOIInput in;
    in.proxyA.Set(shape_of(lv, c.a), 0), in.proxyB.Set(shape_of(lv, c.b), 0);
    in.sweepA = sweep_of(lv, w, c.bodyA), in.sweepB = sweep_of(lv, w, c.bodyB), in.tMax = 1.0f;
    b2TOIOutput out;
    b2TimeOfImpact(&out, &in);
    return out.state == b2TOIOutput::e_touching ? b2Min(alpha0 + (1.0f - alpha0) * out.t, 1.0f) : 1.0f;
}
inline float32 contact_toi(const Level &lv, World &w, const WContact &c) {
    int bA = c.bodyA, bB = c.bodyB;
    float32 alpha0 = w.b[bA].alpha0;
    if (w.b[bA].alpha0 < w.b[bB].alpha0) {
        alpha0 = w.b[bB].alpha0, advance_sweep(lv, w, bA, alpha0);
    } else if (w.b[bB].alpha0 < w.b[bA].alpha0) {
        advance_sweep(lv, w, bB, alpha0);
    }
    return stays_clear(lv, w, c) ? 1.0f : impact_time(lv, w, c, alpha0);
}

// one event: moves both bodies to alpha, solves what touches there, then finds new contacts
template <class L>
WORLD_INLINE void toi_event(const Level &lv, World &w, int slot, float32 alpha, const b2TimeStep &step, L &l) {
    WContact &first = w.c[slot];
    const int pair[2] = {first.bodyA, first.bodyB};
    b2Sweep backup[2] = {sweep_of(lv, w, pair[0]), sweep_of(lv, w, pair[1])};
    advance_body(lv, w, pair[0], alpha), advance_body(lv, w, pair[1], alpha);
    update_contact(lv, w, slot, l);
    first.flags &= uint8(~C_TOI), ++first.toiCount;
    if (!(first.flags & C_TOUCHING)) {
        first.flags &= uint8(~C_ENABLED);
        restore_sweep(lv, w, pair[0], backup[0]), restore_sweep(lv, w, pair[1], backup[1]);
        return;
    }
    set_awake(lv, w, pair[0]), set_awake(lv, w, pair[1]);
    uint8 body[WB], contact[b2_maxTOIContacts], index[WB];
    int nb = 2, nc = 1;
    body[0] = uint8(pair[0]), body[1] = uint8(pair[1]), contact[0] = uint8(slot);
    index[pair[0]] = 0, index[pair[1]] = 1;
    uint32 inside = 1u << pair[0] | 1u << pair[1];
    first.flags |= C_ISLAND;
    for (int side = 0; side < 2; ++side) {
        int b = pair[side];
        uint32 bits = lv.body[b].bits;
        if (!(bits & BODY_DYNAMIC)) {
            continue;
        }
        for (int at = w.nc - 1; at >= 0 && nc < b2_maxTOIContacts; --at) {
            int other = w.order[at];
            WContact &c = w.c[other];
            if ((c.bodyA != b && c.bodyB != b) || c.flags & (C_ISLAND | C_SENSOR)) {
                continue;
            }
            int o = c.bodyA == b ? c.bodyB : c.bodyA;
            uint32 otherBits = lv.body[o].bits;
            if (otherBits & BODY_DYNAMIC && !((bits | otherBits) & BODY_BULLET)) {
                continue;
            }
            b2Sweep keep = sweep_of(lv, w, o);
            if (!(inside >> o & 1)) {
                advance_body(lv, w, o, alpha);
            }
            update_contact(lv, w, other, l);
            if (!(c.flags & C_TOUCHING)) {
                restore_sweep(lv, w, o, keep);
                continue;
            }
            c.flags |= C_ISLAND, contact[nc++] = uint8(other);
            if (inside >> o & 1) {
                continue;
            }
            inside |= 1u << o, set_awake(lv, w, o);
            index[o] = uint8(nb), body[nb++] = uint8(o);
        }
    }
    AnyWorld f;
    f.h.nb = nb, f.h.nc = nc, f.h.nj = 0, f.h.velocityIterations = step.velocityIterations, f.h.positionIterations = 20;
    f.h.h = (1.0f - alpha) * step.dt, f.h.dtRatio = 1.0f;
    for (int k = 0; k < nb; ++k) {
        pack_body(lv, w, body[k], f.b[k]);
    }
    for (int k = 0; k < nc; ++k) {
        const WContact &c = w.c[contact[k]];
        pack_contact(lv, c, index[c.bodyA], index[c.bodyB], f.c[k]);
        for (FPoint &p : f.c[k].p) {
            p.normalImpulse = p.tangentImpulse = 0.0f;
        }
    }
    b2Position start[2];
    solve_any_toi(f, start);
    for (int k = 0; k < 2; ++k) {
        w.b[pair[k]].c0 = start[k].c, w.b[pair[k]].a0 = start[k].a;
    }
    for (int k = 0; k < nb; ++k) {
        WBody &b = w.b[body[k]];
        b.c = f.b[k].c, b.a = f.b[k].a, b.v = f.b[k].v, b.w = f.b[k].w, b.xf = f.b[k].xf;
    }
    for (int k = 0; k < nc; ++k) {
        l.post_solve(w, contact[k], f.c[k]);
    }
    uint32 dynamic = 0;
    for (int k = 0; k < nb; ++k) {
        if (lv.body[body[k]].bits & BODY_DYNAMIC) {
            dynamic |= 1u << body[k], synchronize_solved(lv, w, body[k]);
        }
    }
    for (int at = 0; at < w.nc; ++at) {
        WContact &c = w.c[w.order[at]];
        if ((dynamic >> c.bodyA | dynamic >> c.bodyB) & 1) {
            c.flags &= uint8(~(C_TOI | C_ISLAND));
        }
    }
    find_new_contacts(lv, w);
}

inline bool may_hit(const Level &lv, const World &w, const WContact &c) {
    return (c.flags & (C_ENABLED | C_SENSOR)) == C_ENABLED && active(w, c) &&
           (lv.body[c.bodyA].bits | lv.body[c.bodyB].bits) & BODY_BULLET;
}
inline void reset_toi(World &w) {
    for (int k = 0; k < WB; ++k) {
        w.b[k].alpha0 = 0.0f;
    }
    for (int at = 0; at < w.nc; ++at) {
        WContact &c = w.c[w.order[at]];
        c.flags &= uint8(~(C_TOI | C_ISLAND)), c.toiCount = 0, c.toi = 1.0f;
    }
}
constexpr float32 TOI_END = 1.0f - 10.0f * b2_epsilon;
// stops after a number of events, false if there may be more; calling it again carries on from there
template <class L>
WORLD_INLINE bool solve_toi(const Level &lv, World &w, const b2TimeStep &step, L &l, int events = 1 << 30) {
    for (;; --events) {
        int best = -1;
        float32 least = 1.0f;
        for (int at = w.nc - 1; at >= 0; --at) {
            int slot = w.order[at];
            WContact &c = w.c[slot];
            if (!(c.flags & C_ENABLED) || c.toiCount > b2_maxSubSteps) {
                continue;
            }
            if (!(c.flags & C_TOI)) {
                if (!may_hit(lv, w, c)) {
                    continue;
                }
                c.toi = contact_toi(lv, w, c), c.flags |= C_TOI;
            }
            if (c.toi < least) {
                best = slot, least = c.toi;
            }
        }
        if (best < 0 || TOI_END < least) {
            return true;
        }
        if (!events) {
            return false;
        }
        toi_event(lv, w, best, least, step, l);
    }
}

template <class L> WORLD_INLINE void step_begin(const Level &lv, World &w, Islands &s, L &l) {
    collide(lv, w, l);
    LAP(3);
    build_islands(lv, w, s);
    LAP(4);
    for (int k = 0; k < s.firstBody[s.n]; ++k) {
        WBody &b = w.b[s.body[k]];
        b.c0 = b.c, b.a0 = b.a;
    }
}
inline void step_sync(const Level &lv, World &w, uint32 bodies) {
    for (int b = 0; b < WB; ++b) {
        if (bodies >> b & 1) {
            synchronize_solved(lv, w, b);
        }
    }
    LAP(9);
    find_new_contacts(lv, w);
    LAP(10);
    reset_toi(w);
}
template <class L> WORLD_INLINE void step_tail(const Level &lv, World &w, const b2TimeStep &step, L &l) {
    w.invDt0 = step.inv_dt;
    for (int k = 0; k < WB; ++k) {
        w.b[k].force.SetZero(), w.b[k].torque = 0.0f;
    }
    // game: sensor contacts are updated again at the solved positions
    for (int at = w.nc - 1; at >= 0; --at) {
        int slot = w.order[at];
        if ((w.c[slot].flags & (C_ENABLED | C_SENSOR)) == (C_ENABLED | C_SENSOR) && active(w, w.c[slot])) {
            update_contact(lv, w, slot, l);
        }
    }
}
template <class L> inline void step_impacts(const Level &lv, World &w, const b2TimeStep &step, L &l) {
    solve_toi(lv, w, step, l);
    step_tail(lv, w, step, l);
}
inline b2TimeStep time_step(const World &w, float32 dt, int velocityIterations, int positionIterations) {
    b2TimeStep s;
    s.dt = dt, s.inv_dt = 1.0f / dt, s.dtRatio = w.invDt0 * dt, s.velocityIterations = velocityIterations,
    s.positionIterations = positionIterations, s.warmStarting = true;
    return s;
}
template <bool FAST, class L>
inline void step_world(const Level &lv, World &w, float32 dt, int velocityIterations, int positionIterations, L &l) {
    b2TimeStep step = time_step(w, dt, velocityIterations, positionIterations);
    Islands s;
    step_begin(lv, w, s, l);
    for (int k = 0; k < s.n; ++k) {
        solve_island<FAST>(lv, w, s, k, step, l);
    }
    step_sync(lv, w, s.bodies);
    step_impacts(lv, w, step, l);
}
