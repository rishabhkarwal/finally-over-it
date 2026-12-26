// narrow phase of one contact or time of impact, on Box2D's own code over a shared table of raw shapes
// altered from Box2D 2.3.0, copyright (c) 2006-2011 Erin Catto; zlib licence in third_party/box2d/License.txt
#pragma once
#include <Box2D/Collision/Shapes/b2ChainShape.h>
#include <Box2D/Collision/Shapes/b2CircleShape.h>
#include <Box2D/Collision/Shapes/b2EdgeShape.h>
#include <Box2D/Collision/Shapes/b2PolygonShape.h>
#include <Box2D/Collision/b2Collision.h>
#include <Box2D/Collision/b2Distance.h>
#include <Box2D/Collision/b2TimeOfImpact.h>

enum NKind { N_POLYGONS, N_POLYGON_CIRCLE, N_CIRCLES, N_SENSOR, N_TOI, N_KINDS };
constexpr int SHAPE_BYTES = sizeof(b2PolygonShape);
static_assert(sizeof(b2CircleShape) <= SHAPE_BYTES && sizeof(b2Sweep) == 36 && sizeof(b2Transform) == 16);
struct NIn {
    int kind, a, b;
    float32 x[19]; // two transforms, or two sweeps and tMax
};
struct NOut {
    int count, type;      // sensor: touching; time of impact: state
    b2Vec2 normal, point; // time of impact: normal.x is t
    struct {
        b2Vec2 point;
        uint32 id;
    } p[2];
};

inline void narrow_manifold(const b2Manifold &m, NOut &o) {
    o.count = m.pointCount;
    if (!m.pointCount) {
        return;
    }
    o.type = m.type, o.point = m.localPoint;
    // circle manifolds leave the normal at zero or unset, and nothing reads it
    if (m.type != b2Manifold::e_circles) {
        o.normal = m.localNormal;
    }
    for (int k = 0; k < m.pointCount; ++k) {
        o.p[k].point = m.points[k].localPoint, o.p[k].id = m.points[k].id.key;
    }
}

template <int KIND> inline void narrow(const char *shapes, const NIn &in, NOut &o) {
    __builtin_memset(static_cast<void *>(&o), 0, sizeof o);
    const b2Shape *a = reinterpret_cast<const b2Shape *>(shapes + size_t(in.a) * SHAPE_BYTES);
    const b2Shape *b = reinterpret_cast<const b2Shape *>(shapes + size_t(in.b) * SHAPE_BYTES);
    if constexpr (KIND == N_TOI) {
        b2TOIInput t;
        t.proxyA.Set(a, 0), t.proxyB.Set(b, 0);
        __builtin_memcpy(static_cast<void *>(&t.sweepA), in.x, 36),
            __builtin_memcpy(static_cast<void *>(&t.sweepB), in.x + 9, 36);
        t.tMax = in.x[18];
        b2TOIOutput r;
        b2TimeOfImpact(&r, &t);
        o.count = r.state, o.normal.x = r.t;
    } else {
        b2Transform xa, xb;
        __builtin_memcpy(static_cast<void *>(&xa), in.x, 16), __builtin_memcpy(static_cast<void *>(&xb), in.x + 4, 16);
        b2Manifold m;
        m.pointCount = 0;
        if constexpr (KIND == N_POLYGONS) {
            b2CollidePolygons(&m, static_cast<const b2PolygonShape *>(a), xa, static_cast<const b2PolygonShape *>(b),
                              xb);
        }
        if constexpr (KIND == N_POLYGON_CIRCLE) {
            b2CollidePolygonAndCircle(&m, static_cast<const b2PolygonShape *>(a), xa,
                                      static_cast<const b2CircleShape *>(b), xb);
        }
        if constexpr (KIND == N_CIRCLES) {
            b2CollideCircles(&m, static_cast<const b2CircleShape *>(a), xa, static_cast<const b2CircleShape *>(b), xb);
        }
        if constexpr (KIND == N_SENSOR) {
            o.count = b2TestOverlap(a, 0, b, 0, xa, xb);
        } else {
            narrow_manifold(m, o);
        }
    }
}
