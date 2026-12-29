#pragma once
#include <cstdio>
#include <cstring>
#include "world.hpp"

// with ZERO_SUBNORMALS a subnormal equals a zero, as on a GPU that flushes; small integers are then compared as loosely
inline bool same_words(const void *p, const void *q, size_t n) {
#ifdef ZERO_SUBNORMALS
    for (size_t k = 0; k < n / 4; ++k) {
        uint32 a, b;
        std::memcpy(&a, static_cast<const char *>(p) + 4 * k, 4),
            std::memcpy(&b, static_cast<const char *>(q) + 4 * k, 4);
        if (a != b && ((a | b) & 0x7f800000)) {
            return false;
        }
    }
    return true;
#else
    return !std::memcmp(p, q, n);
#endif
}

// the names of the parts that differ; contacts are read oldest first and joints newest first, so slots may differ
inline int compare_worlds(const World &x, const World &y, bool report) {
    int bad = 0;
    auto same = [&](const void *p, const void *q, size_t n, const char *what, int k) {
        if (same_words(p, q, n)) {
            return;
        }
        if (report && bad < 12) {
            std::printf("    %s %d\n", what, k);
        }
        for (size_t w = 0; report && bad < 12 && w < n / 4; ++w) {
            const char *a = static_cast<const char *>(p) + 4 * w, *b = static_cast<const char *>(q) + 4 * w;
            float32 u, v;
            std::memcpy(&u, a, 4), std::memcpy(&v, b, 4);
            if (!same_words(a, b, 4)) {
                std::printf("      word %zu: %.9g against %.9g\n", w, u, v);
            }
        }
        ++bad;
    };
    same(&x.awake, &y.awake, 4, "awake", int(x.awake ^ y.awake)),
        same(x.moved & ~y.moved ? "0000" : "1111", "1111", 4, "moved", 0),
        same(x.nc == y.nc ? "1111" : "0000", "1111", 4, "contact count", x.nc - y.nc);
    same(&x.ending, &y.ending, 4, "ending", int(x.ending ^ y.ending)), same(&x.invDt0, &y.invDt0, 4, "invDt0", 0),
        same(x.fat, y.fat, sizeof x.fat, "fat boxes", 0);
    for (int k = 0; k < WB; ++k) {
        same(x.b + k, y.b + k, sizeof(WBody), "body", k);
    }
    for (int k = 0; k < WJ; ++k) {
        same(x.j + x.jorder[k], y.j + y.jorder[k], sizeof(FJoint), "joint", k);
    }
    for (int k = 0; k < x.nc && k < y.nc; ++k) {
        const WContact &c = x.c[x.order[k]], &d = y.c[y.order[k]];
        uint8 ignore = uint8(C_TOI | C_ISLAND | 7 << C_EDGE);
        bool ok = c.a == d.a && c.b == d.b && (c.flags & ~ignore) == (d.flags & ~ignore) && c.toiCount == d.toiCount &&
                  same_words(&c.friction, &d.friction, 8) && c.m.pointCount == d.m.pointCount;
        if (ok && c.m.pointCount) {
            ok = c.m.type == d.m.type && same_words(&c.m.localPoint, &d.m.localPoint, 8) &&
                 same_words(c.m.points, d.m.points, sizeof(b2ManifoldPoint) * size_t(c.m.pointCount));
            if (c.m.type != b2Manifold::e_circles) {
                ok = ok && same_words(&c.m.localNormal, &d.m.localNormal, 8);
            }
        }
        if (!ok && report && bad < 12) {
            std::printf("    %d-%d flags %d %d points %d %d toi count %d %d friction %g %g\n", c.a, c.b, c.flags,
                        d.flags, c.m.pointCount, d.m.pointCount, c.toiCount, d.toiCount, c.friction, d.friction);
        }
        same(ok ? "1111" : "0000", "1111", 4, "contact", k);
    }
    return bad;
}
