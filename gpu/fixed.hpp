// velocity phase for the game's two island shapes: constant indices keep joints, masses and velocities in registers
// altered from Box2D 2.3.0, copyright (c) 2006-2011 Erin Catto; zlib licence in third_party/box2d/License.txt
#pragma once
#include "compact.hpp"

constexpr uint32 joint_bits(b2JointType type, uint32 a, uint32 b, bool motor, bool limit) {
    return uint32(type) | a << 8 | b << 16 | uint32(motor) << 24 | uint32(limit) << 25;
}
constexpr uint32 LIMIT_STATE = 3u << 26;
// soft: a weld with frequencyHz > 0
struct Arm3 {
    static constexpr int J = 3, B = 4;
    static constexpr bool CONTACTS = false;
    static constexpr uint32 BITS[J] = {joint_bits(e_revoluteJoint, 0, 2, false, true),
                                       joint_bits(e_revoluteJoint, 1, 0, false, true),
                                       joint_bits(e_revoluteJoint, 2, 3, false, true)};
    static constexpr bool SOFT[J] = {false, false, false};
};
struct Chain5 {
    static constexpr int J = 5, B = 7;
    static constexpr bool CONTACTS = true;
    static constexpr uint32 BITS[J] = {
        joint_bits(e_weldJoint, 1, 0, false, false), joint_bits(e_weldJoint, 2, 1, false, false),
        joint_bits(e_prismaticJoint, 3, 2, true, true), joint_bits(e_revoluteJoint, 4, 3, true, false),
        joint_bits(e_revoluteJoint, 5, 4, true, true)};
    static constexpr bool SOFT[J] = {false, true, false, false, false};
};

// a chain that also touches something loose: contacts join body 0 or 5 to body 6 or 7
struct Lean {
    static constexpr int J = 5, B = 8;
    static constexpr bool CONTACTS = true;
    static constexpr uint32 BITS[J] = {Chain5::BITS[0], Chain5::BITS[1], Chain5::BITS[2], Chain5::BITS[3],
                                       Chain5::BITS[4]};
    static constexpr bool SOFT[J] = {false, true, false, false, false};
};

// contacts join either end of the chain, body 0 or 5, to the terrain, body 6, in either order
template <class S> inline bool shape_fits(const CompactWorld &w) {
    if (w.nj != S::J || w.nb > S::B || (w.nc > 0 && !S::CONTACTS)) {
        return false;
    }
    for (int k = 0; k < S::J; ++k) {
        if ((w.j[k].bits & ~LIMIT_STATE) != S::BITS[k]) {
            return false;
        }
        if ((w.j[k].bits & 255) == e_weldJoint && (w.j[k].p1 > 0.0f) != S::SOFT[k]) {
            return false;
        }
    }
    for (int k = 0; k < w.nc; ++k) {
        uint32 pair = w.c[k].bits & 0xffff;
        if (pair != (5 | 6 << 8) && pair != (6 | 5 << 8) && pair != (0 | 6 << 8) && pair != (6 | 0 << 8)) {
            return false;
        }
    }
    return true;
}

template <class S> struct Island {
    CJoint j[S::J];
    float32 m[S::B], i[S::B];
    b2Velocity v[S::B];
};

struct LocalContacts {
    CContact *c;
    void load(int k, CContact &x) const {
        x.bits = c[k].bits, x.normal = c[k].normal, x.friction = c[k].friction, x.tangentSpeed = c[k].tangentSpeed;
        x.p[0] = c[k].p[0];
        if (x.bits >> 16 == 2) {
            x.p[1] = c[k].p[1];
        }
    }
    void store(int k, int p, float32 normal, float32 tangent) const {
        c[k].p[p].normalImpulse = normal, c[k].p[p].tangentImpulse = tangent;
    }
};

// b2Mat33 with its determinants kept, so no iteration divides
struct FixedMass {
    b2Vec3 ex, ey, ez;
    float32 det22, det33;
    b2Vec2 Solve22(const b2Vec2 &b) const {
        float32 a11 = ex.x, a12 = ey.x, a21 = ex.y, a22 = ey.y;
        return b2Vec2(det22 * (a22 * b.x - a12 * b.y), det22 * (a11 * b.y - a21 * b.x));
    }
    b2Vec3 Solve33(const b2Vec3 &b) const {
        return b2Vec3(det33 * b2Dot(b, b2Cross(ey, ez)), det33 * b2Dot(ex, b2Cross(b, ez)),
                      det33 * b2Dot(ex, b2Cross(ey, b)));
    }
};
inline b2Vec3 b2Mul(const FixedMass &A, const b2Vec3 &v) {
    return v.x * A.ex + v.y * A.ey + v.z * A.ez;
}
inline b2Vec2 b2Mul22(const FixedMass &A, const b2Vec2 &v) {
    return b2Vec2(A.ex.x * v.x + A.ey.x * v.y, A.ex.y * v.x + A.ey.y * v.y);
}
using FixedJoint = b2FlatJointOf<FixedMass>;

__attribute__((always_inline)) inline void keep_joint(const b2FlatJoint &j, FixedJoint &out) {
    out.type = j.type, out.indexA = j.indexA, out.indexB = j.indexB, out.mA = j.mA, out.mB = j.mB, out.iA = j.iA,
    out.iB = j.iB;
    out.enableMotor = j.enableMotor, out.enableLimit = j.enableLimit, out.fixedRotation = j.fixedRotation,
    out.limitState = j.limitState;
    out.motorSpeed = j.motorSpeed, out.motorMass = j.motorMass, out.maxMotorImpulse = j.maxMotorImpulse,
    out.motorImpulse = j.motorImpulse;
    out.impulse = j.impulse, out.rA = j.rA, out.rB = j.rB, out.axis = j.axis, out.perp = j.perp;
    out.a1 = j.a1, out.a2 = j.a2, out.s1 = j.s1, out.s2 = j.s2, out.frequencyHz = j.frequencyHz, out.bias = j.bias,
    out.gamma = j.gamma;
    const b2Mat33 &m = j.mass;
    out.mass.ex = m.ex, out.mass.ey = m.ey, out.mass.ez = m.ez;
    out.mass.det22 = inverse_or_zero(m.ex.x * m.ey.y - m.ey.x * m.ex.y);
    out.mass.det33 = inverse_or_zero(b2Dot(m.ex, b2Cross(m.ey, m.ez)));
}
template <class S, int K> __attribute__((always_inline)) inline void joint_start(Island<S> &w, FixedJoint &out) {
    CJoint &c = w.j[K];
    // constant bits let the compiler drop every branch but the limit state
    c.bits = S::BITS[K] | (c.bits & LIMIT_STATE);
    // the solve only reads the sign of frequencyHz
    if ((S::BITS[K] & 255) == e_weldJoint) {
        c.p1 = S::SOFT[K] ? 1.0f : 0.0f;
    }
    b2FlatJoint j;
    rebuild_joint(w, c, j);
    keep_joint(j, out);
}
template <class S, int K> __attribute__((always_inline)) inline void joint_end(Island<S> &w, const FixedJoint &j) {
    w.j[K].impulse = j.impulse;
    if ((S::BITS[K] & 255) != e_weldJoint) {
        w.j[K].p3 = j.motorImpulse;
    }
}

// what a contact derives from its inputs, the same in every iteration
struct CKept {
    float32 normal[2], tangent[2], k11, k12, k22, det;
};
template <class W> __attribute__((always_inline)) inline void keep_contact(const W &w, const CContact &c, CKept &kept) {
    b2ContactVelocityConstraint vc;
    rebuild_contact(w, c, vc);
    kept.normal[0] = vc.points[0].normalMass, kept.tangent[0] = vc.points[0].tangentMass;
    if (vc.pointCount != 2) {
        return;
    }
    kept.normal[1] = vc.points[1].normalMass, kept.tangent[1] = vc.points[1].tangentMass;
    kept.k11 = vc.K.ex.x, kept.k12 = vc.K.ex.y, kept.k22 = vc.K.ey.y;
    kept.det = inverse_or_zero(kept.k11 * kept.k22 - kept.k12 * kept.k12);
}
struct End {
    b2Vec2 v;
    float32 w, m, i;
};
__attribute__((always_inline)) inline b2Vec2 point_speed(const End &A, const End &B, const CPoint &p) {
    return B.v + b2Cross(B.w, p.rB) - A.v - b2Cross(A.w, p.rA);
}
__attribute__((always_inline)) inline void push_point(End &A, End &B, const CPoint &p, const b2Vec2 &P) {
    A.v -= A.m * P;
    A.w -= A.i * b2Cross(p.rA, P);
    B.v += B.m * P;
    B.w += B.i * b2Cross(p.rB, P);
}
__attribute__((always_inline)) inline void solve_tangent(End &A, End &B, const CContact &c, CPoint &p, float32 mass) {
    const b2Vec2 tangent = b2Cross(c.normal, 1.0f);
    const float32 vt = b2Dot(point_speed(A, B, p), tangent) - c.tangentSpeed;
    float32 lambda = mass * (-vt);
    const float32 most = c.friction * p.normalImpulse;
    const float32 sum = b2Clamp(p.tangentImpulse + lambda, -most, most);
    lambda = sum - p.tangentImpulse;
    p.tangentImpulse = sum;
    push_point(A, B, p, lambda * tangent);
}
// b2FlatSolveContacts for one contact in registers; the block solver's cases are selects, so a warp stays together
__attribute__((always_inline)) inline void solve_ends(End &A, End &B, CContact &c, const CKept &kept) {
    const b2Vec2 n = c.normal;
    CPoint &p = c.p[0], &q = c.p[1];
    solve_tangent(A, B, c, p, kept.tangent[0]);
    if (c.bits >> 16 != 2) {
        const float32 vn = b2Dot(point_speed(A, B, p), n);
        float32 lambda = -kept.normal[0] * (vn - p.velocityBias);
        const float32 sum = b2Max(p.normalImpulse + lambda, 0.0f);
        lambda = sum - p.normalImpulse;
        p.normalImpulse = sum;
        push_point(A, B, p, lambda * n);
        return;
    }
    solve_tangent(A, B, c, q, kept.tangent[1]);
    const b2Vec2 a(p.normalImpulse, q.normalImpulse);
    b2Vec2 b(b2Dot(point_speed(A, B, p), n) - p.velocityBias, b2Dot(point_speed(A, B, q), n) - q.velocityBias);
    b -= b2Vec2(kept.k11 * a.x + kept.k12 * a.y, kept.k12 * a.x + kept.k22 * a.y);
    const float32 off = -kept.det * kept.k12;
    const float32 x1 = -(kept.det * kept.k22 * b.x + off * b.y), y1 = -(off * b.x + kept.det * kept.k11 * b.y);
    const float32 x2 = -kept.normal[0] * b.x, y3 = -kept.normal[1] * b.y;
    const bool one = x1 >= 0.0f && y1 >= 0.0f;
    const bool two = x2 >= 0.0f && kept.k12 * x2 + b.y >= 0.0f;
    const bool three = y3 >= 0.0f && kept.k12 * y3 + b.x >= 0.0f;
    if (!(one || two || three || (b.x >= 0.0f && b.y >= 0.0f))) {
        return;
    }
    const b2Vec2 x(one ? x1 : two ? x2 : 0.0f, one ? y1 : two ? 0.0f : three ? y3 : 0.0f);
    const b2Vec2 d = x - a, P1 = d.x * n, P2 = d.y * n;
    A.v -= A.m * (P1 + P2);
    A.w -= A.i * (b2Cross(p.rA, P1) + b2Cross(q.rA, P2));
    B.v += B.m * (P1 + P2);
    B.w += B.i * (b2Cross(p.rB, P1) + b2Cross(q.rB, P2));
    p.normalImpulse = x.x, q.normalImpulse = x.y;
}

__attribute__((always_inline)) inline End pick(bool first, const End &a, const End &b) {
    End e;
    e.v.x = first ? a.v.x : b.v.x, e.v.y = first ? a.v.y : b.v.y, e.w = first ? a.w : b.w, e.m = first ? a.m : b.m,
    e.i = first ? a.i : b.i;
    return e;
}
template <class C>
__attribute__((always_inline)) inline void fixed_contact(Island<Chain5> &w, const C &contacts, int k,
                                                         const CKept &kept) {
    CContact c;
    contacts.load(k, c);
    const bool swap = (c.bits & 255) == 6;
    const bool end0 = (c.bits & 255) == 0 || (c.bits >> 8 & 255) == 0;
    const End zero = {w.v[0].v, w.v[0].w, w.m[0], w.i[0]}, five = {w.v[5].v, w.v[5].w, w.m[5], w.i[5]},
              still = {w.v[6].v, w.v[6].w, w.m[6], w.i[6]};
    const End moving = pick(end0, zero, five);
    End A = pick(swap, still, moving), B = pick(swap, moving, still);
    solve_ends(A, B, c, kept);
    contacts.store(k, 0, c.p[0].normalImpulse, c.p[0].tangentImpulse);
    if (c.bits >> 16 == 2) {
        contacts.store(k, 1, c.p[1].normalImpulse, c.p[1].tangentImpulse);
    }
    const End x = pick(swap, B, A), y = pick(swap, A, B), first = pick(end0, x, zero), fifth = pick(end0, five, x);
    w.v[6].v = y.v, w.v[6].w = y.w;
    w.v[0].v = first.v, w.v[0].w = first.w;
    w.v[5].v = fifth.v, w.v[5].w = fifth.w;
}

template <class C>
__attribute__((always_inline)) inline void fixed_contact(Island<Lean> &w, const C &contacts, int k, const CKept &kept) {
    CContact c;
    contacts.load(k, c);
    const uint32 a = c.bits & 255, b = c.bits >> 8 & 255;
    const bool swap = a > 5, end0 = a == 0 || b == 0, near = a == 6 || b == 6;
    const End zero = {w.v[0].v, w.v[0].w, w.m[0], w.i[0]}, five = {w.v[5].v, w.v[5].w, w.m[5], w.i[5]};
    const End six = {w.v[6].v, w.v[6].w, w.m[6], w.i[6]}, seven = {w.v[7].v, w.v[7].w, w.m[7], w.i[7]};
    const End mine = pick(end0, zero, five), other = pick(near, six, seven);
    End A = pick(swap, other, mine), B = pick(swap, mine, other);
    solve_ends(A, B, c, kept);
    contacts.store(k, 0, c.p[0].normalImpulse, c.p[0].tangentImpulse);
    if (c.bits >> 16 == 2) {
        contacts.store(k, 1, c.p[1].normalImpulse, c.p[1].tangentImpulse);
    }
    const End x = pick(swap, B, A), y = pick(swap, A, B);
    const End first = pick(end0, x, zero), fifth = pick(end0, five, x), sixth = pick(near, y, six),
              last = pick(near, seven, y);
    w.v[0].v = first.v, w.v[0].w = first.w, w.v[5].v = fifth.v, w.v[5].w = fifth.w;
    w.v[6].v = sixth.v, w.v[6].w = sixth.w, w.v[7].v = last.v, w.v[7].w = last.w;
}

constexpr int MAX_FIXED_CONTACTS = 8;
// NC: the number of contacts when it is known, which keeps them in registers
template <int NC = -1, class S, class C>
__attribute__((flatten, always_inline)) inline void solve_fixed(Island<S> &w, const C &contacts, int count, int iters) {
    const int nc = NC < 0 ? count : NC;
    FixedJoint j[S::J];
    joint_start<S, 0>(w, j[0]), joint_start<S, 1>(w, j[1]), joint_start<S, 2>(w, j[2]);
    if constexpr (S::J == 5) {
        joint_start<S, 3>(w, j[3]), joint_start<S, 4>(w, j[4]);
    }
    CKept kept[NC > 0 ? NC : MAX_FIXED_CONTACTS];
    if constexpr (S::CONTACTS && NC != 0) {
        for (int k = 0; k < nc; ++k) {
            CContact c;
            contacts.load(k, c);
            keep_contact(w, c, kept[k]);
        }
    }
    for (int it = 0; it < iters; ++it) {
        b2FlatSolveJoint(j[0], w.v), b2FlatSolveJoint(j[1], w.v), b2FlatSolveJoint(j[2], w.v);
        if constexpr (S::J == 5) {
            b2FlatSolveJoint(j[3], w.v), b2FlatSolveJoint(j[4], w.v);
        }
        if constexpr (S::CONTACTS && NC != 0) {
            for (int k = 0; k < nc; ++k) {
                fixed_contact(w, contacts, k, kept[k]);
            }
        }
    }
    joint_end<S, 0>(w, j[0]), joint_end<S, 1>(w, j[1]), joint_end<S, 2>(w, j[2]);
    if constexpr (S::J == 5) {
        joint_end<S, 3>(w, j[3]), joint_end<S, 4>(w, j[4]);
    }
}
