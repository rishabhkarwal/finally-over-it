// all of b2Island::Solve for the game's island shapes, over plain words so one source serves the CPU and the GPU
// every expression keeps the stock order, which keeps results bit for bit; warm starting is assumed on
// altered from Box2D 2.3.0, copyright (c) 2006-2011 Erin Catto; zlib licence in third_party/box2d/License.txt
#pragma once
#include "fixed.hpp"
#include <Box2D/Collision/b2Collision.h>
#include <cstddef>

// an island with no joints or contacts still integrates its one body
struct Free1 {
    static constexpr int J = 0, B = 1;
    static constexpr bool CONTACTS = false;
};

// two loose bodies, or one on the ground, with contacts only between them
struct Pair {
    static constexpr int J = 0, B = 2;
    static constexpr bool CONTACTS = true;
};

constexpr int FB = 8, FJ = 5, FC = 8;
enum : uint32 { BODY_DYNAMIC = 1, BODY_NOT_STATIC = 2, BODY_AUTO_SLEEP = 4, BODY_AWAKE = 8 };
struct FBody {
    b2Vec2 c;
    float32 a;
    b2Vec2 v;
    float32 w;
    b2Vec2 force;
    float32 torque, sleepTime;
    uint32 bits;
    b2Transform xf;
    b2Vec2 localCenter;
    float32 gravityScale, linearDamping, angularDamping, m, i;
};
// bits as in CJoint; anchors are relative to the body's centre of mass
// p1 p2: motorSpeed and maximum motor torque or force, or a weld's frequencyHz and dampingRatio
struct FJoint {
    uint32 bits;
    b2Vec3 impulse;
    float32 motorImpulse;
    b2Vec2 anchorA, anchorB;
    float32 reference, p1, p2, lower, upper;
    b2Vec2 axis;
};
struct FPoint {
    b2Vec2 local;
    float32 normalImpulse, tangentImpulse;
};
// bits: indexA, indexB << 8, pointCount << 16, manifold type << 20, points the velocity solve used << 24 (output)
struct FContact {
    uint32 bits;
    b2Vec2 localNormal, localPoint;
    float32 friction, restitution, tangentSpeed, radiusA, radiusB;
    FPoint p[2];
};
struct FHeader {
    int nj, nc, nb, velocityIterations, positionIterations, allowSleep;
    float32 h, dtRatio;
    b2Vec2 gravity;
    // outputs
    int solved, positionSteps;
};
template <int NBODY, int NJOINT, int NCONTACT> struct WorldLayout {
    FHeader h;
    FBody b[NBODY];
    FJoint j[NJOINT];
    FContact c[NCONTACT];
};
using FullWorld = WorldLayout<FB, FJ, FC>;

// any island the world can hold, with run-time indices; the fixed shapes above cover nearly all of them
struct Any {
    static constexpr int J = 8, B = 16;
    static constexpr bool CONTACTS = true;
    static constexpr int C = 64;
};
using AnyWorld = WorldLayout<Any::B, Any::J, Any::C>;
template <class S> struct Layout {
    using World = FullWorld;
};
template <> struct Layout<Any> {
    using World = AnyWorld;
};
template <class S> constexpr bool IS_ANY = false;
template <> constexpr bool IS_ANY<Any> = true;

#define AT(type, field) int(offsetof(type, field) / 4)
#define BODY_AT(k, field) (AT(typename Layout<S>::World, b) + (k) * int(sizeof(FBody) / 4) + AT(FBody, field))
#define JOINT_AT(k, field) (AT(typename Layout<S>::World, j) + (k) * int(sizeof(FJoint) / 4) + AT(FJoint, field))
#define CONTACT_AT(k, field) (AT(typename Layout<S>::World, c) + (k) * int(sizeof(FContact) / 4) + AT(FContact, field))
#define SOLVE_INLINE __attribute__((always_inline)) inline

struct HostWorld {
    uint32 *g;
    template <class T> void load(T &x, int word) const { __builtin_memcpy(&x, g + word, sizeof x); }
    template <class T> void store(const T &x, int word) const { __builtin_memcpy(g + word, &x, sizeof x); }
};

template <class S> inline bool joint_fits(int k, const FJoint &j) {
    return (j.bits & ~LIMIT_STATE) == S::BITS[k] && ((j.bits & 255) != e_weldJoint || (j.p1 > 0.0f) == S::SOFT[k]);
}
template <class S> inline bool pair_fits(uint32 pair) {
    return pair == (5 | 6 << 8) || pair == (6 | 5 << 8) || pair == (0 | 6 << 8) || pair == (6 | 0 << 8);
}
template <> inline bool pair_fits<Lean>(uint32 pair) {
    const uint32 a = b2Min(pair & 255, pair >> 8), b = b2Max(pair & 255, pair >> 8);
    return (a == 0 || a == 5) && (b == 6 || b == 7);
}
template <> inline bool pair_fits<Pair>(uint32 pair) {
    return pair == (0 | 1 << 8) || pair == (1 | 0 << 8);
}
template <class S> inline bool full_fits(const FullWorld &w) {
    if (w.h.nj != S::J || w.h.nb > S::B || (w.h.nc > 0 && !S::CONTACTS)) {
        return false;
    }
    if constexpr (S::J > 0) {
        for (int k = 0; k < S::J; ++k) {
            if (!joint_fits<S>(k, w.j[k])) {
                return false;
            }
        }
    }
    for (int k = 0; k < w.h.nc; ++k) {
        if (!pair_fits<S>(w.c[k].bits & 0xffff)) {
            return false;
        }
    }
    return true;
}

SOLVE_INLINE float32 sel(bool c, float32 x, float32 y) {
    return c ? x : y;
}
SOLVE_INLINE b2Vec2 sel(bool c, const b2Vec2 &x, const b2Vec2 &y) {
    return b2Vec2(c ? x.x : y.x, c ? x.y : y.y);
}
SOLVE_INLINE b2Velocity sel(bool c, const b2Velocity &x, const b2Velocity &y) {
    return {sel(c, x.v, y.v), c ? x.w : y.w};
}
SOLVE_INLINE b2Position sel(bool c, const b2Position &x, const b2Position &y) {
    return {sel(c, x.c, y.c), c ? x.a : y.a};
}

// a contact joins body 0 or 5 to body 6, in either order; selects by value keep the bodies in registers
struct Ends {
    bool swap, end0;
    SOLVE_INLINE explicit Ends(uint32 bits)
        : swap((bits & 255) == 6), end0((bits & 255) == 0 || (bits >> 8 & 255) == 0) {}
    template <class T> SOLVE_INLINE void take(const T *s, T &A, T &B) const {
        T x = sel(end0, s[0], s[5]);
        A = sel(swap, s[6], x), B = sel(swap, x, s[6]);
    }
    template <class T> SOLVE_INLINE void give(T *s, const T &A, const T &B) const {
        T x = sel(swap, B, A);
        s[6] = sel(swap, A, B), s[0] = sel(end0, x, s[0]), s[5] = sel(end0, s[5], x);
    }
};

struct LeanEnds {
    bool swap, end0, near;
    SOLVE_INLINE explicit LeanEnds(uint32 bits)
        : swap((bits & 255) > 5), end0((bits & 255) == 0 || (bits >> 8 & 255) == 0),
          near((bits & 255) == 6 || (bits >> 8 & 255) == 6) {}
    template <class T> SOLVE_INLINE void take(const T *s, T &A, T &B) const {
        const T x = sel(end0, s[0], s[5]), y = sel(near, s[6], s[7]);
        A = sel(swap, y, x), B = sel(swap, x, y);
    }
    template <class T> SOLVE_INLINE void give(T *s, const T &A, const T &B) const {
        const T x = sel(swap, B, A), y = sel(swap, A, B);
        s[0] = sel(end0, x, s[0]), s[5] = sel(end0, s[5], x), s[6] = sel(near, y, s[6]), s[7] = sel(near, s[7], y);
    }
};
struct PairEnds {
    bool swap;
    SOLVE_INLINE explicit PairEnds(uint32 bits) : swap(bits & 255) {}
    template <class T> SOLVE_INLINE void take(const T *s, T &A, T &B) const {
        A = sel(swap, s[1], s[0]), B = sel(swap, s[0], s[1]);
    }
    template <class T> SOLVE_INLINE void give(T *s, const T &A, const T &B) const {
        s[0] = sel(swap, B, A), s[1] = sel(swap, A, B);
    }
};

struct AnyEnds {
    uint32 a, b;
    SOLVE_INLINE explicit AnyEnds(uint32 bits) : a(bits & 255), b(bits >> 8 & 255) {}
    template <class T> SOLVE_INLINE void take(const T *s, T &A, T &B) const { A = s[a], B = s[b]; }
    template <class T> SOLVE_INLINE void give(T *s, const T &A, const T &B) const { s[a] = A, s[b] = B; }
};
template <class S> struct EndsOf {
    using type = Ends;
};
template <> struct EndsOf<Lean> {
    using type = LeanEnds;
};
template <> struct EndsOf<Pair> {
    using type = PairEnds;
};
template <> struct EndsOf<Any> {
    using type = AnyEnds;
};

template <class S, class A>
SOLVE_INLINE void integrate_velocities(const A &g, const FHeader &hd, Island<S> &w, b2Position *pos) {
    float32 h = hd.h;
#pragma unroll
    for (int k = 0; k < S::B; ++k) {
        if (IS_ANY<S> && k >= hd.nb) {
            break;
        }
        FBody b;
        g.load(b, BODY_AT(k, c));
        pos[k].c = b.c, pos[k].a = b.a, w.m[k] = b.m, w.i[k] = b.i;
        if (b.bits & BODY_DYNAMIC) {
            b.v += h * (b.gravityScale * hd.gravity + b.m * b.force);
            b.w += h * b.i * b.torque;
            b.v *= 1.0f / (1.0f + h * b.linearDamping);
            b.w *= 1.0f / (1.0f + h * b.angularDamping);
        }
        w.v[k].v = b.v, w.v[k].w = b.w;
    }
}

// b2WorldManifold::Initialize without the separations
SOLVE_INLINE void world_manifold(const FContact &c, const b2Transform &xfA, const b2Transform &xfB, b2Vec2 &normal,
                                 b2Vec2 *points) {
    uint32 type = c.bits >> 20 & 3, count = c.bits >> 16 & 3;
    if (type == b2Manifold::e_circles) {
        normal.Set(1.0f, 0.0f);
        b2Vec2 pointA = b2Mul(xfA, c.localPoint);
        b2Vec2 pointB = b2Mul(xfB, c.p[0].local);
        if (b2DistanceSquared(pointA, pointB) > b2_epsilon * b2_epsilon) {
            normal = pointB - pointA;
            normal.Normalize();
        }
        b2Vec2 cA = pointA + c.radiusA * normal;
        b2Vec2 cB = pointB - c.radiusB * normal;
        points[0] = 0.5f * (cA + cB);
        return;
    }
    bool faceB = type == b2Manifold::e_faceB;
    const b2Transform &xf = faceB ? xfB : xfA, &other = faceB ? xfA : xfB;
    float32 radius = faceB ? c.radiusB : c.radiusA, otherRadius = faceB ? c.radiusA : c.radiusB;
    normal = b2Mul(xf.q, c.localNormal);
    b2Vec2 planePoint = b2Mul(xf, c.localPoint);
#pragma unroll
    for (uint32 k = 0; k < 2; ++k) {
        if (k >= count) {
            break;
        }
        b2Vec2 clipPoint = b2Mul(other, c.p[k].local);
        b2Vec2 on = clipPoint + (radius - b2Dot(clipPoint - planePoint, normal)) * normal;
        b2Vec2 off = clipPoint - otherRadius * normal;
        points[k] = 0.5f * (on + off);
    }
    if (faceB) {
        normal = -normal;
    }
}

SOLVE_INLINE b2Transform body_transform(const b2Position &p, const b2Vec2 &localCenter) {
    b2Transform xf;
    xf.q.Set(p.a);
    xf.p = p.c - b2Mul(xf.q, localCenter);
    return xf;
}

template <class S, class A, class C>
SOLVE_INLINE void init_contact(const A &g, const FHeader &hd, const Island<S> &w, const b2Position *pos,
                               const C &contacts, int k) {
    FContact c;
    g.load(c, CONTACT_AT(k, bits));
    typename EndsOf<S>::type e(c.bits);
    b2Position pA, pB;
    b2Velocity vA, vB;
    float32 mA, mB, iA, iB;
    e.take(pos, pA, pB), e.take(w.v, vA, vB), e.take(w.m, mA, mB), e.take(w.i, iA, iB);
    b2Vec2 lA, lB;
    g.load(lA, BODY_AT(int(c.bits & 255), localCenter)), g.load(lB, BODY_AT(int(c.bits >> 8 & 255), localCenter));
    CContact o;
    b2Vec2 points[2];
    points[1].SetZero();
    world_manifold(c, body_transform(pA, lA), body_transform(pB, lB), o.normal, points);
    o.friction = c.friction, o.tangentSpeed = c.tangentSpeed;
    uint32 count = c.bits >> 16 & 3;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        CPoint &p = o.p[j];
        p.rA = points[j] - pA.c;
        p.rB = points[j] - pB.c;
        p.normalImpulse = hd.dtRatio * c.p[j].normalImpulse;
        p.tangentImpulse = hd.dtRatio * c.p[j].tangentImpulse;
        p.velocityBias = 0.0f;
        float32 vRel = b2Dot(o.normal, vB.v + b2Cross(vB.w, p.rB) - vA.v - b2Cross(vA.w, p.rA));
        if (vRel < -b2_velocityThreshold) {
            p.velocityBias = -c.restitution * vRel;
        }
    }
    if (count == 2) {
        float32 rn1A = b2Cross(o.p[0].rA, o.normal);
        float32 rn1B = b2Cross(o.p[0].rB, o.normal);
        float32 rn2A = b2Cross(o.p[1].rA, o.normal);
        float32 rn2B = b2Cross(o.p[1].rB, o.normal);
        float32 k11 = mA + mB + iA * rn1A * rn1A + iB * rn1B * rn1B;
        float32 k22 = mA + mB + iA * rn2A * rn2A + iB * rn2B * rn2B;
        float32 k12 = mA + mB + iA * rn1A * rn2A + iB * rn1B * rn2B;
        const float32 k_maxConditionNumber = 1000.0f;
        // redundant points: the velocity solve uses one, the position solve both
        if (!(k11 * k11 < k_maxConditionNumber * (k11 * k22 - k12 * k12))) {
            count = 1;
        }
    }
    o.bits = (c.bits & 0xffff) | count << 16;
    contacts.put(k, o);
}

template <class S, class C> SOLVE_INLINE void warm_start_contact(Island<S> &w, const C &contacts, int k) {
    CContact c;
    contacts.load(k, c);
    typename EndsOf<S>::type e(c.bits);
    b2Velocity vA, vB;
    float32 mA, mB, iA, iB;
    e.take(w.v, vA, vB), e.take(w.m, mA, mB), e.take(w.i, iA, iB);
    b2Vec2 tangent = b2Cross(c.normal, 1.0f);
#pragma unroll
    for (uint32 j = 0; j < 2; ++j) {
        if (j >= c.bits >> 16) {
            break;
        }
        b2Vec2 P = c.p[j].normalImpulse * c.normal + c.p[j].tangentImpulse * tangent;
        vA.w -= iA * b2Cross(c.p[j].rA, P);
        vA.v -= mA * P;
        vB.w += iB * b2Cross(c.p[j].rB, P);
        vB.v += mB * P;
    }
    e.give(w.v, vA, vB);
}

// InitVelocityConstraints of joint K, warm start included; the masses are rebuilt in the velocity solve
template <class S, class A>
SOLVE_INLINE void init_joint(const A &g, const FHeader &hd, Island<S> &w, const b2Position *pos, const int K,
                             const uint32 BITS, const bool SOFT) {
    const uint32 TYPE = BITS & 255;
    const int IA = BITS >> 8 & 255, IB = BITS >> 16 & 255;
    const bool MOTOR = BITS >> 24 & 1, LIMIT = BITS >> 25 & 1;
    FJoint f;
    g.load(f, JOINT_AT(K, bits));
    CJoint &c = w.j[K];
    float32 mA = w.m[IA], mB = w.m[IB], iA = w.i[IA], iB = w.i[IB];
    b2Rot qA(pos[IA].a), qB(pos[IB].a);
    b2Vec2 rA = b2Mul(qA, f.anchorA);
    b2Vec2 rB = b2Mul(qB, f.anchorB);
    b2Vec3 impulse = f.impulse;
    float32 motorImpulse = MOTOR ? f.motorImpulse : 0.0f;
    uint32 state = f.bits >> 26 & 3;
    c.a1 = c.a2 = c.s1 = c.s2 = 0.0f;
    b2Vec2 P;
    float32 LA, LB;
    if (TYPE == e_prismaticJoint) {
        b2Vec2 d = (pos[IB].c - pos[IA].c) + rB - rA;
        b2Vec2 axis = b2Mul(qA, f.axis);
        b2Vec2 perp = b2Mul(qA, b2Cross(1.0f, f.axis));
        c.r1 = axis, c.r2 = perp;
        c.a1 = b2Cross(d + rA, axis);
        c.a2 = b2Cross(rB, axis);
        c.s1 = b2Cross(d + rA, perp);
        c.s2 = b2Cross(rB, perp);
        uint32 next = e_inactiveLimit;
        if (LIMIT) {
            float32 translation = b2Dot(axis, d);
            if (b2Abs(f.upper - f.lower) < 2.0f * b2_linearSlop) {
                next = e_equalLimits;
            } else if (translation <= f.lower) {
                next = e_atLowerLimit;
            } else if (translation >= f.upper) {
                next = e_atUpperLimit;
            }
        }
        if (next == e_inactiveLimit || (next != e_equalLimits && next != state)) {
            impulse.z = 0.0f;
        }
        state = next;
        c.p1 = f.p1, c.p2 = hd.h * f.p2;
        impulse *= hd.dtRatio;
        motorImpulse *= hd.dtRatio;
        P = impulse.x * perp + (motorImpulse + impulse.z) * axis;
        LA = impulse.x * c.s1 + impulse.y + (motorImpulse + impulse.z) * c.a1;
        LB = impulse.x * c.s2 + impulse.y + (motorImpulse + impulse.z) * c.a2;
    } else {
        c.r1 = rA, c.r2 = rB;
        if (TYPE == e_revoluteJoint) {
            bool fixedRotation = (iA + iB == 0.0f);
            if (fixedRotation) {
                motorImpulse = 0.0f;
            }
            uint32 next = e_inactiveLimit;
            if (LIMIT && !fixedRotation) {
                float32 angle = pos[IB].a - pos[IA].a - f.reference;
                if (b2Abs(f.upper - f.lower) < 2.0f * b2_angularSlop) {
                    next = e_equalLimits;
                } else if (angle <= f.lower) {
                    next = e_atLowerLimit;
                } else if (angle >= f.upper) {
                    next = e_atUpperLimit;
                }
                if (next == e_inactiveLimit || (next != e_equalLimits && next != state)) {
                    impulse.z = 0.0f;
                }
            }
            state = next;
            c.p1 = f.p1, c.p2 = hd.h * f.p2;
            impulse *= hd.dtRatio;
            motorImpulse *= hd.dtRatio;
            P.Set(impulse.x, impulse.y);
            LA = b2Cross(rA, P) + motorImpulse + impulse.z;
            LB = b2Cross(rB, P) + motorImpulse + impulse.z;
        } else {
            state = 0;
            c.p1 = f.p1, c.p2 = 0.0f;
            float32 gamma = 0.0f;
            if (SOFT) {
                float32 invM = iA + iB;
                float32 m = invM > 0.0f ? 1.0f / invM : 0.0f;
                float32 C = pos[IB].a - pos[IA].a - f.reference;
                float32 omega = 2.0f * b2_pi * f.p1;
                float32 d = 2.0f * m * f.p2 * omega;
                float32 k = m * omega * omega;
                float32 h = hd.h;
                gamma = h * (d + h * k);
                gamma = gamma != 0.0f ? 1.0f / gamma : 0.0f;
                c.p2 = C * h * k * gamma;
            }
            // a weld keeps gamma where the others keep the motor impulse
            motorImpulse = gamma;
            impulse *= hd.dtRatio;
            P.Set(impulse.x, impulse.y);
            LA = b2Cross(rA, P) + impulse.z;
            LB = b2Cross(rB, P) + impulse.z;
        }
    }
    c.bits = BITS | state << 26;
    c.impulse = impulse, c.p3 = motorImpulse;
    w.v[IA].v -= mA * P;
    w.v[IA].w -= iA * LA;
    w.v[IB].v += mB * P;
    w.v[IB].w += iB * LB;
}

template <class S, class A> SOLVE_INLINE void store_joint(const A &g, const Island<S> &w, const int K) {
    g.store(w.j[K].bits, JOINT_AT(K, bits));
    g.store(w.j[K].impulse, JOINT_AT(K, impulse));
    if ((w.j[K].bits & 255) != e_weldJoint) {
        g.store(w.j[K].p3, JOINT_AT(K, motorImpulse));
    }
}

template <class S> SOLVE_INLINE void integrate_positions(const FHeader &hd, Island<S> &w, b2Position *pos) {
    float32 h = hd.h;
#pragma unroll
    for (int k = 0; k < S::B; ++k) {
        if (IS_ANY<S> && k >= hd.nb) {
            break;
        }
        b2Vec2 translation = h * w.v[k].v;
        if (b2Dot(translation, translation) > b2_maxTranslationSquared) {
            w.v[k].v *= b2_maxTranslation / translation.Length();
        }
        float32 rotation = h * w.v[k].w;
        if (rotation * rotation > b2_maxRotationSquared) {
            w.v[k].w *= b2_maxRotation / b2Abs(rotation);
        }
        pos[k].c += h * w.v[k].v;
        pos[k].a += h * w.v[k].w;
    }
}

// one contact of b2ContactSolver::SolvePositionConstraints
template <class S, class A>
SOLVE_INLINE void position_contact(const A &g, const float32 *m, const float32 *i, b2Position *pos, int k,
                                   float32 baumgarte, float32 &minSeparation) {
    FContact c;
    g.load(c, CONTACT_AT(k, bits));
    typename EndsOf<S>::type e(c.bits);
    b2Position pA, pB;
    float32 mA, mB, iA, iB;
    e.take(pos, pA, pB), e.take(m, mA, mB), e.take(i, iA, iB);
    b2Vec2 lA, lB;
    g.load(lA, BODY_AT(int(c.bits & 255), localCenter)), g.load(lB, BODY_AT(int(c.bits >> 8 & 255), localCenter));
    uint32 type = c.bits >> 20 & 3, count = c.bits >> 16 & 3;
#pragma unroll
    for (uint32 j = 0; j < 2; ++j) {
        if (j >= count) {
            break;
        }
        b2Transform xfA = body_transform(pA, lA), xfB = body_transform(pB, lB);
        b2Vec2 normal, point;
        float32 separation;
        if (type == b2Manifold::e_circles) {
            b2Vec2 pointA = b2Mul(xfA, c.localPoint);
            b2Vec2 pointB = b2Mul(xfB, c.p[0].local);
            normal = pointB - pointA;
            normal.Normalize();
            point = 0.5f * (pointA + pointB);
            separation = b2Dot(pointB - pointA, normal) - c.radiusA - c.radiusB;
        } else {
            bool faceB = type == b2Manifold::e_faceB;
            const b2Transform &xf = faceB ? xfB : xfA, &other = faceB ? xfA : xfB;
            normal = b2Mul(xf.q, c.localNormal);
            b2Vec2 planePoint = b2Mul(xf, c.localPoint);
            point = b2Mul(other, c.p[j].local);
            separation = b2Dot(point - planePoint, normal) - c.radiusA - c.radiusB;
            if (faceB) {
                normal = -normal;
            }
        }
        b2Vec2 rA = point - pA.c;
        b2Vec2 rB = point - pB.c;
        minSeparation = b2Min(minSeparation, separation);
        float32 C = b2Clamp(baumgarte * (separation + b2_linearSlop), -b2_maxLinearCorrection, 0.0f);
        float32 rnA = b2Cross(rA, normal);
        float32 rnB = b2Cross(rB, normal);
        float32 K = mA + mB + iA * rnA * rnA + iB * rnB * rnB;
        float32 impulse = K > 0.0f ? -C / K : 0.0f;
        b2Vec2 P = impulse * normal;
        pA.c -= mA * P;
        pA.a -= iA * b2Cross(rA, P);
        pB.c += mB * P;
        pB.a += iB * b2Cross(rB, P);
    }
    e.give(pos, pA, pB);
}

// SolvePositionConstraints of joint K; true when its errors are within the slop
template <class S, class A>
SOLVE_INLINE bool position_joint(const A &g, const Island<S> &w, b2Position *pos, const int K, const uint32 BITS,
                                 const bool SOFT) {
    const uint32 TYPE = BITS & 255;
    const int IA = BITS >> 8 & 255, IB = BITS >> 16 & 255;
    const bool LIMIT = BITS >> 25 & 1;
    FJoint f;
    g.load(f, JOINT_AT(K, bits));
    b2Vec2 cA = pos[IA].c, cB = pos[IB].c;
    float32 aA = pos[IA].a, aB = pos[IB].a;
    float32 mA = w.m[IA], mB = w.m[IB], iA = w.i[IA], iB = w.i[IB];
    float32 positionError, angularError = 0.0f;
    b2Vec2 P;
    float32 LA, LB;
    if (TYPE == e_revoluteJoint) {
        uint32 state = f.bits >> 26 & 3;
        bool fixedRotation = (iA + iB == 0.0f);
        if (LIMIT && state != e_inactiveLimit && !fixedRotation) {
            float32 motorMass = iA + iB;
            if (motorMass > 0.0f) {
                motorMass = 1.0f / motorMass;
            }
            float32 angle = aB - aA - f.reference;
            float32 limitImpulse = 0.0f;
            if (state == e_equalLimits) {
                float32 C = b2Clamp(angle - f.lower, -b2_maxAngularCorrection, b2_maxAngularCorrection);
                limitImpulse = -motorMass * C;
                angularError = b2Abs(C);
            } else if (state == e_atLowerLimit) {
                float32 C = angle - f.lower;
                angularError = -C;
                C = b2Clamp(C + b2_angularSlop, -b2_maxAngularCorrection, 0.0f);
                limitImpulse = -motorMass * C;
            } else {
                float32 C = angle - f.upper;
                angularError = C;
                C = b2Clamp(C - b2_angularSlop, 0.0f, b2_maxAngularCorrection);
                limitImpulse = -motorMass * C;
            }
            aA -= iA * limitImpulse;
            aB += iB * limitImpulse;
        }
        b2Rot qA(aA), qB(aB);
        b2Vec2 rA = b2Mul(qA, f.anchorA);
        b2Vec2 rB = b2Mul(qB, f.anchorB);
        b2Vec2 C = cB + rB - cA - rA;
        positionError = C.Length();
        b2Mat22 M;
        M.ex.x = mA + mB + iA * rA.y * rA.y + iB * rB.y * rB.y;
        M.ex.y = -iA * rA.x * rA.y - iB * rB.x * rB.y;
        M.ey.x = M.ex.y;
        M.ey.y = mA + mB + iA * rA.x * rA.x + iB * rB.x * rB.x;
        P = -M.Solve(C);
        LA = b2Cross(rA, P);
        LB = b2Cross(rB, P);
    } else {
        b2Rot qA(aA), qB(aB);
        b2Vec2 rA = b2Mul(qA, f.anchorA);
        b2Vec2 rB = b2Mul(qB, f.anchorB);
        b2Vec2 d = cB + rB - cA - rA;
        if (TYPE == e_prismaticJoint) {
            b2Vec2 axis = b2Mul(qA, f.axis);
            float32 a1 = b2Cross(d + rA, axis);
            float32 a2 = b2Cross(rB, axis);
            b2Vec2 perp = b2Mul(qA, b2Cross(1.0f, f.axis));
            float32 s1 = b2Cross(d + rA, perp);
            float32 s2 = b2Cross(rB, perp);
            b2Vec3 impulse;
            b2Vec2 C1;
            C1.x = b2Dot(perp, d);
            C1.y = aB - aA - f.reference;
            positionError = b2Abs(C1.x);
            angularError = b2Abs(C1.y);
            bool active = false;
            float32 C2 = 0.0f;
            if (LIMIT) {
                float32 translation = b2Dot(axis, d);
                if (b2Abs(f.upper - f.lower) < 2.0f * b2_linearSlop) {
                    C2 = b2Clamp(translation, -b2_maxLinearCorrection, b2_maxLinearCorrection);
                    positionError = b2Max(positionError, b2Abs(translation));
                    active = true;
                } else if (translation <= f.lower) {
                    C2 = b2Clamp(translation - f.lower + b2_linearSlop, -b2_maxLinearCorrection, 0.0f);
                    positionError = b2Max(positionError, f.lower - translation);
                    active = true;
                } else if (translation >= f.upper) {
                    C2 = b2Clamp(translation - f.upper - b2_linearSlop, 0.0f, b2_maxLinearCorrection);
                    positionError = b2Max(positionError, translation - f.upper);
                    active = true;
                }
            }
            float32 k11 = mA + mB + iA * s1 * s1 + iB * s2 * s2;
            float32 k12 = iA * s1 + iB * s2;
            float32 k22 = iA + iB;
            if (k22 == 0.0f) {
                k22 = 1.0f;
            }
            if (active) {
                float32 k13 = iA * s1 * a1 + iB * s2 * a2;
                float32 k23 = iA * a1 + iB * a2;
                float32 k33 = mA + mB + iA * a1 * a1 + iB * a2 * a2;
                b2Mat33 M;
                M.ex.Set(k11, k12, k13);
                M.ey.Set(k12, k22, k23);
                M.ez.Set(k13, k23, k33);
                impulse = M.Solve33(-b2Vec3(C1.x, C1.y, C2));
            } else {
                b2Mat22 M;
                M.ex.Set(k11, k12);
                M.ey.Set(k12, k22);
                b2Vec2 impulse1 = M.Solve(-C1);
                impulse.Set(impulse1.x, impulse1.y, 0.0f);
            }
            P = impulse.x * perp + impulse.z * axis;
            LA = impulse.x * s1 + impulse.y + impulse.z * a1;
            LB = impulse.x * s2 + impulse.y + impulse.z * a2;
        } else {
            positionError = d.Length();
            b2Mat33 M;
            M.ex.x = mA + mB + rA.y * rA.y * iA + rB.y * rB.y * iB;
            M.ey.x = -rA.y * rA.x * iA - rB.y * rB.x * iB;
            M.ez.x = -rA.y * iA - rB.y * iB;
            M.ex.y = M.ey.x;
            M.ey.y = mA + mB + rA.x * rA.x * iA + rB.x * rB.x * iB;
            M.ez.y = rA.x * iA + rB.x * iB;
            M.ex.z = M.ez.x;
            M.ey.z = M.ez.y;
            M.ez.z = iA + iB;
            if (SOFT) {
                P = -M.Solve22(d);
                LA = b2Cross(rA, P);
                LB = b2Cross(rB, P);
            } else {
                float32 C2 = aB - aA - f.reference;
                angularError = b2Abs(C2);
                b2Vec3 impulse = -M.Solve33(b2Vec3(d.x, d.y, C2));
                P.Set(impulse.x, impulse.y);
                LA = b2Cross(rA, P) + impulse.z;
                LB = b2Cross(rB, P) + impulse.z;
            }
        }
    }
    pos[IA].c = cA - mA * P;
    pos[IA].a = aA - iA * LA;
    pos[IB].c = cB + mB * P;
    pos[IB].a = aB + iB * LB;
    return positionError <= b2_linearSlop && angularError <= b2_angularSlop;
}

template <class S, class A>
SOLVE_INLINE void store_bodies(const A &g, const FHeader &hd, const Island<S> &w, const b2Position *pos, bool solved) {
    float32 minSleepTime = b2_maxFloat;
    float32 sleepTime[S::B];
    uint32 bits[S::B];
#pragma unroll
    for (int k = 0; k < S::B; ++k) {
        if (k >= hd.nb) {
            break;
        }
        b2Vec2 localCenter;
        g.load(localCenter, BODY_AT(k, localCenter)), g.load(sleepTime[k], BODY_AT(k, sleepTime)),
            g.load(bits[k], BODY_AT(k, bits));
        g.store(pos[k], BODY_AT(k, c)), g.store(w.v[k], BODY_AT(k, v));
        g.store(body_transform(pos[k], localCenter), BODY_AT(k, xf));
        if (!hd.allowSleep || !(bits[k] & BODY_NOT_STATIC)) {
            continue;
        }
        if (!(bits[k] & BODY_AUTO_SLEEP) || w.v[k].w * w.v[k].w > b2_angularSleepTolerance * b2_angularSleepTolerance ||
            b2Dot(w.v[k].v, w.v[k].v) > b2_linearSleepTolerance * b2_linearSleepTolerance) {
            sleepTime[k] = 0.0f;
            minSleepTime = 0.0f;
        } else {
            sleepTime[k] += hd.h;
            minSleepTime = b2Min(minSleepTime, sleepTime[k]);
        }
        g.store(sleepTime[k], BODY_AT(k, sleepTime));
    }
    if (!hd.allowSleep || !(minSleepTime >= b2_timeToSleep && solved)) {
        return;
    }
#pragma unroll
    for (int k = 0; k < S::B; ++k) {
        if (k >= hd.nb) {
            break;
        }
        g.store(b2Velocity{b2Vec2(0.0f, 0.0f), 0.0f}, BODY_AT(k, v));
        g.store(b2Vec3(0.0f, 0.0f, 0.0f), BODY_AT(k, force)), g.store(0.0f, BODY_AT(k, sleepTime));
        g.store(bits[k] & ~uint32(BODY_AWAKE), BODY_AT(k, bits));
    }
}

// past 3 steps a chain is nearly always finished or going to use all 30
constexpr int POSITION_CUT = 3;

// what the three phases hand on; separate kernels keep init and position code out of the velocity loop's registers
struct Middle {
    CJoint j[FJ];
    float32 m[FB], i[FB];
    b2Velocity v[FB];
    b2Position p[FB];
    CContact c[FC];
};
#define MID_JOINT_AT(k, field) (AT(Middle, j) + (k) * int(sizeof(CJoint) / 4) + AT(CJoint, field))
#define MID_CONTACT_AT(k, field) (AT(Middle, c) + (k) * int(sizeof(CContact) / 4) + AT(CContact, field))

template <class A> struct MiddleContacts {
    A g;
    SOLVE_INLINE void load(int k, CContact &x) const { g.load(x, MID_CONTACT_AT(k, bits)); }
    SOLVE_INLINE void put(int k, const CContact &x) const { g.store(x, MID_CONTACT_AT(k, bits)); }
};

// g is the world, t its Middle
template <class S, class A> __attribute__((flatten, always_inline)) inline void phase_init(const A &g, const A &t) {
    FHeader hd;
    g.load(hd, 0);
    Island<S> w;
    b2Position pos[S::B];
    integrate_velocities<S>(g, hd, w, pos);
    if constexpr (S::CONTACTS) {
        MiddleContacts<A> contacts{t};
        for (int k = 0; k < hd.nc; ++k) {
            init_contact(g, hd, w, pos, contacts, k);
        }
        for (int k = 0; k < hd.nc; ++k) {
            warm_start_contact(w, contacts, k);
        }
    }
    if constexpr (S::J > 0) {
        init_joint<S>(g, hd, w, pos, 0, S::BITS[0], S::SOFT[0]),
            init_joint<S>(g, hd, w, pos, 1, S::BITS[1], S::SOFT[1]),
            init_joint<S>(g, hd, w, pos, 2, S::BITS[2], S::SOFT[2]);
        if constexpr (S::J == 5) {
            init_joint<S>(g, hd, w, pos, 3, S::BITS[3], S::SOFT[3]),
                init_joint<S>(g, hd, w, pos, 4, S::BITS[4], S::SOFT[4]);
        }
        t.store(w.j, AT(Middle, j));
    }
    t.store(w.m, AT(Middle, m)), t.store(w.i, AT(Middle, i)), t.store(w.v, AT(Middle, v)), t.store(pos, AT(Middle, p));
}

SOLVE_INLINE uint32 differ(float32 x, float32 y) {
    uint32 a, b;
    __builtin_memcpy(&a, &x, 4), __builtin_memcpy(&b, &y, 4);
    return a ^ b;
}
// stops once an iteration changes no impulse, since every later one would repeat it
template <class C> SOLVE_INLINE void solve_pair(Island<Pair> &w, const C &contacts, int nc, int iters) {
    CKept kept[FC];
    for (int k = 0; k < nc; ++k) {
        CContact c;
        contacts.load(k, c);
        keep_contact(w, c, kept[k]);
    }
    End e[2] = {{w.v[0].v, w.v[0].w, w.m[0], w.i[0]}, {w.v[1].v, w.v[1].w, w.m[1], w.i[1]}};
    for (int it = 0; it < iters; ++it) {
        uint32 changed = 0;
        for (int k = 0; k < nc; ++k) {
            CContact c;
            contacts.load(k, c);
            const bool swap = c.bits & 255, two = c.bits >> 16 == 2;
            const CPoint p = c.p[0], q = c.p[1];
            End A = pick(swap, e[1], e[0]), B = pick(swap, e[0], e[1]);
            solve_ends(A, B, c, kept[k]);
            e[0] = pick(swap, B, A), e[1] = pick(swap, A, B);
            contacts.store(k, 0, c.p[0].normalImpulse, c.p[0].tangentImpulse);
            changed |= differ(p.normalImpulse, c.p[0].normalImpulse) | differ(p.tangentImpulse, c.p[0].tangentImpulse);
            if (!two) {
                continue;
            }
            contacts.store(k, 1, c.p[1].normalImpulse, c.p[1].tangentImpulse);
            changed |= differ(q.normalImpulse, c.p[1].normalImpulse) | differ(q.tangentImpulse, c.p[1].tangentImpulse);
        }
        if (!changed) {
            break;
        }
    }
    w.v[0].v = e[0].v, w.v[0].w = e[0].w, w.v[1].v = e[1].v, w.v[1].w = e[1].w;
}
template <class S, int NC = -1, class A, class C>
__attribute__((flatten, always_inline)) inline void phase_velocity(const A &g, const A &t, const C &contacts) {
    int nc, iters;
    g.load(nc, AT(FHeader, nc)), g.load(iters, AT(FHeader, velocityIterations));
    Island<S> w;
    t.load(w.m, AT(Middle, m)), t.load(w.i, AT(Middle, i)), t.load(w.v, AT(Middle, v));
    if constexpr (S::J > 0) {
        t.load(w.j, AT(Middle, j));
        solve_fixed<NC>(w, contacts, nc, iters);
    } else {
        solve_pair(w, contacts, nc, iters);
    }
#pragma unroll
    for (int k = 0; k < S::J; ++k) {
        t.store(w.j[k].impulse, MID_JOINT_AT(k, impulse)), t.store(w.j[k].p3, MID_JOINT_AT(k, p3));
    }
    t.store(w.v, AT(Middle, v));
}

// runs position steps up to limit and returns whether the world is finished; RESUME carries on one that was not
template <class S, bool RESUME, class A>
__attribute__((flatten, always_inline)) inline bool phase_position(const A &g, const A &t, int limit) {
    FHeader hd;
    g.load(hd, 0);
    Island<S> w;
    b2Position pos[S::B];
    t.load(w.m, AT(Middle, m)), t.load(w.i, AT(Middle, i)), t.load(w.v, AT(Middle, v)), t.load(pos, AT(Middle, p));
    if constexpr (S::J > 0 && !RESUME) {
        t.load(w.j, AT(Middle, j));
        store_joint<S>(g, w, 0), store_joint<S>(g, w, 1), store_joint<S>(g, w, 2);
        if constexpr (S::J == 5) {
            store_joint<S>(g, w, 3), store_joint<S>(g, w, 4);
        }
    }
    if constexpr (S::CONTACTS && !RESUME) {
        for (int k = 0; k < hd.nc; ++k) {
            CContact c;
            MiddleContacts<A>{t}.load(k, c);
            uint32 bits, count = c.bits >> 16;
            g.load(bits, CONTACT_AT(k, bits)), g.store(bits | count << 24, CONTACT_AT(k, bits));
            g.store(c.p[0].normalImpulse, CONTACT_AT(k, p[0].normalImpulse)),
                g.store(c.p[0].tangentImpulse, CONTACT_AT(k, p[0].tangentImpulse));
            if (count == 2) {
                g.store(c.p[1].normalImpulse, CONTACT_AT(k, p[1].normalImpulse)),
                    g.store(c.p[1].tangentImpulse, CONTACT_AT(k, p[1].tangentImpulse));
            }
        }
    }
    int steps = 0;
    if constexpr (RESUME) {
        g.load(steps, AT(FHeader, positionSteps));
    } else {
        integrate_positions(hd, w, pos);
    }
    bool solved = false;
    limit = b2Min(limit, hd.positionIterations);
    while (!solved && steps < limit) {
        float32 minSeparation = 0.0f;
        if constexpr (S::CONTACTS) {
            for (int k = 0; k < hd.nc; ++k) {
                position_contact<S>(g, w.m, w.i, pos, k, b2_baumgarte, minSeparation);
            }
        }
        solved = minSeparation >= -3.0f * b2_linearSlop;
        if constexpr (S::J > 0) {
            // every joint must run, so no short circuit
            solved &= position_joint<S>(g, w, pos, 0, S::BITS[0], S::SOFT[0]),
                solved &= position_joint<S>(g, w, pos, 1, S::BITS[1], S::SOFT[1]),
                solved &= position_joint<S>(g, w, pos, 2, S::BITS[2], S::SOFT[2]);
            if constexpr (S::J == 5) {
                solved &= position_joint<S>(g, w, pos, 3, S::BITS[3], S::SOFT[3]),
                    solved &= position_joint<S>(g, w, pos, 4, S::BITS[4], S::SOFT[4]);
            }
        }
        ++steps;
    }
    g.store(steps, AT(FHeader, positionSteps));
    if (!solved && steps < hd.positionIterations) {
        t.store(w.v, AT(Middle, v)), t.store(pos, AT(Middle, p));
        return false;
    }
    store_bodies<S>(g, hd, w, pos, solved);
    g.store(int(solved), AT(FHeader, solved));
    return true;
}

// everything after the velocity phase
template <class S> inline void finish_velocity(const HostWorld &g, const HostWorld &t) {
    if (!phase_position<S, false>(g, t, POSITION_CUT)) {
        phase_position<S, true>(g, t, 1 << 30);
    }
}
template <class S> inline void solve_full_host(FullWorld &w) {
    Middle m;
    HostWorld g{reinterpret_cast<uint32 *>(&w)}, t{reinterpret_cast<uint32 *>(&m)};
    phase_init<S>(g, t);
    if constexpr (S::J > 0 || S::CONTACTS) {
        phase_velocity<S>(g, t, LocalContacts{m.c});
    }
    finish_velocity<S>(g, t);
}

struct AnyContacts {
    CContact *c;
    void load(int k, CContact &x) const { x = c[k]; }
    void put(int k, const CContact &x) const { c[k] = x; }
};

// velocity phase with run-time indices; it stops once an iteration changes nothing, as all later ones would repeat it
inline void any_velocity(Island<Any> &w, CContact *c, int nj, int nc, int nb, int iters) {
    FixedJoint fj[Any::J];
    CKept kept[Any::C];
    for (int k = 0; k < nj; ++k) {
        b2FlatJoint j;
        rebuild_joint(w, w.j[k], j);
        keep_joint(j, fj[k]);
    }
    for (int k = 0; k < nc; ++k) {
        keep_contact(w, c[k], kept[k]);
    }
    for (int it = 0; it < iters; ++it) {
        b2Velocity before[Any::B];
        for (int k = 0; k < nb && nj; ++k) {
            before[k] = w.v[k];
        }
        uint32 changed = 0;
        for (int k = 0; k < nj; ++k) {
            b2Vec3 old = fj[k].impulse;
            float32 motor = fj[k].motorImpulse;
            b2FlatSolveJoint(fj[k], w.v);
            changed |= differ(old.x, fj[k].impulse.x) | differ(old.y, fj[k].impulse.y) | differ(old.z, fj[k].impulse.z);
            if (fj[k].type != e_weldJoint) {
                changed |= differ(motor, fj[k].motorImpulse);
            }
        }
        for (int k = 0; k < nc; ++k) {
            CContact x = c[k];
            const int a = int(x.bits & 255), b = int(x.bits >> 8 & 255);
            const float32 old[4] = {x.p[0].normalImpulse, x.p[0].tangentImpulse, x.p[1].normalImpulse,
                                    x.p[1].tangentImpulse};
            End A = {w.v[a].v, w.v[a].w, w.m[a], w.i[a]}, B = {w.v[b].v, w.v[b].w, w.m[b], w.i[b]};
            solve_ends(A, B, x, kept[k]);
            w.v[a].v = A.v, w.v[a].w = A.w, w.v[b].v = B.v, w.v[b].w = B.w;
            c[k].p[0].normalImpulse = x.p[0].normalImpulse, c[k].p[0].tangentImpulse = x.p[0].tangentImpulse;
            c[k].p[1].normalImpulse = x.p[1].normalImpulse, c[k].p[1].tangentImpulse = x.p[1].tangentImpulse;
            changed |= differ(old[0], x.p[0].normalImpulse) | differ(old[1], x.p[0].tangentImpulse) |
                       differ(old[2], x.p[1].normalImpulse) | differ(old[3], x.p[1].tangentImpulse);
        }
        // a contact moves its bodies only by what its impulses change, so these need checking only beside joints
        for (int k = 0; k < nb && nj; ++k) {
            changed |=
                differ(before[k].v.x, w.v[k].v.x) | differ(before[k].v.y, w.v[k].v.y) | differ(before[k].w, w.v[k].w);
        }
        if (!changed) {
            break;
        }
    }
    for (int k = 0; k < nj; ++k) {
        w.j[k].impulse = fj[k].impulse;
        if (fj[k].type != e_weldJoint) {
            w.j[k].p3 = fj[k].motorImpulse;
        }
    }
}

inline void any_store_contacts(AnyWorld &w, const CContact *c) {
    for (int k = 0; k < w.h.nc; ++k) {
        uint32 count = c[k].bits >> 16;
        w.c[k].bits |= count << 24;
        for (uint32 p = 0; p < count; ++p) {
            w.c[k].p[p].normalImpulse = c[k].p[p].normalImpulse, w.c[k].p[p].tangentImpulse = c[k].p[p].tangentImpulse;
        }
    }
}

inline void solve_any(AnyWorld &w) {
    using S = Any;
    HostWorld g{reinterpret_cast<uint32 *>(&w)};
    FHeader hd = w.h;
    Island<S> s;
    b2Position pos[S::B];
    CContact c[Any::C];
    integrate_velocities<S>(g, hd, s, pos);
    for (int k = 0; k < hd.nc; ++k) {
        init_contact<S>(g, hd, s, pos, AnyContacts{c}, k);
    }
    for (int k = 0; k < hd.nc; ++k) {
        warm_start_contact(s, AnyContacts{c}, k);
    }
    for (int k = 0; k < hd.nj; ++k) {
        init_joint<S>(g, hd, s, pos, k, w.j[k].bits & ~LIMIT_STATE, w.j[k].p1 > 0.0f);
    }
    any_velocity(s, c, hd.nj, hd.nc, hd.nb, hd.velocityIterations);
    for (int k = 0; k < hd.nj; ++k) {
        store_joint<S>(g, s, k);
    }
    any_store_contacts(w, c);
    integrate_positions(hd, s, pos);
    bool solved = false;
    for (int step = 0; step < hd.positionIterations && !solved; ++step) {
        float32 minSeparation = 0.0f;
        for (int k = 0; k < hd.nc; ++k) {
            position_contact<S>(g, s.m, s.i, pos, k, b2_baumgarte, minSeparation);
        }
        solved = minSeparation >= -3.0f * b2_linearSlop;
        for (int k = 0; k < hd.nj; ++k) {
            solved &= position_joint<S>(g, s, pos, k, w.j[k].bits, w.j[k].p1 > 0.0f);
        }
    }
    store_bodies<S>(g, hd, s, pos, solved);
}

// b2Island::SolveTOI: contacts only, no warm start; start0 receives the two bodies' solved positions before they move
inline void solve_any_toi(AnyWorld &w, b2Position start0[2]) {
    using S = Any;
    HostWorld g{reinterpret_cast<uint32 *>(&w)};
    FHeader hd = w.h;
    Island<S> s;
    b2Position pos[S::B];
    CContact c[Any::C];
    float32 m[S::B], i[S::B];
    for (int k = 0; k < hd.nb; ++k) {
        pos[k] = {w.b[k].c, w.b[k].a}, s.v[k] = {w.b[k].v, w.b[k].w}, s.m[k] = w.b[k].m, s.i[k] = w.b[k].i;
        m[k] = k < 2 ? s.m[k] : 0.0f, i[k] = k < 2 ? s.i[k] : 0.0f;
    }
    for (int step = 0; step < hd.positionIterations; ++step) {
        float32 minSeparation = 0.0f;
        for (int k = 0; k < hd.nc; ++k) {
            position_contact<S>(g, m, i, pos, k, b2_toiBaugarte, minSeparation);
        }
        if (minSeparation >= -1.5f * b2_linearSlop) {
            break;
        }
    }
    start0[0] = pos[0], start0[1] = pos[1];
    for (int k = 0; k < hd.nc; ++k) {
        init_contact<S>(g, hd, s, pos, AnyContacts{c}, k);
    }
    any_velocity(s, c, 0, hd.nc, hd.nb, hd.velocityIterations);
    any_store_contacts(w, c);
    integrate_positions(hd, s, pos);
    for (int k = 0; k < hd.nb; ++k) {
        w.b[k].c = pos[k].c, w.b[k].a = pos[k].a, w.b[k].v = s.v[k].v, w.b[k].w = s.v[k].w;
        w.b[k].xf = body_transform(pos[k], w.b[k].localCenter);
    }
}
