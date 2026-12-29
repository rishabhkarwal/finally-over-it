// the hammer chain's velocity phase for several games at once, one game in each vector lane
// altered from Box2D 2.3.0, copyright (c) 2006-2011 Erin Catto; zlib licence in third_party/box2d/License.txt
#pragma once
#include "frame_world.hpp"

// two vectors at a time keep the core busy while a sum waits for the one before; g++ splits wide vectors badly
// s of physics a round, one vector then two, clang: ARM 4.9 4.5, AVX2 1.7 1.3, SSE2 2.1 2.0, AVX-512 1.2 1.2
#if defined(__clang__)
constexpr int VECTORS_AT_ONCE = 2;
#else
constexpr int VECTORS_AT_ONCE = 1;
#endif
#if defined(__AVX512F__)
constexpr int LANES = 16;
#elif defined(__AVX__)
constexpr int LANES = 8 * VECTORS_AT_ONCE;
#else
constexpr int LANES = 4 * VECTORS_AT_ONCE;
#endif

// every expression keeps the scalar solver's order, and both sides of a branch run with a mask to pick, so bits match
namespace lanes {
using Real [[gnu::vector_size(4 * LANES)]] = float32;
using Mask [[gnu::vector_size(4 * LANES)]] = int32;
struct Vec2 {
    Real x, y;
};
struct Vec3 {
    Real x, y, z;
};
struct Body {
    Real x, y, w;
};
struct Joint {
    Vec2 rA, rB; // axis and perp on the slider
    Real a1, a2, s1, s2;
    Vec3 ex, ey, ez, cross; // cross: ey x ez
    Real det22, det33, motorMass, motorSpeed, most, bias, gamma;
    Real mA, mB, iA, iB;
    Mask motor, limit, lower, upper;
    bool limits; // in any lane
    Vec3 impulse;
    Real motorImpulse;
};
struct Point {
    Vec2 rA, rB;
    Real bias, normalMass, tangentMass, normal, tangent;
};
struct Contact {
    Vec2 n;
    Real friction, speed, k11, k12, k22, det;
    Real mA, iA, mB, iB;
    Mask on, two, swap, end0;
    bool anyOne, anyTwo;
    Point p[2];
};

SOLVE_INLINE Real pick(Mask m, Real a, Real b) {
    return m ? a : b;
}
SOLVE_INLINE Body pick(Mask m, const Body &a, const Body &b) {
    return {pick(m, a.x, b.x), pick(m, a.y, b.y), pick(m, a.w, b.w)};
}
SOLVE_INLINE Real clamp(Real a, Real low, Real high) {
    const Real b = a < high ? a : high;
    return low > b ? low : b;
}
SOLVE_INLINE Real dot(const Vec3 &a, const Vec3 &b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}
SOLVE_INLINE Vec3 cross(const Vec3 &a, const Vec3 &b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
SOLVE_INLINE Real cross(const Vec2 &a, const Vec2 &b) {
    return a.x * b.y - a.y * b.x;
}
SOLVE_INLINE Vec2 solve22(const Joint &j, const Vec2 &b) {
    return {j.det22 * (j.ey.y * b.x - j.ey.x * b.y), j.det22 * (j.ex.x * b.y - j.ex.y * b.x)};
}
SOLVE_INLINE Vec3 solve33(const Joint &j, const Vec3 &b) {
    return {j.det33 * dot(b, j.cross), j.det33 * dot(j.ex, cross(b, j.ez)), j.det33 * dot(j.ex, cross(j.ey, b))};
}
// the speed of B's point against A's
SOLVE_INLINE Vec2 slip(const Body &A, const Body &B, const Vec2 &rA, const Vec2 &rB) {
    return {B.x + -B.w * rB.y - A.x - -A.w * rA.y, B.y + B.w * rB.x - A.y - A.w * rA.x};
}

SOLVE_INLINE void weld(Joint &j, Body &A, Body &B) {
    const Vec2 s = slip(A, B, j.rA, j.rB);
    const Vec3 c = {s.x, s.y, B.w - A.w};
    const Vec3 p = {-(c.x * j.ex.x + c.y * j.ey.x + c.z * j.ez.x), -(c.x * j.ex.y + c.y * j.ey.y + c.z * j.ez.y),
                    -(c.x * j.ex.z + c.y * j.ey.z + c.z * j.ez.z)};
    j.impulse = {j.impulse.x + p.x, j.impulse.y + p.y, j.impulse.z + p.z};
    A = {A.x - j.mA * p.x, A.y - j.mA * p.y, A.w - j.iA * (cross(j.rA, {p.x, p.y}) + p.z)};
    B = {B.x + j.mB * p.x, B.y + j.mB * p.y, B.w + j.iB * (cross(j.rB, {p.x, p.y}) + p.z)};
}
SOLVE_INLINE void soft_weld(Joint &j, Body &A, Body &B) {
    const Real turn = -j.ez.z * (B.w - A.w + j.bias + j.gamma * j.impulse.z);
    j.impulse.z += turn;
    A.w -= j.iA * turn;
    B.w += j.iB * turn;
    const Vec2 s = slip(A, B, j.rA, j.rB);
    const Vec2 p = {-(j.ex.x * s.x + j.ey.x * s.y), -(j.ex.y * s.x + j.ey.y * s.y)};
    j.impulse.x += p.x, j.impulse.y += p.y;
    A = {A.x - j.mA * p.x, A.y - j.mA * p.y, A.w - j.iA * cross(j.rA, p)};
    B = {B.x + j.mB * p.x, B.y + j.mB * p.y, B.w + j.iB * cross(j.rB, p)};
}
SOLVE_INLINE Real motor(Joint &j, Real push) {
    const Real sum = pick(j.motor, clamp(j.motorImpulse + push, -j.most, j.most), j.motorImpulse);
    const Real change = sum - j.motorImpulse;
    j.motorImpulse = sum;
    return change;
}
SOLVE_INLINE void revolute(Joint &j, Body &A, Body &B) {
    const Real turn = motor(j, -j.motorMass * (B.w - A.w - j.motorSpeed));
    A.w = pick(j.motor, A.w - j.iA * turn, A.w), B.w = pick(j.motor, B.w + j.iB * turn, B.w);
    const Vec2 s = slip(A, B, j.rA, j.rB);
    const Vec2 p = solve22(j, {-s.x, -s.y});
    const Body a = {A.x - j.mA * p.x, A.y - j.mA * p.y, A.w - j.iA * cross(j.rA, p)};
    const Body b = {B.x + j.mB * p.x, B.y + j.mB * p.y, B.w + j.iB * cross(j.rB, p)};
    const Vec2 sum = {j.impulse.x + p.x, j.impulse.y + p.y};
    if (!j.limits) {
        A = a, B = b, j.impulse.x = sum.x, j.impulse.y = sum.y;
        return;
    }
    const Vec3 solved = solve33(j, {s.x, s.y, B.w - A.w});
    Vec3 q = {-solved.x, -solved.y, -solved.z};
    const Vec3 old = j.impulse;
    const Real z = old.z + q.z;
    const Mask reduce = (j.lower & (z < 0.0f)) | (j.upper & (z > 0.0f));
    const Vec2 r = solve22(j, {-s.x + old.z * j.ez.x, -s.y + old.z * j.ez.y});
    q = {pick(reduce, r.x, q.x), pick(reduce, r.y, q.y), pick(reduce, -old.z, q.z)};
    j.impulse = {pick(j.limit, old.x + q.x, sum.x), pick(j.limit, old.y + q.y, sum.y),
                 pick(j.limit, pick(reduce, Real{}, z), old.z)};
    A = pick(j.limit, {A.x - j.mA * q.x, A.y - j.mA * q.y, A.w - j.iA * (cross(j.rA, {q.x, q.y}) + q.z)}, a);
    B = pick(j.limit, {B.x + j.mB * q.x, B.y + j.mB * q.y, B.w + j.iB * (cross(j.rB, {q.x, q.y}) + q.z)}, b);
}
SOLVE_INLINE void slider(Joint &j, Body &A, Body &B) {
    const Vec2 axis = j.rA, perp = j.rB;
    const auto along = [&](const Vec2 &d, Real b, Real a) {
        return d.x * (B.x - A.x) + d.y * (B.y - A.y) + b * B.w - a * A.w;
    };
    const Real push = motor(j, j.motorMass * (j.motorSpeed - along(axis, j.a2, j.a1)));
    A = pick(j.motor, {A.x - j.mA * (push * axis.x), A.y - j.mA * (push * axis.y), A.w - j.iA * (push * j.a1)}, A);
    B = pick(j.motor, {B.x + j.mB * (push * axis.x), B.y + j.mB * (push * axis.y), B.w + j.iB * (push * j.a2)}, B);
    const Vec2 c = {along(perp, j.s2, j.s1), B.w - A.w};
    const Vec2 d = solve22(j, {-c.x, -c.y});
    const Vec3 old = j.impulse;
    const Vec2 p = {d.x * perp.x, d.x * perp.y};
    const Body a = {A.x - j.mA * p.x, A.y - j.mA * p.y, A.w - j.iA * (d.x * j.s1 + d.y)};
    const Body b = {B.x + j.mB * p.x, B.y + j.mB * p.y, B.w + j.iB * (d.x * j.s2 + d.y)};
    const Vec2 sum = {old.x + d.x, old.y + d.y};
    if (!j.limits) {
        A = a, B = b, j.impulse.x = sum.x, j.impulse.y = sum.y;
        return;
    }
    const Vec3 f = solve33(j, {-c.x, -c.y, -along(axis, j.a2, j.a1)});
    Real z = old.z + f.z;
    z = pick(j.lower, pick(z > 0.0f, z, Real{}), pick(j.upper, pick(z < 0.0f, z, Real{}), z));
    const Real dz = z - old.z;
    const Vec2 r = solve22(j, {-c.x - dz * j.ez.x, -c.y - dz * j.ez.y});
    const Vec2 to = {r.x + old.x, r.y + old.y};
    const Vec2 e = {to.x - old.x, to.y - old.y};
    const Vec2 q = {e.x * perp.x + dz * axis.x, e.x * perp.y + dz * axis.y};
    j.impulse = {pick(j.limit, to.x, sum.x), pick(j.limit, to.y, sum.y), pick(j.limit, z, old.z)};
    A = pick(j.limit, {A.x - j.mA * q.x, A.y - j.mA * q.y, A.w - j.iA * (e.x * j.s1 + e.y + dz * j.a1)}, a);
    B = pick(j.limit, {B.x + j.mB * q.x, B.y + j.mB * q.y, B.w + j.iB * (e.x * j.s2 + e.y + dz * j.a2)}, b);
}

SOLVE_INLINE void push(const Contact &c, const Point &p, Body &A, Body &B, const Vec2 &by) {
    A = {A.x - c.mA * by.x, A.y - c.mA * by.y, A.w - c.iA * cross(p.rA, by)};
    B = {B.x + c.mB * by.x, B.y + c.mB * by.y, B.w + c.iB * cross(p.rB, by)};
}
SOLVE_INLINE Real tangent(const Contact &c, const Point &p, Body &A, Body &B) {
    const Vec2 t = {c.n.y, -c.n.x}, s = slip(A, B, p.rA, p.rB);
    const Real most = c.friction * p.normal;
    const Real sum = clamp(p.tangent + p.tangentMass * -(s.x * t.x + s.y * t.y - c.speed), -most, most);
    const Real by = sum - p.tangent;
    push(c, p, A, B, {by * t.x, by * t.y});
    return sum;
}
SOLVE_INLINE Real approach(const Contact &c, const Point &p, const Body &A, const Body &B) {
    const Vec2 s = slip(A, B, p.rA, p.rB);
    return s.x * c.n.x + s.y * c.n.y - p.bias;
}
SOLVE_INLINE void contact(Contact &c, Body *body) {
    const Body moving = pick(c.end0, body[0], body[5]);
    const Body A0 = pick(c.swap, body[6], moving), B0 = pick(c.swap, moving, body[6]);
    Point &p = c.p[0], &q = c.p[1];
    Body A = A0, B = B0;
    p.tangent = pick(c.on, tangent(c, p, A, B), p.tangent);
    Body A1 = A, B1 = B;
    Real one = p.normal;
    if (c.anyOne) {
        const Real sum = p.normal + -p.normalMass * approach(c, p, A, B);
        one = pick(sum > 0.0f, sum, Real{});
        const Real by = one - p.normal;
        push(c, p, A1, B1, {by * c.n.x, by * c.n.y});
    }
    if (c.anyTwo) {
        q.tangent = pick(c.two, tangent(c, q, A, B), q.tangent);
        const Real bx = approach(c, p, A, B) - (c.k11 * p.normal + c.k12 * q.normal);
        const Real by = approach(c, q, A, B) - (c.k12 * p.normal + c.k22 * q.normal);
        const Real off = -c.det * c.k12;
        const Real x1 = -(c.det * c.k22 * bx + off * by), y1 = -(off * bx + c.det * c.k11 * by);
        const Real x2 = -p.normalMass * bx, y3 = -q.normalMass * by;
        const Mask both = (x1 >= 0.0f) & (y1 >= 0.0f), first = (x2 >= 0.0f) & (c.k12 * x2 + by >= 0.0f),
                   second = (y3 >= 0.0f) & (c.k12 * y3 + bx >= 0.0f);
        const Mask found = both | first | second | ((bx >= 0.0f) & (by >= 0.0f));
        const Real x = pick(both, x1, pick(first, x2, Real{}));
        const Real y = pick(both, y1, pick(first, Real{}, pick(second, y3, Real{})));
        const Real dx = x - p.normal, dy = y - q.normal;
        const Vec2 P1 = {dx * c.n.x, dx * c.n.y}, P2 = {dy * c.n.x, dy * c.n.y};
        const Vec2 P = {P1.x + P2.x, P1.y + P2.y};
        const Body A2 = {A.x - c.mA * P.x, A.y - c.mA * P.y, A.w - c.iA * (cross(p.rA, P1) + cross(q.rA, P2))};
        const Body B2 = {B.x + c.mB * P.x, B.y + c.mB * P.y, B.w + c.iB * (cross(p.rB, P1) + cross(q.rB, P2))};
        A1 = pick(c.two, pick(found, A2, A), A1), B1 = pick(c.two, pick(found, B2, B), B1);
        one = pick(c.two, pick(found, x, p.normal), one);
        q.normal = pick(c.two & found, y, q.normal);
    }
    p.normal = pick(c.on, one, p.normal);
    const Body mine = pick(c.swap, B1, A1), other = pick(c.swap, A1, B1);
    body[0] = pick(c.on & c.end0, mine, body[0]);
    body[5] = pick(c.on & ~c.end0, mine, body[5]);
    body[6] = pick(c.on, other, body[6]);
}

// one lane's values into the vectors
template <class S, int K> inline void fill_joint(Joint &o, int l, Island<S> &w) {
    FixedJoint j;
    joint_start<S, K>(w, j);
    const auto vec2 = [&](Vec2 &to, const b2Vec2 &v) { to.x[l] = v.x, to.y[l] = v.y; };
    const auto vec3 = [&](Vec3 &to, const b2Vec3 &v) { to.x[l] = v.x, to.y[l] = v.y, to.z[l] = v.z; };
    constexpr b2JointType TYPE = b2JointType(S::BITS[K] & 255);
    const bool sliding = TYPE == e_prismaticJoint;
    vec2(o.rA, sliding ? j.axis : j.rA), vec2(o.rB, sliding ? j.perp : j.rB);
    vec3(o.ex, j.mass.ex), vec3(o.ey, j.mass.ey), vec3(o.ez, j.mass.ez);
    vec3(o.cross, b2Cross(j.mass.ey, j.mass.ez)), vec3(o.impulse, j.impulse);
    o.det22[l] = j.mass.det22, o.det33[l] = j.mass.det33;
    o.mA[l] = j.mA, o.mB[l] = j.mB, o.iA[l] = j.iA, o.iB[l] = j.iB;
    if constexpr (TYPE == e_weldJoint) {
        o.bias[l] = j.bias, o.gamma[l] = j.gamma;
    } else {
        const bool turns = sliding || !j.fixedRotation;
        const bool limit = j.enableLimit && j.limitState != e_inactiveLimit && turns;
        o.motor[l] = -(j.enableMotor && j.limitState != e_equalLimits && turns), o.limit[l] = -limit;
        o.lower[l] = -(j.limitState == e_atLowerLimit), o.upper[l] = -(j.limitState == e_atUpperLimit);
        o.limits |= limit;
        o.motorMass[l] = j.motorMass, o.motorSpeed[l] = j.motorSpeed, o.most[l] = j.maxMotorImpulse,
        o.motorImpulse[l] = j.motorImpulse;
    }
    if constexpr (TYPE == e_prismaticJoint) {
        o.a1[l] = j.a1, o.a2[l] = j.a2, o.s1[l] = j.s1, o.s2[l] = j.s2;
    }
}
template <class S> inline void fill_contact(Contact &o, int l, const S &w, const CContact &c) {
    CKept kept;
    keep_contact(w, c, kept);
    const bool swap = (c.bits & 255) == 6, end0 = (c.bits & 255) == 0 || (c.bits >> 8 & 255) == 0;
    const int a = int(c.bits & 255), b = int(c.bits >> 8 & 255), points = int(c.bits >> 16);
    o.on[l] = -1, o.two[l] = -(points == 2), o.swap[l] = -swap, o.end0[l] = -end0;
    (points == 2 ? o.anyTwo : o.anyOne) = true;
    o.n.x[l] = c.normal.x, o.n.y[l] = c.normal.y, o.friction[l] = c.friction, o.speed[l] = c.tangentSpeed;
    o.mA[l] = w.m[a], o.iA[l] = w.i[a], o.mB[l] = w.m[b], o.iB[l] = w.i[b];
    if (points == 2) {
        o.k11[l] = kept.k11, o.k12[l] = kept.k12, o.k22[l] = kept.k22, o.det[l] = kept.det;
    }
    for (int k = 0; k < points; ++k) {
        const CPoint &from = c.p[k];
        Point &p = o.p[k];
        p.rA.x[l] = from.rA.x, p.rA.y[l] = from.rA.y, p.rB.x[l] = from.rB.x, p.rB.y[l] = from.rB.y;
        p.bias[l] = from.velocityBias, p.normalMass[l] = kept.normal[k], p.tangentMass[l] = kept.tangent[k];
        p.normal[l] = from.normalImpulse, p.tangent[l] = from.tangentImpulse;
    }
}

inline void iterate(const Chain5 &, Joint *j, Body *b, Contact *c, int contacts, int iterations) {
    for (int it = 0; it < iterations; ++it) {
        weld(j[0], b[1], b[0]);
        soft_weld(j[1], b[2], b[1]);
        slider(j[2], b[3], b[2]);
        revolute(j[3], b[4], b[3]);
        revolute(j[4], b[5], b[4]);
        for (int k = 0; k < contacts; ++k) {
            contact(c[k], b);
        }
    }
}
inline void iterate(const Arm3 &, Joint *j, Body *b, Contact *, int, int iterations) {
    for (int it = 0; it < iterations; ++it) {
        revolute(j[0], b[0], b[2]);
        revolute(j[1], b[1], b[0]);
        revolute(j[2], b[2], b[3]);
    }
}

// phase_velocity<S> for up to LANES games
template <class S> inline void velocity(Middle *const *games, const int *contacts, int count, int iterations) {
    Joint j[S::J] = {};
    Contact c[FC] = {};
    Body b[S::B] = {};
    int most = 0;
    for (int l = 0; l < count; ++l) {
        const Middle &g = *games[l];
        Island<S> w;
        std::copy_n(g.j, S::J, w.j), std::copy_n(g.m, S::B, w.m), std::copy_n(g.i, S::B, w.i);
        for (int k = 0; k < S::B; ++k) {
            b[k].x[l] = g.v[k].v.x, b[k].y[l] = g.v[k].v.y, b[k].w[l] = g.v[k].w;
        }
        [&]<int... K>(std::integer_sequence<int, K...>) {
            (fill_joint<S, K>(j[K], l, w), ...);
        }(std::make_integer_sequence<int, S::J>());
        for (int k = 0; k < contacts[l]; ++k) {
            fill_contact(c[k], l, w, g.c[k]);
        }
        most = std::max(most, contacts[l]);
    }
    iterate(S(), j, b, c, most, iterations);
    for (int l = 0; l < count; ++l) {
        Middle &g = *games[l];
        for (int k = 0; k < S::B; ++k) {
            g.v[k].v.Set(b[k].x[l], b[k].y[l]), g.v[k].w = b[k].w[l];
        }
        for (int k = 0; k < S::J; ++k) {
            g.j[k].impulse.Set(j[k].impulse.x[l], j[k].impulse.y[l], j[k].impulse.z[l]);
            if ((S::BITS[k] & 255) != e_weldJoint) {
                g.j[k].p3 = j[k].motorImpulse[l];
            }
        }
        for (int k = 0; k < contacts[l]; ++k) {
            for (uint32 p = 0; p < g.c[k].bits >> 16; ++p) {
                g.c[k].p[p].normalImpulse = c[k].p[p].normal[l], g.c[k].p[p].tangentImpulse = c[k].p[p].tangent[l];
            }
        }
    }
}
} // namespace lanes

// step_frame<true> for up to GROUP games together, so their hammer chains and arms share vector lanes
constexpr int GROUP = 4 * LANES;
class FrameGroup {
  public:
    void step(const Level &lv, const FrameLevel &fl, World *w, Frame *f, const b2Vec2 *mouse, int count) {
        for (int t = 0; t < count; ++t) {
            Game &g = game_[t];
            g.cursor = frame_begin(lv, fl, w[t], f[t], mouse[t].x, mouse[t].y);
            g.step = time_step(w[t], fl.dt, 300, 30);
            FrameListener l{lv, fl, f[t]};
            step_begin(lv, w[t], g.islands, l);
            g.at = 0;
            solve_scalar(lv, w[t], g, l);
        }
        // arms first, so that every chain is ready at the same time
        for (bool more = true; more;) {
            const bool arms = solve_waiting<Arm3>(lv, fl, w, f, count, SOLVE_ARM);
            more = arms || solve_waiting<Chain5>(lv, fl, w, f, count, SOLVE_CHAIN);
        }
        for (int t = 0; t < count; ++t) {
            Game &g = game_[t];
            FrameListener l{lv, fl, f[t]};
            step_sync(lv, w[t], g.islands.bodies);
            step_impacts(lv, w[t], g.step, l);
            frame_end(lv, fl, w[t], f[t], g.cursor);
        }
    }

  private:
    struct Game {
        Islands islands;
        b2TimeStep step;
        b2Vec2 cursor;
        int at;       // the island being solved
        Solver needs; // the lanes it waits for, or SOLVE_ANY when every island is done
        FullWorld full;
        Middle middle;
        HostWorld g() { return {reinterpret_cast<uint32 *>(&full)}; }
        HostWorld t() { return {reinterpret_cast<uint32 *>(&middle)}; }
    };
    // solves islands up to the next one that lanes can take, and leaves that one ready for its velocity phase
    static void solve_scalar(const Level &lv, World &w, Game &g, FrameListener &l) {
        for (; g.at < g.islands.n; ++g.at) {
            g.needs = solver_of(g.islands, g.at, g.full);
            if (g.needs == SOLVE_ARM || g.needs == SOLVE_CHAIN) {
                pack_island(lv, w, g.islands, g.at, g.step, g.full);
                if (g.needs == SOLVE_ARM && full_fits<Arm3>(g.full)) {
                    return phase_init<Arm3>(g.g(), g.t());
                }
                if (g.needs == SOLVE_CHAIN && full_fits<Chain5>(g.full)) {
                    return phase_init<Chain5>(g.g(), g.t());
                }
            }
            solve_island<true>(lv, w, g.islands, g.at, g.step, l);
        }
        g.needs = SOLVE_ANY;
    }
    // games with as many contacts share lanes, since the lanes run the most contacts of any of them
    template <class S>
    bool solve_waiting(const Level &lv, const FrameLevel &fl, World *w, Frame *f, int count, Solver kind) {
        int order[GROUP], waiting = 0;
        for (int nc = 0; nc <= FC; ++nc) {
            for (int t = 0; t < count; ++t) {
                if (game_[t].needs == kind && game_[t].full.h.nc == nc) {
                    order[waiting++] = t;
                }
            }
        }
        for (int from = 0; from < waiting; from += LANES) {
            Middle *middle[LANES];
            int contacts[LANES];
            const int filled = std::min(LANES, waiting - from);
            for (int l = 0; l < filled; ++l) {
                Game &g = game_[order[from + l]];
                middle[l] = &g.middle, contacts[l] = g.full.h.nc;
            }
            lanes::velocity<S>(middle, contacts, filled, 300);
        }
        for (int k = 0; k < waiting; ++k) {
            const int t = order[k];
            Game &g = game_[t];
            FrameListener l{lv, fl, f[t]};
            finish_velocity<S>(g.g(), g.t());
            unpack_island(w[t], g.islands, g.at++, g.full, l);
            solve_scalar(lv, w[t], g, l);
        }
        return waiting > 0;
    }

    Game game_[GROUP];
};
