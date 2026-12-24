#pragma once

#include <cmath>
#include <cstdint>
#include <vector>

#include "atan2f.hpp"
#include "sincosf.hpp"

namespace goi {

// one SSE register; lane 3 of positions is never read back
struct F4 {
    float x, y, z, w;
};

// TransformHierarchy's 48-byte entry: local position, rotation, scale
struct Local {
    F4 pos, rot, scale;
};

// the functions below take any type with these two members, so a GPU can use fixed arrays
struct Hierarchy {
    std::vector<Local> local;
    std::vector<int32_t> parent; // -1 at a root
};

namespace transform_detail {

// q * v * conj(q) as Unity's SIMD helper writes it: three rows of products by +-2, then two adds
inline F4 rotate(F4 q, F4 v) {
    const float m6x = (q.y * -2.0F) * q.y - (q.z * 2.0F) * q.z;
    const float m6y = (q.y * 2.0F) * q.x - (q.z * -2.0F) * q.w;
    const float m6z = (q.y * -2.0F) * q.w - (q.z * -2.0F) * q.x;
    const float m7x = (q.z * -2.0F) * q.w - (q.x * -2.0F) * q.y;
    const float m7y = (q.z * -2.0F) * q.z - (q.x * 2.0F) * q.x;
    const float m7z = (q.z * 2.0F) * q.y - (q.x * -2.0F) * q.w;
    const float m4x = (q.x * 2.0F) * q.z - (q.y * -2.0F) * q.w;
    const float m4y = (q.x * -2.0F) * q.w - (q.y * -2.0F) * q.z;
    const float m4z = (q.x * -2.0F) * q.x - (q.y * 2.0F) * q.y;
    return {(v.z * m4x + v.y * m7x) + (v.x * m6x + v.x), (v.z * m4y + v.y * m7y) + (v.x * m6y + v.y),
            (v.z * m4z + v.y * m7z) + (v.x * m6z + v.z), 0.0F};
}

// a * b, lane for lane as the SSE shuffles compute it
inline F4 mul(F4 a, F4 b) {
    const float l0 = ((b.x * a.y - b.z * a.w) - b.w * a.z) - b.y * a.x;
    const float l1 = ((b.w * a.w - b.x * a.x) - b.z * a.z) - b.y * a.y;
    const float l2 = ((b.y * a.z - b.z * a.y) - b.x * a.w) - b.w * a.x;
    const float l3 = ((b.z * a.x - b.x * a.z) - b.y * a.w) - b.w * a.y;
    return {-l2, -l3, -l0, l1};
}

inline F4 conj(F4 q) {
    return {-q.x, -q.y, -q.z, q.w};
}

// shortcut: unit scale only, where rcpps plus two Newton steps gives exactly 1 on Rosetta; port rcpps before other
// scales
inline void require_unit_scale(const Local &l) {
    if (l.scale.x != 1.0F || l.scale.y != 1.0F || l.scale.z != 1.0F) {
        __builtin_trap();
    }
}

// InverseTransformPositionAndRotation: from the root down to `node`, world into node's local space
template <class H> inline void inverse(const H &h, int32_t node, F4 &pos, F4 &rot) {
    int32_t depth = 0;
    for (int32_t p = h.parent[node]; p >= 0; p = h.parent[p]) {
        ++depth;
    }
    for (; depth >= 0; --depth) {
        int32_t at = node;
        for (int32_t k = 0; k < depth; ++k) {
            at = h.parent[at];
        }
        const Local &l = h.local[at];
        require_unit_scale(l);
        const F4 d = {pos.x - l.pos.x, pos.y - l.pos.y, pos.z - l.pos.z, pos.w - l.pos.w};
        pos = rotate(conj(l.rot), d);
        rot = mul(conj(l.rot), rot);
    }
}

inline F4 add(F4 a, F4 b) {
    return {a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w};
}

// lane-wise (a * c) * b, the mulps order of the matrix rows
inline F4 mcb(F4 a, F4 c, F4 b) {
    return {(a.x * c.x) * b.x, (a.y * c.y) * b.y, (a.z * c.z) * b.z, (a.w * c.w) * b.w};
}

inline F4 broadcast(F4 v, float s) {
    return {s, s, s, v.w};
}

// rotation-scale rows of a quaternion: two products by +-2 per lane, then the identity row added
struct Rows {
    F4 r0, r1, r2;
};

inline Rows rows(F4 q) {
    const F4 a = {q.y, q.x, q.w, q.w};
    const F4 b = {q.z, q.w, q.x, q.y};
    const F4 d = {q.w, q.z, q.y, q.w};
    const F4 e = broadcast(q, q.y);
    const F4 f = broadcast(q, q.z);
    const F4 g = broadcast(q, q.x);
    return {
        add(add(mcb(f, {-2.0F, 2.0F, 2.0F, 0.0F}, b), mcb(e, {-2.0F, 2.0F, -2.0F, 0.0F}, a)), {1.0F, 0.0F, 0.0F, 0.0F}),
        add(add(mcb(g, {2.0F, -2.0F, 2.0F, 0.0F}, a), mcb(f, {-2.0F, -2.0F, 2.0F, 0.0F}, d)), {0.0F, 1.0F, 0.0F, 0.0F}),
        add(add(mcb(e, {2.0F, 2.0F, -2.0F, 0.0F}, d), mcb(g, {2.0F, -2.0F, -2.0F, 0.0F}, b)),
            {0.0F, 0.0F, 1.0F, 0.0F})};
}

inline F4 scale_lane(F4 s, float k) {
    return {s.x * k, s.y * k, s.z * k, s.w * k};
}

// row r times matrix m as the shuffles add it: (r.y m1 + r.z m2) + r.x m0
inline F4 row_times(F4 r, const Rows &m) {
    return add(add(scale_lane(m.r1, r.y), scale_lane(m.r2, r.z)), scale_lane(m.r0, r.x));
}

inline Rows times(const Rows &a, const Rows &m) {
    return {row_times(a.r0, m), row_times(a.r1, m), row_times(a.r2, m)};
}

inline Rows scaled(const Local &l) {
    const Rows r = rows(l.rot);
    return {scale_lane(r.r0, l.scale.x), scale_lane(r.r1, l.scale.y), scale_lane(r.r2, l.scale.z)};
}

} // namespace transform_detail

// Transform::GetWorldScaleLossy: diagonal of the world rotation-scale times the inverse world rotation
template <class H> inline F4 world_scale_lossy(const H &h, int32_t i) {
    using namespace transform_detail;
    F4 q = h.local[i].rot;
    for (int32_t p = h.parent[i]; p >= 0; p = h.parent[p]) {
        const F4 s = h.local[p].scale;
        // each negative scale axis flips the two quaternion lanes it mirrors
        const bool fx = std::signbit(s.y) != std::signbit(s.z);
        const bool fy = std::signbit(s.x) != std::signbit(s.z);
        const bool fz = std::signbit(s.x) != std::signbit(s.y);
        q = mul(h.local[p].rot, {fx ? -q.x : q.x, fy ? -q.y : q.y, fz ? -q.z : q.z, q.w});
    }
    const Rows inv = rows(conj(q));
    Rows m = scaled(h.local[i]);
    for (int32_t p = h.parent[i]; p >= 0; p = h.parent[p]) {
        m = times(m, scaled(h.local[p]));
    }
    m = times(m, inv);
    return {m.r0.x, m.r1.y, m.r2.z, 0.0F};
}

// Transform::GetPosition
template <class H> inline F4 world_position(const H &h, int32_t i) {
    using namespace transform_detail;
    F4 v = h.local[i].pos;
    for (int32_t p = h.parent[i]; p >= 0; p = h.parent[p]) {
        const Local &l = h.local[p];
        require_unit_scale(l);
        const F4 r = rotate(l.rot, v);
        v = {r.x + l.pos.x, r.y + l.pos.y, r.z + l.pos.z, 0.0F};
    }
    return v;
}

// Transform::GetRotation; positive scales flip no signs
template <class H> inline F4 world_rotation(const H &h, int32_t i) {
    F4 q = h.local[i].rot;
    for (int32_t p = h.parent[i]; p >= 0; p = h.parent[p]) {
        q = transform_detail::mul(h.local[p].rot, q);
    }
    return q;
}

// Transform::SetPositionAndRotation: store in parent space, rotation normalised
template <class H> inline void set_position_and_rotation(H &h, int32_t i, F4 pos, F4 rot) {
    if (h.parent[i] >= 0) {
        transform_detail::inverse(h, h.parent[i], pos, rot);
    }
    Local &l = h.local[i];
    l.pos = {pos.x, pos.y, pos.z, l.pos.w};
    const float sum = (rot.x * rot.x + rot.y * rot.y) + (rot.z * rot.z + rot.w * rot.w);
    const float len = std::sqrt(sum);
    l.rot = 1e-30F < sum ? F4{rot.x / len, rot.y / len, rot.z / len, rot.w / len} : F4{0.0F, 0.0F, 0.0F, 1.0F};
}

// Transform::SetPosition; true when x, y or z changed, which queues the pre-step sync to bodies
template <class H> inline bool set_position(H &h, int32_t i, F4 pos) {
    F4 unused = {0.0F, 0.0F, 0.0F, 1.0F};
    if (h.parent[i] >= 0) {
        transform_detail::inverse(h, h.parent[i], pos, unused);
    }
    Local &l = h.local[i];
    const bool changed = pos.x != l.pos.x || pos.y != l.pos.y || pos.z != l.pos.z;
    l.pos = pos;
    return changed;
}

// Simulate's write-back of one awake or ancestor-driven body: new z twist from the body angle, tilt and z kept
template <class H> inline void write_back(H &h, int32_t i, float body_x, float body_y, float angle) {
    F4 pos = world_position(h, i);
    pos.x = body_x;
    pos.y = body_y;
    F4 q = world_rotation(h, i);
    if (0.0F > q.w) {
        q = {-q.x, -q.y, -q.z, -q.w};
    }
    const SinCos b = sincosf(angle * 0.5F);
    const float twist = atan2f(q.z, q.w);
    const SinCos t = sincosf((twist + twist) * 0.5F);
    // body rotation times the inverse of the current twist, with the zero lanes the SSE code multiplies
    const float base = t.cos * 0.0F - b.cos * 0.0F;
    const float ax = (base - t.sin * 0.0F) + b.sin * 0.0F;
    const float ay = (base - b.sin * 0.0F) + t.sin * 0.0F;
    const float az = 0.0F + (b.sin * t.cos - b.cos * t.sin);
    const float aw = b.sin * t.sin + (b.cos * t.cos + 0.0F);
    const F4 r = {(q.z * ay + (q.w * ax + aw * q.x)) - az * q.y, (q.x * az + (q.w * ay + aw * q.y)) - ax * q.z,
                  (q.y * ax + (q.w * az + q.z * aw)) - q.x * ay, ((aw * q.w - ax * q.x) - ay * q.y) - q.z * az};
    set_position_and_rotation(h, i, pos, r);
}

} // namespace goi
