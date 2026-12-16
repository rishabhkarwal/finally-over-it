#pragma once

#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>

// Unity 2017.4 AnimationCurveTpl<float>::Evaluate in float32, op for op; the cache changes which
// polynomial origin a clamped evaluation uses, so it is part of the state
namespace goi {

struct Key {
    float time;
    float value;
    float in_slope;
    float out_slope;
};

struct CurveCache {
    int32_t index;
    float start;
    float end;
    float c[4];
};

// Unity's internal clamp code; the game's three curves use it at both ends
inline constexpr int32_t WRAP_CLAMP = 2;

struct Curve {
    static constexpr int MAX_KEYS = 8;
    CurveCache cache;
    Key keys[MAX_KEYS];
    int32_t count;
    int32_t pre_wrap;
    int32_t post_wrap;
};

namespace curve_detail {

inline bool finite_bits(float x) {
    return (std::bit_cast<uint32_t>(x) & 0x7f800000u) != 0x7f800000u;
}

// FindIndexForSampling: look beside the cached index, else upper_bound
inline void find_index(const Curve &cv, float t, int32_t &lhs, int32_t &rhs) {
    const Key *k = cv.keys;
    const int32_t n = cv.count;
    const int32_t i = cv.cache.index;
    auto pick = [&](int32_t l) {
        lhs = l;
        rhs = l + 1 < n - 1 ? l + 1 : n - 1;
    };
    if (i != -1) {
        if (t > k[i].time) {
            if (i + 1 < n && k[i + 1].time > t) {
                return pick(i);
            }
            if (i + 2 < n && k[i + 2].time > t) {
                return pick(i + 1);
            }
            if (i + 3 < n && k[i + 3].time > t) {
                return pick(i + 2);
            }
        } else if (i >= 0) {
            if (t >= k[i].time) {
                return pick(i);
            }
            if (i > 0 && t >= k[i - 1].time) {
                return pick(i - 1);
            }
            if (i - 2 >= 0 && !(t < k[i - 2].time)) {
                return pick(i - 2);
            }
        }
    }
    int32_t first = 0;
    int32_t len = n;
    while (len > 0) {
        const int32_t half = len / 2;
        const int32_t mid = first + half;
        if (k[mid].time > t) {
            len = half;
        } else {
            first = mid + 1;
            len = len - 1 - half;
        }
    }
    lhs = first - 1;
    rhs = first < n - 1 ? first : n - 1;
}

// CalculateCacheData as inlined in Evaluate, same operation order
inline void fill(Curve &cv, int32_t lhs, int32_t rhs) {
    const Key &a = cv.keys[lhs];
    const Key &b = cv.keys[rhs];
    CurveCache &c = cv.cache;
    // the game adds a zero wrap offset, which turns a -0 key time into +0
    c.start = a.time + 0.0f;
    c.end = 0.0f + b.time;
    c.index = lhs;
    const float d = b.time - a.time;
    const float dx = 9.9999997e-05f > d ? 9.9999997e-05f : d;
    const float dv = b.value - a.value;
    const float inv = 1.0f / (dx * dx);
    const float m1 = a.out_slope * dx;
    const float m2 = b.in_slope * dx;
    c.c[0] = (m1 + m2 - dv - dv) * inv / dx;
    c.c[1] = (dv + dv + dv - m1 - m1 - m2) * inv;
    c.c[2] = a.out_slope;
    c.c[3] = a.value;
    if (a.out_slope >= INFINITY || b.in_slope >= INFINITY) {
        c.c[0] = c.c[1] = c.c[2] = 0.0f;
    }
}

inline void constant(Curve &cv, float start, float end, float value) {
    cv.cache.start = start;
    cv.cache.end = end;
    cv.cache.c[0] = cv.cache.c[1] = cv.cache.c[2] = 0.0f;
    cv.cache.c[3] = value;
}

inline float cubic(const CurveCache &c, float t) {
    const float u = t - c.start;
    return ((c.c[0] * u + c.c[1]) * u + c.c[2]) * u + c.c[3];
}

[[noreturn]] inline void unported_wrap() {
    std::abort();
}

} // namespace curve_detail

inline float evaluate(Curve &cv, float t) {
    using namespace curve_detail;
    if (cv.count == 1) {
        return cv.keys[0].value;
    }
    CurveCache &c = cv.cache;
    if (!(t < c.start) && c.end > t) {
        return cubic(c, t);
    }
    if (cv.count == 0 || !finite_bits(cv.keys[0].time) || !finite_bits(cv.keys[cv.count - 1].time)) {
        return 0.0f;
    }
    const float first = cv.keys[0].time;
    const float last = cv.keys[cv.count - 1].time;
    if (t >= last) {
        if (cv.post_wrap == WRAP_CLAMP) {
            constant(cv, last, INFINITY, cv.keys[cv.count - 1].value);
            return cubic(c, t);
        }
        unported_wrap();
    }
    if (first > t) {
        if (cv.pre_wrap == WRAP_CLAMP) {
            constant(cv, -1000.0f + t, first, cv.keys[0].value);
            return cubic(c, t);
        }
        unported_wrap();
    }
    int32_t lhs = 0;
    int32_t rhs = 0;
    find_index(cv, t, lhs, rhs);
    fill(cv, lhs, rhs);
    return cubic(c, t);
}

} // namespace goi
