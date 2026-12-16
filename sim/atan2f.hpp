#pragma once

#include <bit>
#include <cstdint>

namespace goi {

namespace atan2f_detail {

constexpr double from_bits(uint64_t bits) {
    return std::bit_cast<double>(bits);
}

// rational fit of atan on [-1, 1] as two lanes of SSE2: atan(t) ~ (P0(s) * t) * (P1(s) * C), s = t * t
inline double kernel(double t, double offset) {
    const double s = t * t;
    const double a0 = (s + from_bits(0xc00792d5bf17c0bcULL)) * s + from_bits(0x4015e43168d7c2b6ULL);
    const double a1 = (s + from_bits(0xc013e370146726b3ULL)) * s + from_bits(0x401ae0fb08f2dc00ULL);
    const double b0 = (s + from_bits(0x4002609372076e2cULL)) * s + from_bits(0x40038f4c070b63c1ULL);
    const double b1 = (s + from_bits(0x3f953db49b9fcf6bULL)) * s + from_bits(0x400e4fa479729042ULL);
    const double lo = b0 * a0 * t;
    const double hi = b1 * a1 * from_bits(0x3f680bc0fe23203dULL);
    return lo * hi + offset;
}

inline double with_sign_of(double magnitude, double sign) {
    const uint64_t s = std::bit_cast<uint64_t>(sign) & 0x8000000000000000ULL;
    return std::bit_cast<double>(std::bit_cast<uint64_t>(magnitude) | s);
}

} // namespace atan2f_detail

// x86_64 libsystem_m atan2f as Rosetta runs it, branch for branch
inline float atan2f(float yf, float xf) {
    using namespace atan2f_detail;
    const double y = yf;
    const double x = xf;
    const double nx = -x;
    const double pi_4 = from_bits(0x3fe921fb54442d18ULL);
    const double pi_2 = from_bits(0x3ff921fb54442d18ULL);
    const double pi3_4 = from_bits(0x4002d97c7f3321d2ULL);
    // SSE returns the first NaN operand quietened, where ARM would prefer a signalling one
    if (y != y) {
        return std::bit_cast<float>(std::bit_cast<uint32_t>(yf) | 0x00400000U);
    }
    if (x != x) {
        return std::bit_cast<float>(std::bit_cast<uint32_t>(xf) | 0x00400000U);
    }
    if (y < x) {
        if (nx < y) {
            return static_cast<float>(kernel(y / x, -0.0));
        }
        if (nx == y) {
            return static_cast<float>(-pi_4);
        }
        return static_cast<float>(kernel(-(x / y), -pi_2));
    }
    if (y == x) {
        if (y < 0.0) {
            return static_cast<float>(-pi3_4);
        }
        if (y > 0.0) {
            return static_cast<float>(pi_4);
        }
        // both zero: a negative zero x gives pi with the sign of y
        if (std::bit_cast<uint64_t>(x) >> 63U != 0) {
            return static_cast<float>(with_sign_of(from_bits(0x400921fb323ae5afULL), y));
        }
        return yf;
    }
    if (nx < y) {
        return static_cast<float>(kernel(-(x / y), pi_2));
    }
    if (nx == y) {
        return static_cast<float>(pi3_4);
    }
    const double t = y / x;
    const double abs_t = std::bit_cast<double>(std::bit_cast<uint64_t>(t) & 0x7fffffffffffffffULL);
    if (abs_t > from_bits(0x3e90000000000000ULL)) {
        return static_cast<float>(kernel(t, with_sign_of(from_bits(0x400921fb54442d18ULL), y)));
    }
    return static_cast<float>(with_sign_of(from_bits(0x400921fb323ae5afULL), y));
}

} // namespace goi
