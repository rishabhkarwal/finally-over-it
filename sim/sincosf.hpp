#pragma once

#include <bit>
#include <cmath>
#include <cstdint>

namespace goi {

struct SinCos {
    float sin;
    float cos;
};

namespace sincosf_detail {

constexpr double from_bits(uint64_t bits) {
    return std::bit_cast<double>(bits);
}

// 2/pi split per pair of binades for |x| > 8: x * hi drops whole turns exactly, x * lo adds the rest
constexpr uint64_t REDUCTION[63][2] = {
    {0x3fe45f306e000000ULL, 0xbdfb1bbead603d8bULL}, {0x3fe45f306e000000ULL, 0xbdfb1bbead603d8bULL},
    {0x3fe45f306e000000ULL, 0xbdfb1bbead603d8bULL}, {0x3fe45f306e000000ULL, 0xbdfb1bbead603d8bULL},
    {0x3fe45f306e000000ULL, 0xbdfb1bbead603d8bULL}, {0x3fe45f306e000000ULL, 0xbdfb1bbead603d8bULL},
    {0x3fe45f306e000000ULL, 0xbdfb1bbead603d8bULL}, {0x3fe45f306e000000ULL, 0xbdfb1bbead603d8bULL},
    {0x3fe45f306e000000ULL, 0xbdfb1bbead603d8bULL}, {0x3fe45f306e000000ULL, 0xbdfb1bbead603d8bULL},
    {0x3fe45f306e000000ULL, 0xbdfb1bbead603d8bULL}, {0xbfd7419f24000000ULL, 0xbdfb1bbead603d8bULL},
    {0xbfbd067c92000000ULL, 0x3dd391054a7f09d6ULL}, {0x3f87cc1b72000000ULL, 0x3dac882a53f84eb0ULL},
    {0xbf7067c91b000000ULL, 0xbd7bbead603d8a83ULL}, {0xbf19f246c7000000ULL, 0x3d1054a7f09d5f48ULL},
    {0xbf19f246c7000000ULL, 0x3d1054a7f09d5f48ULL}, {0xbf19f246c7000000ULL, 0x3d1054a7f09d5f48ULL},
    {0x3ef836e4e4000000ULL, 0x3d1054a7f09d5f48ULL}, {0xbedf246c6f000000ULL, 0x3cb529fc2757d1f5ULL},
    {0x3e8b727221000000ULL, 0xbca5ac07b1505c16ULL}, {0x3e8b727221000000ULL, 0xbca5ac07b1505c16ULL},
    {0xbe6236377d000000ULL, 0xbc86b01ec5417056ULL}, {0x3e5b939105000000ULL, 0x3c729fc2757d1f53ULL},
    {0xbe31b1bbeb000000ULL, 0x3c44fe13abe8fa9aULL}, {0xbdfb1bbead000000ULL, 0xbc180f62a0b82b2dULL},
    {0xbdfb1bbead000000ULL, 0xbc180f62a0b82b2dULL}, {0x3dd391054a000000ULL, 0x3bffc2757d1f534eULL},
    {0x3dac882a54000000ULL, 0xbb8ec54170565912ULL}, {0xbd7bbead60000000ULL, 0xbb8ec54170565912ULL},
    {0xbd7bbead60000000ULL, 0xbb8ec54170565912ULL}, {0x3d51054a7f000000ULL, 0x3b43abe8fa9a6ee0ULL},
    {0x3d1054a7f1000000ULL, 0xbb38a82e0acb223fULL}, {0x3d1054a7f1000000ULL, 0xbb38a82e0acb223fULL},
    {0x3cb529fc27000000ULL, 0x3ad5f47d4d377037ULL}, {0x3cb529fc27000000ULL, 0x3ad5f47d4d377037ULL},
    {0x3cb529fc27000000ULL, 0x3ad5f47d4d377037ULL}, {0x3c94a7f09d000000ULL, 0x3ab7d1f534ddc0dbULL},
    {0x3c729fc275000000ULL, 0x3a9f47d4d377036eULL}, {0x3c44fe13ac000000ULL, 0xba470565911f924fULL},
    {0xbc3603d8a8000000ULL, 0xba470565911f924fULL}, {0xbc180f62a1000000ULL, 0x3a31f534ddc0db63ULL},
    {0x3bffc2757d000000ULL, 0x39ff534ddc0db629ULL}, {0xbb8ec54170000000ULL, 0xb9a596447e493ad5ULL},
    {0xbb8ec54170000000ULL, 0xb9a596447e493ad5ULL}, {0xbb8ec54170000000ULL, 0xb9a596447e493ad5ULL},
    {0x3b43abe8fb000000ULL, 0xb9696447e493ad4dULL}, {0x3b43abe8fb000000ULL, 0xb9696447e493ad4dULL},
    {0xbb38a82e0b000000ULL, 0x394a6ee06db14acdULL}, {0x3b1d5f47d5000000ULL, 0xb926447e493ad4ceULL},
    {0xbae505c159000000ULL, 0xb90911f924eb5336ULL}, {0x3ad5f47d4d000000ULL, 0x38ebb81b6c52b328ULL},
    {0x3ab7d1f535000000ULL, 0xb8c11f924eb53362ULL}, {0x3a9f47d4d3000000ULL, 0x38bdc0db6295993cULL},
    {0xba47056591000000ULL, 0xb84f924eb53361deULL}, {0xba47056591000000ULL, 0xb84f924eb53361deULL},
    {0x3a31f534de000000ULL, 0xb84f924eb53361deULL}, {0x39ff534ddc000000ULL, 0x37eb6c52b3278872ULL},
    {0x39ff534ddc000000ULL, 0x37eb6c52b3278872ULL}, {0xb9a596447e000000ULL, 0xb7c24eb53361de38ULL},
    {0xb9a596447e000000ULL, 0xb7c24eb53361de38ULL}, {0x3994d37703000000ULL, 0x37bb6295993c4390ULL},
    {0x39734ddc0e000000ULL, 0xb79275a99b0ef1bfULL},
};

// polynomial lanes: index 0 builds sin, index 1 builds cos
constexpr double A[2] = {from_bits(0xc02c3d3ee4f8713fULL), from_bits(0xc020bc0396540c13ULL)};
constexpr double B[2] = {from_bits(0xc02ef09ab49e3a5bULL), from_bits(0xc02d6f5ade6c8c37ULL)};
constexpr double C[2] = {from_bits(0x3f24bc899499342cULL), from_bits(0x3f4d9c364e9721d5ULL)};
constexpr double D[2] = {from_bits(0x40444921a30f0d80ULL), from_bits(0x401d78212789bc11ULL)};
constexpr double E[2] = {from_bits(0x406e97264e36bd93ULL), from_bits(0x4062c6b9c7f88fa0ULL)};
constexpr double TWO_OVER_PI = from_bits(0x3fe45f306dc9c883ULL);

// cvttsd2si: out-of-range values give INT32_MIN rather than undefined behaviour
inline int32_t truncate_to_int(double v) {
    return std::fabs(v) < 2147483648.0 ? static_cast<int32_t>(v) : INT32_MIN;
}

} // namespace sincosf_detail

// same bits as x86_64 macOS's __sincosf_stret with SSE4.1, the variant the game gets under Rosetta
[[nodiscard]] inline SinCos sincosf(float x) {
    using namespace sincosf_detail;
#ifdef __METAL_PORT__
    // Metal has no doubles: pairs of floats settle all but a few inputs
    const float3 quick = quick_sincosf(x);
    if (quick.z != 0.0F) {
        return {quick.x, quick.y};
    }
#endif
    const uint32_t abs_bits = std::bit_cast<uint32_t>(x) & 0x7fffffffU;
    const uint32_t biased = abs_bits - 0x41000000U;
    const double xd = x;
    double r;
    int32_t quadrant;
    if (abs_bits >= 0x00800000U && abs_bits <= 0x41000000U) {
        const double t = xd * TWO_OVER_PI;
        const double n = std::rint(t);
        r = t - n;
        quadrant = truncate_to_int(n);
    } else if (abs_bits < 0x00800000U) {
        // zero and subnormals: step the double one ulp towards zero unless it is zero
        const uint64_t step = abs_bits != 0 ? 1 : 0;
        return {static_cast<float>(std::bit_cast<double>(std::bit_cast<uint64_t>(xd) - step)),
                static_cast<float>(std::bit_cast<double>(std::bit_cast<uint64_t>(1.0) - step))};
    } else if (biased >= 0x3e800000U) {
        // x - x in SSE: infinity gives the x86 default NaN, a NaN comes back quietened
        const float nan =
            std::bit_cast<float>(abs_bits == 0x7f800000U ? 0xffc00000U : std::bit_cast<uint32_t>(x) | 0x00400000U);
        return {nan, nan};
    } else {
        const uint64_t *row = REDUCTION[biased >> 24];
        double t = xd * from_bits(row[0]);
        const double lo = xd * from_bits(row[1]);
        const double n = std::rint(t);
        t = t - n;
        r = lo + t;
        quadrant = truncate_to_int(n);
    }
    const double r2 = r * r;
    const double s = (r2 * (B[0] + r2) + E[0]) * (((A[0] + r2) * r2 + D[0]) * (C[0] * r));
    const double c = (r2 * (B[1] + r2) + E[1]) * (((A[1] + r2) * r2 + D[1]) * C[1]);
    float sf = static_cast<float>(s);
    float cf = static_cast<float>(c);
    const auto q = static_cast<uint32_t>(quadrant);
    if ((q & 1U) != 0) {
        const float swapped = sf;
        sf = cf;
        cf = -swapped;
    }
    if ((q & 2U) != 0) {
        sf = -sf;
        cf = -cf;
    }
    return {sf, cf};
}

} // namespace goi
