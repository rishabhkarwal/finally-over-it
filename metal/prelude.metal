#include <metal_stdlib>
using namespace metal;
#pragma METAL fp contract(off)

// IEEE double in integers, rounded to nearest even; no NaN, no infinity, and results below 2^-1022 become zero
struct f64 {
    ulong b;
    f64() thread = default;
    constexpr f64(ulong bits, bool) : b(bits) {}
    f64(float x) : b(widen(x)) {}
    f64(int x) : b(from_int(x)) {}
    f64(uint x) : b(from_magnitude(0, x)) {}
    static ulong pack(ulong sign, int e,
                      ulong m) { // m: the leading one at bit 62, sticky in bit 0; e: exponent of bit 62
        if (!m || e < -1022) {
            return sign;
        }
        const ulong low = m & 1023;
        m >>= 10;
        m += low > 512 || (low == 512 && (m & 1));
        return sign | ((ulong(e + 1022) << 52) + m); // the carry of a round up moves into the exponent
    }
    static ulong widen(float x) {
        const uint u = as_type<uint>(x), m = u & 0x7fffff;
        const ulong sign = ulong(u >> 31) << 63;
        const int e = u >> 23 & 255;
        return e ? sign | ulong(e + 896) << 52 | ulong(m) << 29 : sign;
    }
    static ulong from_int(int x) { return from_magnitude(x < 0 ? 1ul << 63 : 0, ulong(abs(x))); }
    static ulong from_magnitude(ulong sign, ulong m) {
        if (!m) {
            return 0;
        }
        const int z = int(clz(m)) - 1;
        return pack(sign, 62 - z, m << z);
    }
    int e() const thread { return int(b >> 52 & 2047) - 1023; }
    ulong m() const thread { return (b & 0xffffffffffffful) | 1ul << 52; }
    bool zero() const thread { return !(b << 1); }
    explicit operator float() const thread {
        const uint sign = uint(b >> 63) << 31;
        const int x = e();
        if (x < -126) {
            return as_type<float>(sign);
        }
        ulong q = m();
        const ulong low = q & 0x1ffffffful;
        q >>= 29;
        q += low > 0x10000000ul || (low == 0x10000000ul && (q & 1));
        return as_type<float>(sign | uint((ulong(x + 126) << 23) + q));
    }
    explicit operator int() const thread {
        const int x = e();
        if (x < 0) {
            return 0;
        }
        const int v = int(m() >> (52 - x));
        return b >> 63 ? -v : v;
    }
};
inline f64 operator-(f64 a) {
    return f64(a.b ^ 1ul << 63, true);
}
inline f64 operator+(f64 a, f64 b) {
    if ((a.b << 1) < (b.b << 1)) {
        const f64 t = a;
        a = b, b = t;
    }
    if (b.zero()) {
        return a.zero() ? f64(a.b & b.b, true) : a;
    }
    const int ea = a.e(), d = ea - b.e();
    const ulong ma = a.m() << 9, sign = a.b & 1ul << 63;
    ulong mb = b.m() << 9;
    mb = d > 62 ? 1 : mb >> d | ulong((mb & ((1ul << d) - 1)) != 0);
    if ((a.b ^ b.b) >> 63) {
        const ulong m = ma - mb;
        if (!m) {
            return f64(0ul, true);
        }
        const int z = int(clz(m)) - 1;
        return f64(f64::pack(sign, ea + 1 - z, m << z), true);
    }
    const ulong m = ma + mb;
    return m >> 62 ? f64(f64::pack(sign, ea + 1, m), true) : f64(f64::pack(sign, ea, m << 1), true);
}
inline f64 operator-(f64 a, f64 b) {
    return a + -b;
}
inline f64 operator*(f64 a, f64 b) {
    const ulong sign = (a.b ^ b.b) & 1ul << 63;
    if (a.zero() || b.zero()) {
        return f64(sign, true);
    }
    const ulong x = a.m() << 11, y = b.m() << 11, hi = mulhi(x, y), lo = x * y; // 126 or 127 fraction bits
    const int e = a.e() + b.e();
    return hi >> 63 ? f64(f64::pack(sign, e + 1, hi >> 1 | (hi & 1) | ulong(lo != 0)), true)
                    : f64(f64::pack(sign, e, hi | ulong(lo != 0)), true);
}
inline f64 operator/(f64 a, f64 b) {
    const ulong sign = (a.b ^ b.b) & 1ul << 63;
    if (a.zero()) {
        return f64(sign, true);
    }
    ulong n = a.m(), q = 0;
    const ulong d = b.m();
    int e = a.e() - b.e();
    if (n < d) {
        n <<= 1, --e;
    }
    for (int k = 0; k < 56; ++k) {
        q <<= 1, n >= d ? (n -= d, q |= 1) : 0, n <<= 1;
    }
    return f64(f64::pack(sign, e, q << 7 | ulong(n != 0)), true);
}
inline bool operator<(f64 a, f64 b) {
    if (a.zero() && b.zero()) {
        return false;
    }
    const bool na = a.b >> 63, nb = b.b >> 63;
    return na != nb ? na : na ? a.b > b.b : a.b < b.b;
}
inline bool operator>(f64 a, f64 b) {
    return b < a;
}
inline bool operator<=(f64 a, f64 b) {
    return !(b < a);
}
inline bool operator>=(f64 a, f64 b) {
    return !(a < b);
}
inline bool operator==(f64 a, f64 b) {
    return a.b == b.b || (a.zero() && b.zero());
}
inline bool operator!=(f64 a, f64 b) {
    return !(a == b);
}

inline float sqrtf(float x) {
    return precise::sqrt(x);
}
inline float floorf(float x) {
    return metal::floor(x);
}
float atan2f(float, float);
namespace mstd {
template <class T, class U> inline T bit_cast(U x) {
    return as_type<T>(x);
}
template <> inline f64 bit_cast<f64, ulong>(ulong x) {
    return f64(x, true);
}
template <> inline ulong bit_cast<ulong, f64>(f64 x) {
    return x.b;
}
inline float sqrt(float x) {
    return precise::sqrt(x);
}
inline float fabs(float x) {
    return metal::fabs(x);
}
inline float floor(float x) {
    return metal::floor(x);
}
inline float abs(float x) {
    return metal::fabs(x);
}
inline f64 fabs(f64 x) {
    return f64(x.b & ~(1ul << 63), true);
}
inline bool signbit(float x) {
    return as_type<uint>(x) >> 31;
}
inline f64 sqrt(f64 x) {
    if (x.zero()) {
        return x;
    }
    int e = x.e();
    ulong m = x.m();
    if (e & 1) {
        m <<= 1, --e;
    }
    // one result bit a step, from the remainder of the square root so far
    ulong r = 0, q = 0;
    m <<= 10;
    for (int k = 0; k < 56; ++k) {
        r = r << 2 | m >> 62, m <<= 2, q <<= 1;
        if (r > q << 1) {
            r -= q << 1 | 1, q |= 1;
        }
    }
    return f64(f64::pack(0, e / 2, q << 7 | ulong(r != 0)), true);
}
inline f64 floor(f64 x) {
    const int e = x.e();
    if (e >= 52 || x.zero()) {
        return x;
    }
    if (e < 0) {
        return x.b >> 63 ? f64(-1) : f64(0ul, true);
    }
    const ulong f = (1ul << (52 - e)) - 1;
    if (!(x.b & f)) {
        return x;
    }
    return f64(((x.b >> 63 ? x.b + f : x.b)) & ~f, true);
}
inline f64 rint(f64 x) {
    const int e = x.e();
    if (e >= 52 || x.zero()) {
        return x;
    }
    const ulong sign = x.b & 1ul << 63;
    if (e < -1) {
        return f64(sign, true);
    }
    if (e == -1) {
        return f64(sign | ((x.b & 0xffffffffffffful) ? 0x3ff0000000000000ul : 0), true);
    }
    const ulong one = 1ul << (52 - e), f = x.b & (one - 1), t = x.b - f;
    return f64(f > one >> 1 || (f == one >> 1 && (e ? t & one : 1)) ? t + one : t, true);
}
constant ulong ATAN_AT[17] = {0x0000000000000000ul, 0x3faff55bb72cfdeaul, 0x3fbfd5ba9aac2f6eul, 0x3fc7b97b4bce5b02ul,
                              0x3fcf5b75f92c80ddul, 0x3fd362773707ebccul, 0x3fd6f61941e4def1ul, 0x3fda64eec3cc23fdul,
                              0x3fddac670561bb50ul, 0x3fe0657e94db30d0ul, 0x3fe1e00babdefeb4ul, 0x3fe345f01cce37bbul,
                              0x3fe4978fa3269ee1ul, 0x3fe5d58987169b18ul, 0x3fe700a7c5784634ul, 0x3fe819d0b7158a4dul,
                              0x3fe921fb54442d18ul};
constant ulong ATAN_SERIES[9] = {0x3ff0000000000000ul, 0xbfd5555555555555ul, 0x3fc999999999999aul,
                                 0xbfc2492492492492ul, 0x3fbc71c71c71c71cul, 0xbfb745d1745d1746ul,
                                 0x3fb3b13b13b13b14ul, 0xbfb1111111111111ul, 0x3fae1e1e1e1e1e1eul};
// good to a few units in the last place of a double: callers round the result to a float
inline f64 atan2(f64 y, f64 x) {
    const f64 ax = fabs(x), ay = fabs(y), pi(0x400921fb54442d18ul, true);
    const ulong sign = y.b & 1ul << 63;
    if (ay.zero()) {
        return x.b >> 63 ? f64(pi.b | sign, true) : y;
    }
    const bool steep = ay > ax;
    const f64 t = steep ? ax / ay : ay / ax;
    const int k = int(t * f64(16) + f64(0x3fe0000000000000ul, true));
    const f64 c = f64(k) * f64(0x3fb0000000000000ul, true), q = (t - c) / (f64(1) + t * c), z = q * q;
    f64 s(ATAN_SERIES[8], true);
    for (int i = 7; i >= 0; --i) {
        s = s * z + f64(ATAN_SERIES[i], true);
    }
    f64 r = f64(ATAN_AT[k], true) + q * s;
    if (steep) {
        r = f64(pi.b - (1ul << 52), true) - r;
    }
    if (x.b >> 63) {
        r = pi - r;
    }
    return f64(r.b | sign, true);
}
} // namespace mstd

// a pair of floats whose sum carries about 48 bits: a tenth of the cost of f64
namespace pairs {
inline float2 sum(float a, float b) {
    const float s = a + b, t = s - a;
    return float2(s, (a - (s - t)) + (b - t));
}
inline float2 tidy(float2 a) {
    const float s = a.x + a.y;
    return float2(s, a.y - (s - a.x));
}
inline float2 add(float2 a, float2 b) {
    const float2 s = sum(a.x, b.x);
    return tidy(float2(s.x, s.y + (a.y + b.y)));
}
inline float2 mul(float2 a, float2 b) {
    const float p = a.x * b.x;
    return tidy(float2(p, fma(a.x, b.x, -p) + (a.x * b.y + a.y * b.x)));
}
// whether every value within `error` of the pair rounds to the same float
inline bool sure(float2 a, float error) {
    return a.x + (a.y - error) == a.x + (a.y + error);
}
} // namespace pairs

// sine, cosine and 1 where both are sure to round as goi::sincosf's doubles do, else a 0 in z
inline float3 quick_sincosf(float x) {
    using namespace pairs;
    if (x == 0.0f) {
        return float3(x, 1.0f, 1.0f);
    }
    if (!(fabs(x) >= 0x1p-40f && fabs(x) <= 64.0f)) {
        return float3(0.0f);
    }
    const float2 turn = float2(0x1.45f306p-1f, 0x1.b93910p-26f);
    const float p = x * turn.x, n = rint(p);
    const float2 r = add(float2(p - n, 0.0f), sum(fma(x, turn.x, -p), x * turn.y));
    if (fabs(fabs(r.x) - 0.5f) < 0x1p-16f) {
        return float3(0.0f); // the doubles may round to the other quadrant
    }
    const float2 r2 = mul(r, r);
    const float2 s = mul(
        add(mul(r2, add(float2(-0x1.ef09acp+3f, 0x1.6c38b4p-22f), r2)), float2(0x1.e97264p+7f, 0x1.c6d7b2p-18f)),
        mul(add(mul(add(float2(-0x1.c3d3eep+3f, -0x1.3e1c50p-23f), r2), r2), float2(0x1.44921ap+5f, 0x1.8786c0p-22f)),
            mul(float2(0x1.4bc89ap-13f, -0x1.6cd97ap-38f), r)));
    const float2 c = mul(
        add(mul(r2, add(float2(-0x1.d6f5aep+3f, 0x1.9373c8p-25f), r2)), float2(0x1.2c6b9cp+7f, 0x1.fe23e8p-19f)),
        mul(add(mul(add(float2(-0x1.0bc03ap+3f, 0x1.357e7ep-22f), r2), r2), float2(0x1.d78212p+2f, 0x1.e26f04p-24f)),
            float2(0x1.d9c364p-11f, 0x1.d2e43ap-36f)));
    const float turned = n != 0.0f ? fabs(x) * 0x1p-46f : 0.0f;
    if (!sure(s, fabs(s.x) * 0x1p-41f + turned) || !sure(c, 0x1p-41f + turned)) {
        return float3(0.0f);
    }
    const int q = int(n);
    const float2 v = q & 1 ? float2(c.x, -s.x) : float2(s.x, c.x);
    return float3(q & 2 ? -v : v, 1.0f);
}
