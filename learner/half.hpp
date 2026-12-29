#pragma once

// the products of sparse.hpp in half precision, on processors that multiply twice as many such numbers at a time
// weights and sums over a batch stay in 32 bits; only the two sides of a product are rounded

#include "sparse.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace goi::half {

using sparse::area;

#if defined(__AVX512BF16__) && defined(__AVX512BW__)
constexpr bool READY = true;
constexpr int COLUMNS = 128;
constexpr int ROWS = 128; // a strip fills 32 KB, the first cache

struct Scratch {
    std::vector<std::uint16_t> values;
    std::vector<int> places, ends;
};

inline __mmask16 first(int n) {
    return static_cast<__mmask16>(n >= 16 ? 0xFFFF : (1 << std::max(n, 0)) - 1);
}

// 32 floats as halves, in the order that puts two unpacked rows' columns back in place
inline __m512i pack(const float *p, int n) {
    const __m512i order =
        _mm512_set_epi64(0x001F001E001D001C, 0x000F000E000D000C, 0x001B001A00190018, 0x000B000A00090008,
                         0x0017001600150014, 0x0007000600050004, 0x0013001200110010, 0x0003000200010000);
    const __m512 low = _mm512_maskz_loadu_ps(first(n), p);
    const __m512 high = n > 16 ? _mm512_maskz_loadu_ps(first(n - 16), p + 16) : _mm512_setzero_ps();
    return _mm512_permutexvar_epi16(order, reinterpret_cast<__m512i>(_mm512_cvtne2ps_pbh(high, low)));
}

// y (n × to) += x (n × from) · w (from × to), the values of x that are not 0 taken in pairs
inline void add_product(const float *x, const float *w, int n, int from, int to, float *y, Scratch &s) {
    constexpr int VECTORS = COLUMNS / 16;
    alignas(64) std::uint16_t strip[ROWS * COLUMNS];
    s.values.resize(area(n, ROWS + 1) + 16); // a whole vector is written past the last value
    s.places.resize(area(n, ROWS + 1) + 16);
    s.ends.resize(static_cast<std::size_t>(n));
    const __m512i step = _mm512_mullo_epi32(_mm512_set_epi32(15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0),
                                            _mm512_set1_epi32(COLUMNS));
    for (int top = 0; top < from; top += ROWS) {
        const int rows = std::min(ROWS, from - top);
        std::size_t count = 0;
        for (int i = 0; i < n; i++) {
            const float *row = x + area(i, from) + top;
            for (int k = 0; k < rows; k += 16) {
                const __m512 v = _mm512_maskz_loadu_ps(first(rows - k), row + k);
                const __mmask16 on = _mm512_cmp_ps_mask(v, _mm512_setzero_ps(), _CMP_NEQ_UQ);
                const __m512i place = _mm512_add_epi32(step, _mm512_set1_epi32(k * COLUMNS));
                _mm256_storeu_si256(reinterpret_cast<__m256i *>(&s.values[count]),
                                    reinterpret_cast<__m256i>(_mm512_cvtneps_pbh(_mm512_maskz_compress_ps(on, v))));
                _mm512_storeu_si512(&s.places[count], _mm512_maskz_compress_epi32(on, place));
                count += static_cast<std::size_t>(__builtin_popcount(on));
            }
            if (count % 2 != 0) {
                s.values[count] = 0;
                s.places[count++] = 0;
            }
            s.ends[static_cast<std::size_t>(i)] = static_cast<int>(count);
        }
        for (int left = 0; left < to; left += COLUMNS) {
            const int columns = std::min(COLUMNS, to - left);
            for (int k = 0; k < rows; k++) {
                for (int c = 0; c < COLUMNS; c += 32) {
                    const float *in = w + area(top + k, to) + left + std::min(c, columns);
                    _mm512_store_si512(strip + area(k, COLUMNS) + c, pack(in, columns - c));
                }
            }
            std::size_t at = 0;
            for (int i = 0; i < n; i++) {
                float *out = y + area(i, to) + left;
                float edge[COLUMNS] = {};
                float *whole = columns == COLUMNS ? out : edge;
                __m512 sum[VECTORS];
                for (int v = 0; v < VECTORS; v++) {
                    sum[v] = _mm512_loadu_ps(whole + area(v, 16));
                }
                for (; at < static_cast<std::size_t>(s.ends[static_cast<std::size_t>(i)]); at += 2) {
                    int both = 0;
                    std::memcpy(&both, &s.values[at], sizeof both);
                    const auto by = reinterpret_cast<__m512bh>(_mm512_set1_epi32(both));
                    const std::uint16_t *one = strip + s.places[at];
                    const std::uint16_t *two = strip + s.places[at + 1];
                    for (int v = 0; v < VECTORS; v += 2) {
                        const __m512i a = _mm512_load_si512(one + area(v, 16));
                        const __m512i b = _mm512_load_si512(two + area(v, 16));
                        const auto low = reinterpret_cast<__m512bh>(_mm512_unpacklo_epi16(a, b));
                        const auto high = reinterpret_cast<__m512bh>(_mm512_unpackhi_epi16(a, b));
                        sum[v] = _mm512_dpbf16_ps(sum[v], by, low);
                        sum[v + 1] = _mm512_dpbf16_ps(sum[v + 1], by, high);
                    }
                }
                for (int v = 0; v < VECTORS; v++) {
                    _mm512_storeu_ps(whole + area(v, 16), sum[v]);
                }
                for (int c = 0; whole == edge && c < columns; c++) {
                    out[c] += edge[c];
                }
            }
        }
    }
}

#elif defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
constexpr bool READY = true;
constexpr int COLUMNS = 128;
constexpr int ROWS = 128; // sums stay in half precision for this many terms, so more rows would lose digits

struct Scratch {
    std::vector<float16_t> values;
    std::vector<int> places, ends;
};

// the power of 2 that brings the largest value to between 2 and 4, so small ones keep their digits and sums fit
inline float scale(const float *p, std::size_t n) {
    float32x4_t most = vdupq_n_f32(0.0F);
    std::size_t k = 0;
    for (; k + 4 <= n; k += 4) {
        most = vmaxq_f32(most, vabsq_f32(vld1q_f32(p + k)));
    }
    float top = vmaxvq_f32(most);
    for (; k < n; k++) {
        top = std::max(std::fabs(p[k]), top);
    }
    return std::exp2(2.0F - std::ceil(std::log2(std::max(top, 1e-30F))));
}

inline void round_to(float16_t *to, const float *p, int n, float by) {
    int k = 0;
    for (; k + 8 <= n; k += 8) {
        const float16x4_t low = vcvt_f16_f32(vmulq_n_f32(vld1q_f32(p + k), by));
        vst1q_f16(to + k, vcvt_high_f16_f32(low, vmulq_n_f32(vld1q_f32(p + k + 4), by)));
    }
    for (; k < n; k++) {
        to[k] = static_cast<float16_t>(p[k] * by);
    }
}

// y (n × to) += x (n × from) · w (from × to), skipping the zeros of x
inline void add_product(const float *x, const float *w, int n, int from, int to, float *y, Scratch &s) {
    constexpr int VECTORS = COLUMNS / 8;
    alignas(64) float16_t strip[ROWS * COLUMNS];
    s.values.resize(area(n, ROWS) + 1);
    s.places.resize(area(n, ROWS) + 1);
    s.ends.resize(static_cast<std::size_t>(n));
    const float by_x = scale(x, area(n, from));
    const float by_w = scale(w, area(from, to));
    const float back = 1.0F / by_x / by_w;
    for (int top = 0; top < from; top += ROWS) {
        const int rows = std::min(ROWS, from - top);
        std::size_t count = 0;
        for (int i = 0; i < n; i++) {
            float16_t row[ROWS];
            round_to(row, x + area(i, from) + top, rows, by_x);
            for (int k = 0; k < rows; k++) {
                s.values[count] = row[k];
                s.places[count] = k * COLUMNS;
                count += static_cast<std::size_t>(row[k] != 0);
            }
            s.ends[static_cast<std::size_t>(i)] = static_cast<int>(count);
        }
        for (int left = 0; left < to; left += COLUMNS) {
            const int columns = std::min(COLUMNS, to - left);
            for (int k = 0; k < rows; k++) {
                float16_t *packed = strip + area(k, COLUMNS);
                round_to(packed, w + area(top + k, to) + left, columns, by_w);
                std::fill(packed + columns, packed + COLUMNS, static_cast<float16_t>(0));
            }
            std::size_t at = 0;
            for (int i = 0; i < n; i++) {
                float16x8_t sum[VECTORS];
                std::fill(sum, sum + VECTORS, vdupq_n_f16(0));
                for (; at < static_cast<std::size_t>(s.ends[static_cast<std::size_t>(i)]); at++) {
                    const float16_t *row = strip + s.places[at];
                    for (int v = 0; v < VECTORS; v++) {
                        sum[v] = vfmaq_n_f16(sum[v], vld1q_f16(row + area(v, 8)), s.values[at]);
                    }
                }
                float *out = y + area(i, to) + left;
                float edge[COLUMNS] = {};
                float *whole = columns == COLUMNS ? out : edge;
                for (int v = 0; v < VECTORS; v++) {
                    float *part = whole + area(v, 8);
                    vst1q_f32(part, vfmaq_n_f32(vld1q_f32(part), vcvt_f32_f16(vget_low_f16(sum[v])), back));
                    vst1q_f32(part + 4, vfmaq_n_f32(vld1q_f32(part + 4), vcvt_high_f32_f16(sum[v]), back));
                }
                for (int c = 0; whole == edge && c < columns; c++) {
                    out[c] += edge[c];
                }
            }
        }
    }
}

#else
constexpr bool READY = false;
struct Scratch {};
inline void add_product(const float *, const float *, int, int, int, float *, Scratch &) {}
#endif

} // namespace goi::half
