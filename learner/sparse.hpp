#pragma once

// matrix products that skip the zeros ReLU layers leave, which BLAS would multiply

#include <algorithm>
#include <cstddef>
#include <vector>

#if defined(__aarch64__)
#include <arm_neon.h>
#elif defined(__FMA__) || defined(__AVX512F__)
#include <immintrin.h>
#endif

namespace goi::sparse {

// fused, unlike the physics: a net's numbers need not match the game's to the bit, and BLAS fuses too
#if defined(__AVX512F__)
using Vector = __m512;
constexpr int VECTORS = 4;
constexpr int STRIP = 8192; // floats
inline Vector load(const float *p) {
    return _mm512_loadu_ps(p);
}
inline void store(float *p, Vector v) {
    _mm512_storeu_ps(p, v);
}
inline Vector add_scaled(Vector sum, Vector v, float by) {
    return _mm512_fmadd_ps(_mm512_set1_ps(by), v, sum);
}
#elif defined(__AVX__) && defined(__FMA__)
using Vector = __m256;
constexpr int VECTORS = 8;
constexpr int STRIP = 8192; // floats
inline Vector load(const float *p) {
    return _mm256_loadu_ps(p);
}
inline void store(float *p, Vector v) {
    _mm256_storeu_ps(p, v);
}
inline Vector add_scaled(Vector sum, Vector v, float by) {
    return _mm256_fmadd_ps(_mm256_set1_ps(by), v, sum);
}
#elif defined(__aarch64__)
using Vector = float32x4_t;
constexpr int VECTORS = 12;
constexpr int STRIP = 12288; // floats
inline Vector load(const float *p) {
    return vld1q_f32(p);
}
inline void store(float *p, Vector v) {
    vst1q_f32(p, v);
}
inline Vector add_scaled(Vector sum, Vector v, float by) {
    return vfmaq_n_f32(sum, v, by);
}
#else
using Vector [[gnu::vector_size(16)]] = float;
constexpr int VECTORS = 8;
constexpr int STRIP = 8192; // floats
inline Vector load(const float *p) {
    return Vector{p[0], p[1], p[2], p[3]};
}
inline void store(float *p, Vector v) {
    std::copy_n(reinterpret_cast<const float *>(&v), 4, p);
}
inline Vector add_scaled(Vector sum, Vector v, float by) {
    return sum + v * by;
}
#endif

constexpr int WIDTH = sizeof(Vector) / sizeof(float);
constexpr int COLUMNS = VECTORS * WIDTH;
// a strip of the right matrix stays in the first cache: 32 KB on x86, 64 KB or more on ARM
constexpr int ROWS = STRIP / COLUMNS;

struct Scratch {
    std::vector<float> values;
    std::vector<int> places, ends;
    std::vector<float> left, right, sum;
};

inline std::size_t area(int a, int b) {
    return static_cast<std::size_t>(a) * b;
}

// y (n × to) += x (n × from) · w (from × to)
inline void add_product(const float *x, const float *w, int n, int from, int to, float *y, Scratch &s) {
    alignas(64) float strip[ROWS * COLUMNS];
    s.values.resize(area(n, ROWS) + 1);
    s.places.resize(area(n, ROWS) + 1);
    s.ends.resize(static_cast<std::size_t>(n));
    for (int top = 0; top < from; top += ROWS) {
        const int rows = std::min(ROWS, from - top);
        int count = 0;
        for (int i = 0; i < n; i++) {
            const float *row = x + area(i, from) + top;
            // writes every value and moves on only past the ones to keep, since a branch here is a coin toss
            for (int k = 0; k < rows; k++) {
                s.values[static_cast<std::size_t>(count)] = row[k];
                s.places[static_cast<std::size_t>(count)] = k * COLUMNS;
                count += static_cast<int>(row[k] != 0.0F);
            }
            s.ends[static_cast<std::size_t>(i)] = count;
        }
        for (int left = 0; left < to; left += COLUMNS) {
            const int columns = std::min(COLUMNS, to - left);
            for (int k = 0; k < rows; k++) {
                float *packed = strip + area(k, COLUMNS);
                std::fill(std::copy_n(w + area(top + k, to) + left, columns, packed), packed + COLUMNS, 0.0F);
            }
            int at = 0;
            for (int i = 0; i < n; i++) {
                float *out = y + area(i, to) + left;
                float edge[COLUMNS] = {};
                float *whole = columns == COLUMNS ? out : edge;
                Vector sum[VECTORS];
                for (int v = 0; v < VECTORS; v++) {
                    sum[v] = load(whole + area(v, WIDTH));
                }
                for (; at < s.ends[static_cast<std::size_t>(i)]; at++) {
                    const float *row = strip + s.places[static_cast<std::size_t>(at)];
                    for (int v = 0; v < VECTORS; v++) {
                        sum[v] = add_scaled(sum[v], load(row + area(v, WIDTH)), s.values[static_cast<std::size_t>(at)]);
                    }
                }
                for (int v = 0; v < VECTORS; v++) {
                    store(whole + area(v, WIDTH), sum[v]);
                }
                for (int c = 0; whole == edge && c < columns; c++) {
                    out[c] += edge[c];
                }
            }
        }
    }
}

// `to` becomes the rows × columns matrix `from` turned on its side
inline const float *flip(const float *from, int rows, int columns, std::vector<float> &to) {
    constexpr int TILE = 16; // both sides of a tile stay in cache
    to.resize(area(rows, columns));
    for (int a = 0; a < rows; a += TILE) {
        for (int b = 0; b < columns; b += TILE) {
            for (int i = a; i < std::min(rows, a + TILE); i++) {
                for (int j = b; j < std::min(columns, b + TILE); j++) {
                    to[area(j, rows) + static_cast<std::size_t>(i)] =
                        from[area(i, columns) + static_cast<std::size_t>(j)];
                }
            }
        }
    }
    return to.data();
}

} // namespace goi::sparse
