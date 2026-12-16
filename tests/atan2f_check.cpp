// prints an FNV-1a hash of the result bits for each block of 2^20 input pairs: block 0 crosses special values, the rest
// are random bit patterns
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <thread>
#include <vector>

#include "atan2f.hpp"

#ifdef GOI_ATAN2F_REFERENCE
static float evaluate(float y, float x) {
    return ::atan2f(y, x);
}
#else
static float evaluate(float y, float x) {
    return goi::atan2f(y, x);
}
#endif

constexpr int BLOCKS = 4096;
constexpr int WORKERS = 10;

static uint64_t mix(uint64_t h, uint32_t v) {
    return (h ^ v) * 0x100000001b3ULL;
}

static uint64_t splitmix(uint64_t z) {
    z = (z ^ (z >> 30U)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27U)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31U);
}

static uint64_t special_block() {
    constexpr float INF = std::numeric_limits<float>::infinity();
    constexpr float NAN_ = std::numeric_limits<float>::quiet_NaN();
    const std::array<float, 16> v = {0.0F,    -0.0F, 1.0F,   -1.0F,     INF,         -INF,         NAN_, 1e-45F,
                                     -1e-45F, 1e38F, -1e38F, 2.384e-7F, 0.70710677F, -0.70710677F, 3.0F, -0.5F};
    uint64_t h = 0xcbf29ce484222325ULL;
    for (float y : v) {
        for (float x : v) {
            h = mix(h, std::bit_cast<uint32_t>(evaluate(y, x)));
        }
    }
    return h;
}

static uint64_t hash_block(uint32_t block) {
    uint64_t h = 0xcbf29ce484222325ULL;
    for (uint64_t i = 0; i < (1U << 20); i++) {
        const uint64_t r = splitmix((static_cast<uint64_t>(block) << 20U) | i);
        uint32_t yb = static_cast<uint32_t>(r);
        uint32_t xb = static_cast<uint32_t>(r >> 32U);
        // odd blocks keep both inputs inside (-1, 1), where quaternion parts live
        if (block % 2 == 1) {
            yb = (yb & 0x807fffffU) | (0x30000000U + (yb >> 23U & 0xfU) * 0x01000000U);
            xb = (xb & 0x807fffffU) | (0x30000000U + (xb >> 23U & 0xfU) * 0x01000000U);
        }
        h = mix(h, std::bit_cast<uint32_t>(evaluate(std::bit_cast<float>(yb), std::bit_cast<float>(xb))));
    }
    return h;
}

int main() {
    std::vector<uint64_t> hashes(BLOCKS);
    std::vector<std::thread> workers;
    workers.reserve(WORKERS);
    for (int w = 0; w < WORKERS; w++) {
        workers.emplace_back([&hashes, w] {
            for (int b = w; b < BLOCKS; b += WORKERS) {
                hashes[b] = b == 0 ? special_block() : hash_block(static_cast<uint32_t>(b));
            }
        });
    }
    for (std::thread &t : workers) {
        t.join();
    }
    for (int b = 0; b < BLOCKS; b++) {
        std::printf("%d %016llx\n", b, static_cast<unsigned long long>(hashes[b]));
    }
}
