// prints an FNV-1a hash of the sin and cos bits for each block of 2^20 float inputs, all 4096 blocks
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <thread>
#include <vector>

#include "sincosf.hpp"

#ifdef GOI_SINCOSF_REFERENCE
// Apple's math.h declares the libm entry point the game imports
static goi::SinCos evaluate(float x) {
    const __float2 r = __sincosf_stret(x);
    return {r.__sinval, r.__cosval};
}
#else
static goi::SinCos evaluate(float x) {
    return goi::sincosf(x);
}
#endif

constexpr int BLOCKS = 4096;
constexpr int WORKERS = 10;

static uint64_t mix(uint64_t h, uint32_t v) {
    return (h ^ v) * 0x100000001b3ULL;
}

static uint64_t hash_block(uint32_t block) {
    uint64_t h = 0xcbf29ce484222325ULL;
    for (uint32_t i = 0; i < (1U << 20); i++) {
        const goi::SinCos r = evaluate(std::bit_cast<float>((block << 20) | i));
        h = mix(mix(h, std::bit_cast<uint32_t>(r.sin)), std::bit_cast<uint32_t>(r.cos));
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
                hashes[b] = hash_block(static_cast<uint32_t>(b));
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
