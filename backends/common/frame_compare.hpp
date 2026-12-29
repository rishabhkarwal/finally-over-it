#pragma once
#include <cstring>
#include <map>
#include <vector>
#include "frame_world.hpp"

// the test runs' mouse: two fixed patterns, then a new random delta every 15 frames
struct Mouse {
    float x, y;
};
inline Mouse mouse_at(int pattern, int n) {
    if (pattern == 0) {
        return {float((n * 7) % 41 - 20), float((n * 13) % 41 - 20)};
    }
    if (pattern == 1) {
        const float d[4][2] = {{40, 0}, {-40, 0}, {0, 40}, {0, -40}};
        return {d[(n / 250) % 4][0], d[(n / 250) % 4][1]};
    }
    uint32 h = (uint32(pattern) * 0x9e3779b9u) ^ (uint32(n / 15) * 0x85ebca6bu);
    h ^= h >> 15, h *= 0x2c1b3c6du, h ^= h >> 12, h *= 0x297a2d39u, h ^= h >> 15;
    return {float(int((h & 0xffff) % 401) - 200), float(int((h >> 16) % 401) - 200)};
}

// the frame as words in an order that does not depend on slots
inline std::vector<uint32> frame_words(const Frame &f) {
    std::vector<uint32> out;
    const auto put = [&](const auto &v) {
        static_assert(sizeof v % 4 == 0);
        const size_t at = out.size();
        out.resize(at + sizeof v / 4), std::memcpy(&out[at], &v, sizeof v);
    };
    put(f.h.local), put(f.pc), put(f.cursor), put(f.crane), put(f.frame);
    put(f.mapMask), put(f.mapCount), put(f.mapFree);
    for (uint32 b = 0; b <= f.mapMask >> 4; ++b) {
        const uint8 at = f.bucket[b];
        put(uint32(at < BUCKET_GONE ? 0 : at));
        if (at >= BUCKET_GONE) {
            continue;
        }
        put(f.entry[at]);
        for (int r = 0; r < f.records; ++r) {
            const Record &c = f.record[r];
            if (c.entry != at) {
                continue;
            }
            put(uint32(c.a) << 16 | c.b), put(uint32(c.drop) << 8 | c.points), put(c.relative);
            for (int i = 0; i < c.points; ++i) {
                put(c.point[i]), put(c.normal[i]), put(c.tangent[i]);
            }
        }
    }
    for (const Script &s : f.script) {
        put(s.slide), put(s.keys);
        std::map<int, int> sorted;
        for (int k = 0; k < s.keys; ++k) {
            sorted[s.key[k]] = k;
        }
        for (const auto &[key, k] : sorted) {
            put(key), put(uint32(s.count[k]));
            for (int q = 0; q < s.count[k]; ++q) {
                put(s.point[first_point(s, k) + q]);
            }
        }
    }
    return out;
}
