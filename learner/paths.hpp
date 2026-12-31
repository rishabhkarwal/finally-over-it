// the way up as human climbs took it: how many human seconds are left from a place; tools/paths.py writes the file
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

struct Place {
    float left, off; // human seconds to the top, and metres from the path that says so
};

struct Paths {
    static constexpr float MEET = 1.0f, // metres from another path that count as being on it
        MEET_SPEED = 4.0f,              // metres a second between the pot's speed and that path's
        ONWARD = 1.0f;                  // human seconds a lookup may move on without meeting another path
    // a piece of a path: both ends with the seconds left there, and the human's speed on it
    struct Segment {
        float ax, ay, aleft, bx, by, bleft, vx, vy;
    };
    std::array<int, 4> count; // segments, cells across, cells up, entries in all cells
    std::array<float, 4> box; // the corner's x and y, a cell's side, how far from a path the map goes
    std::vector<Segment> segment;
    std::vector<int> begins, held; // where each cell's entries begin, and the segments in clear sight of it
    float whole = 0;               // the longest time left anywhere

    explicit Paths(const std::string &path) {
        std::FILE *f = std::fopen(path.c_str(), "rb");
        const auto all = [&](auto &v) { return std::fread(v.data(), sizeof v[0], v.size(), f) == v.size(); };
        bool ok = f != nullptr && all(count) && all(box) && *std::min_element(count.begin(), count.end()) > 0;
        if (ok) {
            segment.resize(size_t(count[0])), begins.resize(size_t(count[1]) * size_t(count[2]) + 1),
                held.resize(size_t(count[3]));
            ok = all(segment) && all(begins) && all(held) && std::fgetc(f) == EOF;
        }
        if (f != nullptr) {
            std::fclose(f);
        }
        if (!ok) {
            throw std::runtime_error(path + " is missing or damaged; tools/paths.py writes it");
        }
        for (const Segment &s : segment) {
            whole = std::max(whole, s.aleft);
        }
    }

    // `last` is what the lookup before gave this try, so it follows its path and cannot skip to a later part nearby
    Place at(float x, float y, float vx, float vy, float last) const {
        const float across = std::floor((x - box[0]) / box[2]), up = std::floor((y - box[1]) / box[2]);
        Place found{last, box[3]};
        if (!(across >= 0 && up >= 0 && across < float(count[1]) && up < float(count[2]))) {
            return found;
        }
        const size_t cell = size_t(up) * size_t(count[1]) + size_t(across);
        for (int k = begins[cell]; k < begins[cell + 1]; ++k) {
            const Segment &s = segment[size_t(held[size_t(k)])];
            const float ex = s.bx - s.ax, ey = s.by - s.ay,
                        u = std::clamp(((x - s.ax) * ex + (y - s.ay) * ey) / (ex * ex + ey * ey), 0.0f, 1.0f);
            const float off = std::hypot(s.ax + ex * u - x, s.ay + ey * u - y),
                        left = s.aleft + (s.bleft - s.aleft) * u;
            const bool met = off < MEET && std::hypot(s.vx - vx, s.vy - vy) < MEET_SPEED;
            if (off < found.off && (met || left > last - ONWARD)) {
                found = {left, off};
            }
        }
        return found;
    }
};
