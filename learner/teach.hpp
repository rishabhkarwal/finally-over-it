// human climbs as teachers: how each held the pot and the hammer head with so many human seconds left
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>
#include "paths.hpp"

struct Teach {
    static constexpr float ROWS = 60,  // a human second
        SHARE = 0.25f,                 // of the pull that the slowest teacher of a split keeps, so every line is taught
        LEARN = 0.001f;                // how far one try moves what is known of the net
    using Pose = std::array<float, 4>; // pot x, y, then the head from the pot
    struct Run {
        std::vector<Pose> pose;          // `second` apart
        std::vector<float> when, weight; // seconds into the climb at each row, and the pull in each split
        float second;
    };
    std::vector<Run> runs;
    std::vector<float> met; // for each split, how often the net is as quick as the quickest human
    float split;            // seconds

    explicit Teach(float split) : split(split) {}

    // the poses of a climb, `second` apart
    void add(const std::vector<Pose> &climb, float second, const Paths &map) {
        const size_t rows = size_t(map.whole * ROWS) + 2;
        met.resize(size_t(map.whole / split) + 1, 0.0f);
        Run run{climb, std::vector<float>(rows, 0.0f), {}, second};
        float last = map.whole;
        size_t row = rows; // the last one filled; rows count down to the top
        for (size_t k = 1; k < climb.size(); ++k) {
            const auto [x, y, hx, hy] = climb[k];
            last = map.at(x, y, (x - climb[k - 1][0]) / second, (y - climb[k - 1][1]) / second, last).left;
            for (const size_t to = size_t(last * ROWS); row > to;) {
                run.when[--row] = float(k) * second;
            }
        }
        while (row > 0) {
            run.when[--row] = float(climb.size()) * second;
        }
        runs.push_back(std::move(run)), weigh();
    }
    // the quickest through a split and the next one pulls most, so a quick way in that lands badly does not win
    void weigh() {
        const size_t rows = runs[0].when.size();
        const auto took = [&](const Run &r, size_t b) {
            const auto at = [&](float splits) {
                return r.when[std::min(size_t(std::max(splits, 0.0f) * split * ROWS), rows - 1)];
            };
            return at(float(b) - 1) - at(float(b) + 1);
        };
        for (Run &r : runs) {
            r.weight.resize(met.size());
        }
        for (size_t b = 0; b < met.size(); ++b) {
            float best = INFINITY;
            for (const Run &r : runs) {
                best = std::min(best, took(r, b));
            }
            for (Run &r : runs) {
                r.weight[b] = std::max(SHARE, std::exp2(best - took(r, b)));
            }
        }
    }
    // what a run has learnt of them; a file that is not there leaves it at nothing
    void resume(const std::string &path) {
        std::ifstream file(path);
        if (!file || runs.empty()) {
            return;
        }
        for (float &m : met) {
            file >> m;
        }
        if (!file) {
            throw std::runtime_error(path + " is damaged or of another map");
        }
    }
    void learned(int b, bool matched) {
        if (size_t(b) < met.size()) {
            met[size_t(b)] += LEARN * (float(matched) - met[size_t(b)]);
        }
    }
    // how often the net is slower than the quickest human here; no try ever completes the split at the top
    float slow(float left) const {
        const size_t b = size_t(left / split);
        return b > 0 && b < met.size() ? 1 - met[b] : 0.0f;
    }
    float open(size_t b) const { return std::max(0.0f, 1 - 2 * met[b]); }
    // 1 in the pose of the best teacher, 0.61 with the pot 1 m off, 0.37 with the head 1 m off
    // a split lets go as the net learns it, and is free once half its tries are as quick as the quickest human
    float near(const Pose &p, float left) const {
        if (runs.empty()) {
            return 0.0f;
        }
        // blended between the middles of two splits, since a step at the edge paid and took back up to 1.4 for nothing
        const float at = std::clamp(left / split - 0.5f, 0.0f, float(met.size() - 1));
        const size_t b = size_t(at), next = std::min(b + 1, met.size() - 1), rows = runs[0].when.size(),
                     early = std::min(size_t((left + Paths::ONWARD) * ROWS), rows - 1),
                     late = size_t(std::max(left - Paths::ONWARD, 0.0f) * ROWS);
        float best = 0.0f;
        for (const Run &r : runs) {
            // the seconds left jump a little between paths side by side, so the place picks the pose
            const size_t end = std::min(size_t(r.when[late] / r.second) + 1, r.pose.size());
            float pot = INFINITY;
            size_t row = 0;
            for (size_t k = size_t(r.when[early] / r.second); k < end; k += 2) {
                const float dx = p[0] - r.pose[k][0], dy = p[1] - r.pose[k][1], far = dx * dx + dy * dy;
                if (far < pot) {
                    pot = far, row = k;
                }
            }
            const Pose &q = r.pose[row];
            const float hx = p[2] - q[2], hy = p[3] - q[3],
                        pull = std::lerp(open(b) * r.weight[b], open(next) * r.weight[next], at - float(b));
            best = std::max(best, pull * std::exp(-0.5f * pot - hx * hx - hy * hy));
        }
        return best;
    }
};
