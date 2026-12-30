// traced runs as teachers: where each held the pot and the hammer head as it came to each metre of the route
#pragma once
#include <array>
#include <cmath>
#include <cstdio>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

constexpr float TEACH_PAY = 0.2f; // a metre of new ground in a teacher's exact pose, at first; plain ground pays 0.1

struct Teach {
    using Pose = std::array<float, 4>; // pot x, y, then the head from the pot; NaN where the run teaches nothing
    std::vector<std::vector<Pose>> runs;
    // names of files with a Pose a metre, separated by spaces
    explicit Teach(const char *files) {
        std::istringstream names(files ? files : "");
        for (std::string name; names >> name;) {
            std::FILE *f = std::fopen(name.c_str(), "rb");
            std::vector<Pose> run;
            for (Pose p; f && std::fread(p.data(), sizeof p, 1, f) == 1;) {
                run.push_back(p);
            }
            if (!f || std::fclose(f) || run.size() < 2) {
                throw std::runtime_error(name + " is missing or empty");
            }
            runs.push_back(std::move(run));
        }
    }
    // 1 in the pose of the nearest teacher, 0.61 with the pot 1 m off, 0.37 with the head 1 m off
    float near(const View &v) const {
        float best = 0.0f;
        for (const auto &run : runs) {
            const size_t k = size_t(std::max(v.progress, 0.0f));
            if (k + 1 >= run.size()) {
                continue;
            }
            const float u = v.progress - float(k);
            const auto off = [&](int q, float x) {
                return x - run[k][size_t(q)] * (1 - u) - run[k + 1][size_t(q)] * u;
            };
            const float pot = std::hypot(off(0, v.v[0]), off(1, v.v[1])),
                        head = std::hypot(off(2, v.v[TIP_AT]), off(3, v.v[TIP_AT + 1]));
            if (const float close = std::exp(-0.5f * pot * pot - head * head); close > best) {
                best = close;
            }
        }
        return best;
    }
};
