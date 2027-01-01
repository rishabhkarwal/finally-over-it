// climbs as lists of moves, shared by the search and the explorer; include after train.hpp and the backend's Env
#pragma once
#include <cstring>

// worlds in one cell are near enough alike to keep only one: 1 m of place, hammer angle, and speed in steps of `speed`
inline uint64_t cell_of(const View &view, float speed) {
    const float *v = view.v;
    const auto part = [](float q, float size) { return uint64_t(int(std::floor(q / size)) & 1023); };
    return part(v[0], 1.0f) | part(v[1], 1.0f) << 10 | part(v[2 + 7 + 4], speed) << 20 |
           part(v[2 + 7 + 5], speed) << 30 | part(std::atan2(v[2 + 7 * 6 + 1], v[2 + 7 * 6]), 0.8f) << 40;
}

// AVOID="<x from> <y from> <x to> <y to>": a part of the level the pot may not enter, for moves ruled out by hand
[[nodiscard]] inline bool ruled_out(const View &v) {
    static const std::array<float, 4> box = [] {
        std::array<float, 4> b{1.0f, 1.0f, 0.0f, 0.0f}; // empty
        if (const char *part = std::getenv("AVOID");
            part && (std::sscanf(part, "%f %f %f %f", &b[0], &b[1], &b[2], &b[3]) != 4 || b[0] > b[2] || b[1] > b[3])) {
            throw std::runtime_error("AVOID needs x from, y from, x to, y to");
        }
        return b;
    }();
    return v.v[0] >= box[0] && v.v[1] >= box[1] && v.v[0] <= box[2] && v.v[1] <= box[3];
}

// play the moves again from the start in a small batch, with nothing copied, and write them with the pot's path
// returns the actions until the pot passed y 467, 0 if it did not; throws if the climb does not end in `want`
inline int write_climb(const Captures &c, const std::vector<b2Vec2> &moves, const View &want, const char *moves_file,
                       const char *pot_file) {
    Env check(c, 64);
    const Start first{c.in[0], c.frameIn[0], {}};
    std::vector<std::pair<int, const Start *>> all;
    for (int t = 0; t < 64; ++t) {
        all.push_back({t, &first});
    }
    check.restore(all), check.step(0);
    std::FILE *file = std::fopen(moves_file, "wb"), *path = std::fopen(pot_file, "wb");
    if (!file || !path) {
        throw std::runtime_error("cannot write the climb");
    }
    int passed = 0;
    for (size_t s = 0; s < moves.size(); ++s) {
        std::fill_n(check.mouse(), 64, moves[s]);
        check.step(HOLD);
        const View &v = check.views()[0];
        if (!passed && v.v[1] > 467.0f) {
            passed = int(s) + 1;
        }
        for (int k = 0; k < HOLD; ++k) {
            std::fwrite(&moves[s], sizeof(b2Vec2), 1, file);
        }
        std::fwrite(v.v, sizeof(b2Vec2), 1, path);
    }
    if (std::fclose(file) || std::fclose(path)) {
        throw std::runtime_error("cannot write the climb");
    }
    View played = check.views()[0];
    std::copy_n(want.v + FIRST_HAND, HAND, played.v + FIRST_HAND); // moves played again need no hand
    if (std::memcmp(&played, &want, sizeof want) != 0) {
        throw std::runtime_error("the climb does not repeat");
    }
    return passed;
}
