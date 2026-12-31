// the map of human paths: every climb in it moves on all the way up, and nothing else pays
// usage: paths_gate <paths.bin> <folder of the climbs it was made from>
#include <filesystem>
#include "paths.hpp"

using Pot = std::array<float, 2>;

static int failed = 0;
static void check(bool ok, const std::string &what) {
    failed += ok ? 0 : 1;
    std::printf("%s: %s\n", ok ? "ok" : "FAILED", what.c_str());
}

static void climb(const Paths &map, const std::filesystem::path &file) {
    std::vector<Pot> pot(std::filesystem::file_size(file) / sizeof(Pot));
    std::FILE *f = std::fopen(file.c_str(), "rb");
    if (f == nullptr || std::fread(pot.data(), sizeof(Pot), pot.size(), f) != pot.size()) {
        throw std::runtime_error("cannot read " + file.string());
    }
    std::fclose(f);
    std::filesystem::path moves = file;
    // a move for each of 120 steps a second
    const float rate =
        120.0f * float(pot.size()) / (float(std::filesystem::file_size(moves.replace_extension(".moves"))) / 8);
    float last = map.whole, best = last, lost = 0, step = 0, off = 0;
    for (size_t k = 1; k < pot.size() && pot[k][1] < 467.0f; ++k) {
        const auto [x, y] = pot[k];
        const Place at = map.at(x, y, (x - pot[k - 1][0]) * rate, (y - pot[k - 1][1]) * rate, last);
        last = at.left, off = std::max(off, at.off);
        step = std::max(step, best - last), lost = std::max(lost, last - best), best = std::min(best, last);
    }
    char line[200];
    std::snprintf(line, sizeof line, "%s: %.2f of %.2f s left at the end, %.2f in one step, %.2f lost, %.2f m off",
                  file.stem().c_str(), best, map.whole, step, lost, off);
    check(best < 0.5f && step < 1.5f && lost < Paths::ONWARD && off < Paths::MEET, line);
}

int main(int argc, char **argv) {
    if (argc != 3 || !std::filesystem::exists(argv[1])) {
        std::puts("no map of paths, skipped");
        return 77;
    }
    const Paths map(argv[1]);
    for (const auto &file : std::filesystem::directory_iterator(argv[2])) {
        if (file.path().extension() == ".pot") {
            climb(map, file.path());
        }
    }
    float gained = 0;
    for (const Paths::Segment &s : map.segment) {
        for (int k = 0; k < 8; ++k) {
            const float x = s.ax + 3 * std::cos(float(k) * 0.785f), y = s.ay + 3 * std::sin(float(k) * 0.785f);
            const float first = map.at(x, y, 0, 0, s.aleft).left;
            float last = first;
            for (int wait = 0; wait < 60; ++wait) {
                last = map.at(x, y, 0, 0, last).left;
            }
            gained = std::max(gained, first - last);
        }
    }
    check(gained < 0.5f, "waiting beside a path gains " + std::to_string(gained) + " s at most");
    int seen = 0;
    for (int x = 28; x < 200; ++x) {
        for (int y = -15; y < 10; ++y) {
            seen += map.at(float(x), float(y), 0, 0, 0.0f).off < map.box[3] ? 1 : 0;
        }
    }
    check(seen == 0, "the ground right of the mountain is on no path");
    try {
        Paths broken(argv[2]);
        check(false, "a damaged file is refused");
    } catch (const std::runtime_error &) {
        check(true, "a damaged file is refused");
    }
    return failed > 0 ? 1 : 0;
}
