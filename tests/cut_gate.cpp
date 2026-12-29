// cuts the level's outlines and compares every piece bit for bit with the game's

#include "cut.hpp"

#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <vector>

namespace {

using Points = std::vector<b2Vec2>;

int read_int(std::ifstream &in) {
    int value = 0;
    in.read(reinterpret_cast<char *>(&value), sizeof(value));
    return value;
}

Points read_points(std::ifstream &in) {
    Points points(read_int(in));
    in.read(reinterpret_cast<char *>(points.data()), static_cast<std::streamsize>(points.size() * sizeof(b2Vec2)));
    return points;
}

bool same(const std::vector<Points> &a, const std::vector<Points> &b) {
    return std::ranges::equal(a, b, [](const Points &p, const Points &q) {
        return p.size() == q.size() && std::memcmp(p.data(), q.data(), p.size() * sizeof(b2Vec2)) == 0;
    });
}

bool refuses(const Points &outline) {
    try {
        (void)goi::cut(outline);
    } catch (const std::runtime_error &) {
        return true;
    }
    return false;
}

} // namespace

int main(int argc, char **argv) {
    const Points corner = {{0, 0}, {4, 0}, {4, 1}, {1, 1}, {1, 4}, {0, 4}};
    const Points crossed = {{0, 0}, {4, 4}, {4, 0}, {0, 3}};
    if (goi::cut(corner).size() != 2 || !refuses(crossed)) {
        std::puts("FAIL: the built-in outlines");
        return 1;
    }
    std::ifstream in(argc > 1 ? argv[1] : "", std::ios::binary);
    if (!in) {
        std::puts("SKIP: no recorded outlines");
        return 77;
    }
    const int outlines = read_int(in);
    std::size_t pieces = 0;
    for (int i = 0; i < outlines; ++i) {
        const Points outline = read_points(in);
        std::vector<Points> want(read_int(in));
        for (Points &piece : want) {
            piece = read_points(in);
        }
        if (!in || !same(goi::cut(outline), want)) {
            std::printf("FAIL: outline %d\n", i);
            return 1;
        }
        pieces += want.size();
    }
    std::printf("%d outlines, %zu pieces, all identical\n", outlines, pieces);
    return outlines > 0 ? 0 : 1;
}
